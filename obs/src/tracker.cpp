// SPDX-License-Identifier: GPL-2.0-or-later
#include "tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace mosaic {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kDetSize = 128;
constexpr int kLmSize = 256;
constexpr int kSegSize = 256;
constexpr int kMaxFaces = 5;
constexpr float kRoiProposalScore = 0.50f;
constexpr float kSafetyDetScore = 0.65f;
constexpr float kNmsIouThresh = 0.30f;
constexpr float kLmPresenceThresh = 0.50f;

inline float sigmoid(float x) {
    if (x >= 80.0f) return 1.0f;
    if (x <= -80.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline bool ort_check(const OrtApi *api, OrtStatus *status, std::string &errOut) {
    if (!status) return true;
    const char *msg = api->GetErrorMessage(status);
    errOut = msg ? msg : "Unknown ONNX Runtime error";
    api->ReleaseStatus(status);
    return false;
}

inline void sample_bgra_bilinear(
    const uint8_t *bgra,
    int width,
    int height,
    int strideBytes,
    float fx,
    float fy,
    float &rOut,
    float &gOut,
    float &bOut) {

    const float x = clampf(fx, 0.0f, static_cast<float>(width - 1));
    const float y = clampf(fy, 0.0f, static_cast<float>(height - 1));
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, width - 1);
    const int y1 = std::min(y0 + 1, height - 1);
    const float tx = x - static_cast<float>(x0);
    const float ty = y - static_cast<float>(y0);

    const uint8_t *row0 = bgra + static_cast<size_t>(y0) * static_cast<size_t>(strideBytes);
    const uint8_t *row1 = bgra + static_cast<size_t>(y1) * static_cast<size_t>(strideBytes);
    const uint8_t *p00 = row0 + static_cast<size_t>(x0) * 4;
    const uint8_t *p10 = row0 + static_cast<size_t>(x1) * 4;
    const uint8_t *p01 = row1 + static_cast<size_t>(x0) * 4;
    const uint8_t *p11 = row1 + static_cast<size_t>(x1) * 4;

    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;

    // BGRA layout: [0]=B, [1]=G, [2]=R, [3]=A
    bOut = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
    gOut = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
    rOut = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];
}

inline float box_iou_px(const PixelBox &a, const PixelBox &b) {
    const float ax1 = a.originX + a.width;
    const float ay1 = a.originY + a.height;
    const float bx1 = b.originX + b.width;
    const float by1 = b.originY + b.height;
    const float iw = std::max(0.0f, std::min(ax1, bx1) - std::max(a.originX, b.originX));
    const float ih = std::max(0.0f, std::min(ay1, by1) - std::max(a.originY, b.originY));
    const float inter = iw * ih;
    const float uni = a.width * a.height + b.width * b.height - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

inline float roi_iou(const float cx1, const float cy1, const float s1, const float cx2, const float cy2, const float s2) {
    PixelBox a{cx1 - s1 * 0.5f, cy1 - s1 * 0.5f, s1, s1};
    PixelBox b{cx2 - s2 * 0.5f, cy2 - s2 * 0.5f, s2, s2};
    return box_iou_px(a, b);
}

inline float normalize_angle(float rad) {
    return rad - 2.0f * kPi * std::floor((rad + kPi) / (2.0f * kPi));
}

} // namespace

FaceTracker::~FaceTracker() {
    shutdown();
}

void FaceTracker::build_anchors() {
    anchors_.clear();
    anchors_.reserve(896);
    // BlazeFace short-range: 16x16x2 (stride 8) + 8x8x6 (stride 16)
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            const float cx = (static_cast<float>(x) + 0.5f) / 16.0f;
            const float cy = (static_cast<float>(y) + 0.5f) / 16.0f;
            anchors_.emplace_back(cx, cy);
            anchors_.emplace_back(cx, cy);
        }
    }
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const float cx = (static_cast<float>(x) + 0.5f) / 8.0f;
            const float cy = (static_cast<float>(y) + 0.5f) / 8.0f;
            for (int k = 0; k < 6; ++k) {
                anchors_.emplace_back(cx, cy);
            }
        }
    }
}

bool FaceTracker::init(const TrackerPaths &paths, int intraOpThreads, std::string &errOut) {
    shutdown();

    if (!ort_.load(paths.ortLibrary, errOut)) {
        return false;
    }
    const OrtApi *api = ort_.api();

    if (!ort_check(api, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "mosaic_camera", &env_), errOut)) {
        shutdown();
        return false;
    }
    if (!ort_check(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_), errOut)) {
        shutdown();
        return false;
    }

    OrtSessionOptions *opts = nullptr;
    if (!ort_check(api, api->CreateSessionOptions(&opts), errOut)) {
        shutdown();
        return false;
    }
    const int threads = std::max(1, std::min(intraOpThreads, 8));
    api->ReleaseStatus(api->SetIntraOpNumThreads(opts, threads));
    api->ReleaseStatus(api->SetInterOpNumThreads(opts, 1));
    api->ReleaseStatus(api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));

    auto createSession = [&](const std::filesystem::path &modelPath, OrtSession **outSess) -> bool {
        if (!std::filesystem::exists(modelPath)) {
            errOut = "Missing ONNX model: " + modelPath.string();
            return false;
        }
        return ort_check(api, api->CreateSession(env_, modelPath.c_str(), opts, outSess), errOut);
    };

    const bool okDet = createSession(paths.faceDetectorOnnx, &det_sess_);
    const bool okLm = okDet && createSession(paths.faceLandmarksOnnx, &lm_sess_);
    if (!okDet || !okLm) {
        api->ReleaseSessionOptions(opts);
        shutdown();
        return false;
    }

    // Selfie segmenter is optional (only enhances side-turn head-only mosaic;
    // failure never blocks core face protection).
    if (!paths.selfieSegmenterOnnx.empty() && std::filesystem::exists(paths.selfieSegmenterOnnx)) {
        std::string segErr;
        if (!createSession(paths.selfieSegmenterOnnx, &seg_sess_)) {
            seg_sess_ = nullptr;
        }
    }

    api->ReleaseSessionOptions(opts);

    build_anchors();
    det_in_.assign(static_cast<size_t>(kDetSize) * kDetSize * 3, -1.0f);
    lm_in_.assign(static_cast<size_t>(kLmSize) * kLmSize * 3, 0.0f);
    seg_in_.assign(static_cast<size_t>(kSegSize) * kSegSize * 3, 0.0f);
    seg_mask_.assign(static_cast<size_t>(kSegSize) * kSegSize, 0.0f);

    reset_state("initialized", true);
    ready_ = true;
    return true;
}

void FaceTracker::shutdown() {
    ready_ = false;
    if (const OrtApi *api = ort_.api()) {
        if (seg_sess_) { api->ReleaseSession(seg_sess_); seg_sess_ = nullptr; }
        if (lm_sess_)  { api->ReleaseSession(lm_sess_);  lm_sess_ = nullptr; }
        if (det_sess_) { api->ReleaseSession(det_sess_); det_sess_ = nullptr; }
        if (mem_info_) { api->ReleaseMemoryInfo(mem_info_); mem_info_ = nullptr; }
        if (env_)      { api->ReleaseEnv(env_); env_ = nullptr; }
    }
    ort_.unload();
    prev_raw_faces_.clear();
    landmark_smoother_.reset();
    fallback_smoother_.reset();
    last_safe_face_box_.reset();
    last_safe_face_ts_ = 0;
}

void FaceTracker::reset_state(const std::string &reason, bool clearLastFace) {
    prev_raw_faces_.clear();
    landmark_smoother_.reset();
    fallback_smoother_.reset();
    safety_gate_.reset(reason);
    if (clearLastFace) {
        last_safe_face_box_.reset();
        last_safe_face_ts_ = 0;
    }
}

bool FaceTracker::run_face_detector(
    const uint8_t *bgra,
    int width,
    int height,
    int strideBytes,
    float minScore,
    std::vector<RawDetection> &outDets) {

    outDets.clear();
    if (!ready_ || !det_sess_ || !bgra || width <= 0 || height <= 0) {
        return false;
    }

    // Letterbox BGRA frame into 128x128 RGB normalized to [-1, 1].
    const float scale = static_cast<float>(kDetSize) / static_cast<float>(std::max(width, height));
    const int nw = std::max(1, static_cast<int>(std::lround(static_cast<float>(width) * scale)));
    const int nh = std::max(1, static_cast<int>(std::lround(static_cast<float>(height) * scale)));
    const int padX = (kDetSize - nw) / 2;
    const int padY = (kDetSize - nh) / 2;

    std::fill(det_in_.begin(), det_in_.end(), -1.0f);
    const float invScaleX = static_cast<float>(width) / static_cast<float>(nw);
    const float invScaleY = static_cast<float>(height) / static_cast<float>(nh);
    constexpr float kNorm = 1.0f / 127.5f;

    for (int dy = 0; dy < nh; ++dy) {
        const float sy = (static_cast<float>(dy) + 0.5f) * invScaleY - 0.5f;
        float *dstRow = det_in_.data() + static_cast<size_t>(dy + padY) * kDetSize * 3;
        for (int dx = 0; dx < nw; ++dx) {
            const float sx = (static_cast<float>(dx) + 0.5f) * invScaleX - 0.5f;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            sample_bgra_bilinear(bgra, width, height, strideBytes, sx, sy, r, g, b);
            float *px = dstRow + static_cast<size_t>(dx + padX) * 3;
            px[0] = r * kNorm - 1.0f;
            px[1] = g * kNorm - 1.0f;
            px[2] = b * kNorm - 1.0f;
        }
    }

    const OrtApi *api = ort_.api();
    const int64_t inShape[4] = {1, kDetSize, kDetSize, 3};
    OrtValue *inTensor = nullptr;
    std::string err;
    if (!ort_check(api, api->CreateTensorWithDataAsOrtValue(
            mem_info_, det_in_.data(), det_in_.size() * sizeof(float),
            inShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inTensor), err)) {
        return false;
    }

    const char *inNames[1] = {"input"};
    const char *outNames[2] = {"regressors", "classificators"};
    OrtValue *outTensors[2] = {nullptr, nullptr};
    const bool ok = ort_check(api, api->Run(
        det_sess_, nullptr, inNames, &inTensor, 1, outNames, 2, outTensors), err);
    api->ReleaseValue(inTensor);
    if (!ok) {
        if (outTensors[0]) api->ReleaseValue(outTensors[0]);
        if (outTensors[1]) api->ReleaseValue(outTensors[1]);
        return false;
    }

    float *regs = nullptr;
    float *clfs = nullptr;
    const bool okPtr =
        ort_check(api, api->GetTensorMutableData(outTensors[0], reinterpret_cast<void **>(&regs)), err) &&
        ort_check(api, api->GetTensorMutableData(outTensors[1], reinterpret_cast<void **>(&clfs)), err);

    if (okPtr && regs && clfs) {
        std::vector<RawDetection> candidates;
        const float invDet = 1.0f / static_cast<float>(kDetSize);
        const float invScale = 1.0f / scale;

        for (size_t i = 0; i < anchors_.size(); ++i) {
            const float score = sigmoid(clfs[i]);
            if (score < minScore) continue;

            const float ax = anchors_[i].first;
            const float ay = anchors_[i].second;
            const float *r = regs + i * 16;

            const float cxL = r[0] * invDet + ax;
            const float cyL = r[1] * invDet + ay;
            const float wL = r[2] * invDet;
            const float hL = r[3] * invDet;
            if (wL <= 0.0f || hL <= 0.0f) continue;

            const float cxPx = (cxL * kDetSize - static_cast<float>(padX)) * invScale;
            const float cyPx = (cyL * kDetSize - static_cast<float>(padY)) * invScale;
            const float wPx = (wL * kDetSize) * invScale;
            const float hPx = (hL * kDetSize) * invScale;

            const float kp0x = ((r[4] * invDet + ax) * kDetSize - static_cast<float>(padX)) * invScale;
            const float kp0y = ((r[5] * invDet + ay) * kDetSize - static_cast<float>(padY)) * invScale;
            const float kp1x = ((r[6] * invDet + ax) * kDetSize - static_cast<float>(padX)) * invScale;
            const float kp1y = ((r[7] * invDet + ay) * kDetSize - static_cast<float>(padY)) * invScale;

            RawDetection det{};
            det.box = PixelBox{cxPx - wPx * 0.5f, cyPx - hPx * 0.5f, wPx, hPx};
            det.score = score;
            det.rightEyeX = kp0x;
            det.rightEyeY = kp0y;
            det.leftEyeX = kp1x;
            det.leftEyeY = kp1y;
            candidates.push_back(det);
        }

        // Weighted NMS (matches MediaPipe NonMaxSuppressionCalculator).
        std::sort(candidates.begin(), candidates.end(), [](const RawDetection &a, const RawDetection &b) {
            return a.score > b.score;
        });
        std::vector<bool> suppressed(candidates.size(), false);
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (suppressed[i]) continue;
            float sumW = 0.0f;
            float ox = 0.0f, oy = 0.0f, bw = 0.0f, bh = 0.0f;
            float rx = 0.0f, ry = 0.0f, lx = 0.0f, ly = 0.0f;

            for (size_t j = i; j < candidates.size(); ++j) {
                if (suppressed[j]) continue;
                if (j == i || box_iou_px(candidates[i].box, candidates[j].box) > kNmsIouThresh) {
                    suppressed[j] = true;
                    const float w = candidates[j].score;
                    sumW += w;
                    ox += candidates[j].box.originX * w;
                    oy += candidates[j].box.originY * w;
                    bw += candidates[j].box.width * w;
                    bh += candidates[j].box.height * w;
                    rx += candidates[j].rightEyeX * w;
                    ry += candidates[j].rightEyeY * w;
                    lx += candidates[j].leftEyeX * w;
                    ly += candidates[j].leftEyeY * w;
                }
            }

            if (sumW > 0.0f) {
                const float invW = 1.0f / sumW;
                RawDetection merged{};
                merged.box = PixelBox{ox * invW, oy * invW, bw * invW, bh * invW};
                merged.score = candidates[i].score;
                merged.rightEyeX = rx * invW;
                merged.rightEyeY = ry * invW;
                merged.leftEyeX = lx * invW;
                merged.leftEyeY = ly * invW;
                outDets.push_back(merged);
            }
        }
    }

    api->ReleaseValue(outTensors[0]);
    api->ReleaseValue(outTensors[1]);
    return okPtr;
}

FaceTracker::FaceRoi FaceTracker::roi_from_detection(const RawDetection &det) {
    FaceRoi roi{};
    roi.cx = det.box.originX + det.box.width * 0.5f;
    roi.cy = det.box.originY + det.box.height * 0.5f;
    roi.side = std::max(det.box.width, det.box.height) * 1.5f;
    roi.rotation = normalize_angle(std::atan2(det.leftEyeY - det.rightEyeY, det.leftEyeX - det.rightEyeX));
    return roi;
}

FaceTracker::FaceRoi FaceTracker::roi_from_landmarks(const FaceLandmarks &lm, int width, int height) {
    float minX = std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    const float fw = static_cast<float>(width);
    const float fh = static_cast<float>(height);
    for (const auto &p : lm) {
        const float px = p.x * fw;
        const float py = p.y * fh;
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
    }
    FaceRoi roi{};
    roi.cx = (minX + maxX) * 0.5f;
    roi.cy = (minY + maxY) * 0.5f;
    roi.side = std::max(maxX - minX, maxY - minY) * 1.5f;
    // MediaPipe outer eye corners: 33 = subject's right eye, 263 = subject's left eye.
    const float rx = lm[33].x * fw;
    const float ry = lm[33].y * fh;
    const float lx = lm[263].x * fw;
    const float ly = lm[263].y * fh;
    roi.rotation = normalize_angle(std::atan2(ly - ry, lx - rx));
    return roi;
}

bool FaceTracker::run_landmarks_roi(
    const uint8_t *bgra,
    int width,
    int height,
    int strideBytes,
    const FaceRoi &roi,
    std::vector<Landmark3> &outLandmarks,
    float &outPresence) {

    outLandmarks.clear();
    outPresence = 0.0f;
    if (!ready_ || !lm_sess_ || !bgra || roi.side < 8.0f) {
        return false;
    }

    const float cosR = std::cos(roi.rotation);
    const float sinR = std::sin(roi.rotation);
    const float invCrop = 1.0f / static_cast<float>(kLmSize);
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int y = 0; y < kLmSize; ++y) {
        const float dy = ((static_cast<float>(y) + 0.5f) * invCrop - 0.5f) * roi.side;
        float *dstRow = lm_in_.data() + static_cast<size_t>(y) * kLmSize * 3;
        for (int x = 0; x < kLmSize; ++x) {
            const float dx = ((static_cast<float>(x) + 0.5f) * invCrop - 0.5f) * roi.side;
            const float sx = roi.cx + dx * cosR - dy * sinR;
            const float sy = roi.cy + dx * sinR + dy * cosR;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            sample_bgra_bilinear(bgra, width, height, strideBytes, sx, sy, r, g, b);
            float *px = dstRow + static_cast<size_t>(x) * 3;
            px[0] = r * kInv255;
            px[1] = g * kInv255;
            px[2] = b * kInv255;
        }
    }

    const OrtApi *api = ort_.api();
    const int64_t inShape[4] = {1, kLmSize, kLmSize, 3};
    OrtValue *inTensor = nullptr;
    std::string err;
    if (!ort_check(api, api->CreateTensorWithDataAsOrtValue(
            mem_info_, lm_in_.data(), lm_in_.size() * sizeof(float),
            inShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inTensor), err)) {
        return false;
    }

    const char *inNames[1] = {"input_12"};
    const char *outNames[2] = {"Identity", "Identity_1"};
    OrtValue *outTensors[2] = {nullptr, nullptr};
    const bool ok = ort_check(api, api->Run(
        lm_sess_, nullptr, inNames, &inTensor, 1, outNames, 2, outTensors), err);
    api->ReleaseValue(inTensor);
    if (!ok) {
        if (outTensors[0]) api->ReleaseValue(outTensors[0]);
        if (outTensors[1]) api->ReleaseValue(outTensors[1]);
        return false;
    }

    float *lmRaw = nullptr;
    float *flagRaw = nullptr;
    const bool okPtr =
        ort_check(api, api->GetTensorMutableData(outTensors[0], reinterpret_cast<void **>(&lmRaw)), err) &&
        ort_check(api, api->GetTensorMutableData(outTensors[1], reinterpret_cast<void **>(&flagRaw)), err);

    if (okPtr && lmRaw && flagRaw) {
        outPresence = sigmoid(flagRaw[0]);
        if (outPresence >= kLmPresenceThresh) {
            outLandmarks.resize(kRequiredLandmarks);
            const float invW = 1.0f / static_cast<float>(width);
            const float invH = 1.0f / static_cast<float>(height);
            const float zScale = (roi.side * invCrop) * invW;
            for (size_t i = 0; i < kRequiredLandmarks; ++i) {
                const float ux = lmRaw[i * 3 + 0];
                const float uy = lmRaw[i * 3 + 1];
                const float uz = lmRaw[i * 3 + 2];
                const float dx = (ux * invCrop - 0.5f) * roi.side;
                const float dy = (uy * invCrop - 0.5f) * roi.side;
                const float px = roi.cx + dx * cosR - dy * sinR;
                const float py = roi.cy + dx * sinR + dy * cosR;
                outLandmarks[i] = Landmark3{px * invW, py * invH, uz * zScale};
            }
        }
    }

    api->ReleaseValue(outTensors[0]);
    api->ReleaseValue(outTensors[1]);
    return okPtr;
}

bool FaceTracker::run_selfie_segmenter(
    const uint8_t *bgra,
    int width,
    int height,
    int strideBytes,
    std::vector<float> &outMask256) {

    if (!ready_ || !seg_sess_ || !bgra || width <= 0 || height <= 0) {
        return false;
    }

    const float scaleX = static_cast<float>(width) / static_cast<float>(kSegSize);
    const float scaleY = static_cast<float>(height) / static_cast<float>(kSegSize);
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int y = 0; y < kSegSize; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * scaleY - 0.5f;
        float *dstRow = seg_in_.data() + static_cast<size_t>(y) * kSegSize * 3;
        for (int x = 0; x < kSegSize; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * scaleX - 0.5f;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            sample_bgra_bilinear(bgra, width, height, strideBytes, sx, sy, r, g, b);
            float *px = dstRow + static_cast<size_t>(x) * 3;
            px[0] = r * kInv255;
            px[1] = g * kInv255;
            px[2] = b * kInv255;
        }
    }

    const OrtApi *api = ort_.api();
    const int64_t inShape[4] = {1, kSegSize, kSegSize, 3};
    OrtValue *inTensor = nullptr;
    std::string err;
    if (!ort_check(api, api->CreateTensorWithDataAsOrtValue(
            mem_info_, seg_in_.data(), seg_in_.size() * sizeof(float),
            inShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inTensor), err)) {
        return false;
    }

    const char *inNames[1] = {"input_1"};
    const char *outNames[1] = {"activation_10"};
    OrtValue *outTensor = nullptr;
    const bool ok = ort_check(api, api->Run(
        seg_sess_, nullptr, inNames, &inTensor, 1, outNames, 1, &outTensor), err);
    api->ReleaseValue(inTensor);
    if (!ok) {
        if (outTensor) api->ReleaseValue(outTensor);
        return false;
    }

    float *maskRaw = nullptr;
    const bool okPtr = ort_check(api, api->GetTensorMutableData(outTensor, reinterpret_cast<void **>(&maskRaw)), err);
    if (okPtr && maskRaw) {
        outMask256.assign(maskRaw, maskRaw + static_cast<size_t>(kSegSize) * kSegSize);
    }
    api->ReleaseValue(outTensor);
    return okPtr;
}

TrackResult FaceTracker::process_bgra(
    const uint8_t *bgra,
    int width,
    int height,
    int strideBytes,
    uint64_t nowMs,
    const TrackOptions &opts) {

    TrackResult out{};
    if (!ready_ || !bgra || width <= 0 || height <= 0 || strideBytes < width * 4) {
        reset_state("not_ready");
        out.action = (opts.mode == RenderMode::FaceOnly) ? OutputAction::BlankChroma : OutputAction::BlankBlack;
        out.statusText = "Blocked (models not ready)";
        return out;
    }

    // 1. Run BlazeFace detector once per frame (0.5 ms CPU) to feed both ROI proposals (>= 0.50)
    //    and the independent safety gate (>= 0.65).
    std::vector<RawDetection> dets;
    if (!run_face_detector(bgra, width, height, strideBytes, kRoiProposalScore, dets)) {
        reset_state("detector_error");
        out.action = (opts.mode == RenderMode::FaceOnly) ? OutputAction::BlankChroma : OutputAction::BlankBlack;
        out.statusText = "Blocked (detector error)";
        return out;
    }

    std::vector<PixelBox> safetyDets;
    for (const auto &d : dets) {
        if (d.score >= kSafetyDetScore) {
            safetyDets.push_back(d.box);
        }
    }

    // 2. Build candidate ROIs: temporal previous-frame tracks first (keeps 35-70 deg profile turns
    //    locked even after frontal detector drops out), then any new non-overlapping detector boxes.
    std::vector<FaceRoi> rois;
    rois.reserve(kMaxFaces);
    for (const auto &prevFace : prev_raw_faces_) {
        if (static_cast<int>(rois.size()) >= kMaxFaces) break;
        rois.push_back(roi_from_landmarks(prevFace, width, height));
    }
    for (const auto &d : dets) {
        if (static_cast<int>(rois.size()) >= kMaxFaces) break;
        const FaceRoi cand = roi_from_detection(d);
        bool overlaps = false;
        for (const auto &existing : rois) {
            if (roi_iou(existing.cx, existing.cy, existing.side, cand.cx, cand.cy, cand.side) > 0.30f) {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) {
            rois.push_back(cand);
        }
    }

    // 3. Run 468-pt FaceLandmarker on each ROI and deduplicate overlapping results.
    struct LmCand {
        ValidatedFace face;
        float presence;
    };
    std::vector<LmCand> lmCands;
    std::vector<Landmark3> lmBuf;
    for (const auto &roi : rois) {
        float presence = 0.0f;
        if (run_landmarks_roi(bgra, width, height, strideBytes, roi, lmBuf, presence) && !lmBuf.empty()) {
            if (auto vf = validate_landmark_face(lmBuf)) {
                lmCands.push_back({*vf, presence});
            }
        }
    }
    std::sort(lmCands.begin(), lmCands.end(), [](const LmCand &a, const LmCand &b) {
        return a.presence > b.presence;
    });

    std::vector<std::vector<Landmark3>> rawLandmarks;
    std::vector<NormBox> keptBoxes;
    prev_raw_faces_.clear();
    for (const auto &c : lmCands) {
        bool dup = false;
        for (const auto &kb : keptBoxes) {
            if (box_overlap_metrics(c.face.box, kb).iou > 0.40f) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            keptBoxes.push_back(c.face.box);
            prev_raw_faces_.push_back(c.face.landmarks);
            rawLandmarks.emplace_back(c.face.landmarks.begin(), c.face.landmarks.end());
        }
    }

    // 4. FaceOnly mode never renders raw background pixels.
    if (opts.mode == RenderMode::FaceOnly) {
        if (prev_raw_faces_.empty()) {
            landmark_smoother_.reset();
            out.action = OutputAction::BlankChroma;
            out.statusText = "Face Only (blank)";
            return out;
        }
        out.action = OutputAction::FaceOnlyMesh;
        out.faces = landmark_smoother_.update(prev_raw_faces_);
        out.statusText = "Face Only";
        return out;
    }

    // 5. ShowBackground mode: fail-closed evaluation + temporal SafetyGate.
    const FrameCheck check = evaluate_background_frame(
        rawLandmarks, safetyDets, width, height, true, true);
    const GateVerdict verdict = safety_gate_.update(check);

    if (!verdict.allowVideo) {
        landmark_smoother_.reset();

        std::vector<NormBox> normDets;
        for (const auto &pb : safetyDets) {
            if (auto nb = normalize_detection_box(pb, width, height)) {
                normDets.push_back(*nb);
            }
        }

        const bool hasRecentFace =
            last_safe_face_box_.has_value() &&
            nowMs >= last_safe_face_ts_ &&
            (nowMs - last_safe_face_ts_ <= kHeadFallbackMaxAgeMs);

        if (opts.allowHeadFallback &&
            hasRecentFace &&
            seg_sess_ != nullptr &&
            verdict.reason != "unmasked_face" &&
            normDets.size() <= 1) {

            if (run_selfie_segmenter(bgra, width, height, strideBytes, seg_mask_)) {
                const auto headRes = compute_head_fallback_box(
                    seg_mask_.data(), kSegSize, kSegSize, last_safe_face_box_, normDets);
                if (headRes.ok) {
                    out.action = OutputAction::HeadMosaic;
                    out.regionBoxes.push_back(fallback_smoother_.update(headRes.box));
                    out.statusText = (verdict.reason == "locking")
                        ? ("Locking " + std::to_string(verdict.streak) + "/" + std::to_string(verdict.required))
                        : "Protected (side profile)";
                    return out;
                }
            }
        }

        fallback_smoother_.reset();
        out.action = OutputAction::FullMosaic;
        out.statusText = (verdict.reason == "locking")
            ? ("Locking " + std::to_string(verdict.streak) + "/" + std::to_string(verdict.required))
            : "Full Mosaic Shield";
        return out;
    }

    // 6. Frame verified: record single-user anchor, smooth landmarks, and pad any extra det boxes.
    if (verdict.boxes.size() == 1) {
        last_safe_face_box_ = verdict.boxes[0];
        last_safe_face_ts_ = nowMs;
    }
    fallback_smoother_.reset();

    out.action = OutputAction::ProtectedFaces;
    out.faces = landmark_smoother_.update(verdict.faces);
    for (const auto &d : verdict.extraDetBoxes) {
        const float px = d.width * 0.2f;
        const float py = d.height * 0.2f;
        const float minX = std::max(0.0f, d.minX - px);
        const float minY = std::max(0.0f, d.minY - py);
        const float maxX = std::min(1.0f, d.maxX + px);
        const float maxY = std::min(1.0f, d.maxY + py);
        out.regionBoxes.push_back(NormBox{
            minX, minY, maxX, maxY, maxX - minX, maxY - minY,
            (minX + maxX) * 0.5f, (minY + maxY) * 0.5f,
        });
    }
    out.statusText = (out.faces.size() == 1)
        ? "Protected (1 face)"
        : ("Protected (" + std::to_string(out.faces.size()) + " faces)");
    return out;
}

} // namespace mosaic
