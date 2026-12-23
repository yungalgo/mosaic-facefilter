// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "ort_loader.hpp"
#include "safety.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace mosaic {

enum class RenderMode {
    ShowBackground = 0,
    FaceOnly = 1,
};

enum class OutputAction {
    BlankBlack = 0,      // Camera offline / error (opaque black)
    BlankChroma = 1,     // FaceOnly with 0 faces (opaque chroma green)
    FullMosaic = 2,      // Full-frame 16x12 opaque mosaic (startup / empty room / unmasked multi-head)
    HeadMosaic = 3,      // Room crisp + localized rounded opaque mosaic over side-turned head
    ProtectedFaces = 4,  // Room crisp + 468-pt opaque face meshes (+ optional extraDet region mosaics)
    FaceOnlyMesh = 5,    // Chroma green + 468-pt opaque face meshes (no background)
};

struct TrackOptions {
    RenderMode mode = RenderMode::ShowBackground;
    bool allowHeadFallback = true;
    int intraOpThreads = 4;
};

struct TrackResult {
    OutputAction action = OutputAction::BlankBlack;
    std::vector<FaceLandmarks> faces;
    std::vector<NormBox> regionBoxes;
    std::string statusText;
};

struct RawDetection {
    PixelBox box{};
    float score = 0.0f;
    float rightEyeX = 0.0f;
    float rightEyeY = 0.0f;
    float leftEyeX = 0.0f;
    float leftEyeY = 0.0f;
};

struct TrackerPaths {
    std::filesystem::path ortLibrary;
    std::filesystem::path faceDetectorOnnx;
    std::filesystem::path faceLandmarksOnnx;
    std::filesystem::path selfieSegmenterOnnx; // Optional: if missing, falls back cleanly to FullMosaic
};

class FaceTracker {
public:
    FaceTracker() = default;
    ~FaceTracker();

    FaceTracker(const FaceTracker &) = delete;
    FaceTracker &operator=(const FaceTracker &) = delete;

    bool init(const TrackerPaths &paths, int intraOpThreads, std::string &errOut);
    void shutdown();
    bool is_ready() const { return ready_; }

    // Reset temporal safety state (camera switch, mode change, resolution change, stale feed).
    void reset_state(const std::string &reason, bool clearLastFace = false);

    // Run full fail-closed detection + tracking + fallback pipeline on one BGRA32 top-down frame.
    TrackResult process_bgra(
        const uint8_t *bgra,
        int width,
        int height,
        int strideBytes,
        uint64_t nowMs,
        const TrackOptions &opts);

    // Direct accessors for testing individual models.
    bool run_face_detector(
        const uint8_t *bgra,
        int width,
        int height,
        int strideBytes,
        float minScore,
        std::vector<RawDetection> &outDets);

    bool run_selfie_segmenter(
        const uint8_t *bgra,
        int width,
        int height,
        int strideBytes,
        std::vector<float> &outMask256);

private:
    struct FaceRoi {
        float cx = 0.0f;
        float cy = 0.0f;
        float side = 0.0f;
        float rotation = 0.0f; // radians
    };

    bool run_landmarks_roi(
        const uint8_t *bgra,
        int width,
        int height,
        int strideBytes,
        const FaceRoi &roi,
        std::vector<Landmark3> &outLandmarks,
        float &outPresence);

    void build_anchors();
    static FaceRoi roi_from_detection(const RawDetection &det);
    static FaceRoi roi_from_landmarks(const FaceLandmarks &lm, int width, int height);

    OrtLibrary ort_;
    OrtEnv *env_ = nullptr;
    OrtMemoryInfo *mem_info_ = nullptr;
    OrtSession *det_sess_ = nullptr;
    OrtSession *lm_sess_ = nullptr;
    OrtSession *seg_sess_ = nullptr;
    bool ready_ = false;

    std::vector<std::pair<float, float>> anchors_; // 896 BlazeFace short-range anchors

    // Reusable hot-path scratch buffers (zero per-frame heap churn).
    std::vector<float> det_in_;   // 128 * 128 * 3
    std::vector<float> lm_in_;    // 256 * 256 * 3
    std::vector<float> seg_in_;   // 256 * 256 * 3
    std::vector<float> seg_mask_; // 256 * 256

    // Temporal tracking + fail-closed safety state.
    std::vector<FaceLandmarks> prev_raw_faces_;
    SafetyGate safety_gate_{kDefaultLockFrames};
    LandmarkSmoother landmark_smoother_;
    FallbackBoxSmoother fallback_smoother_;
    std::optional<NormBox> last_safe_face_box_;
    uint64_t last_safe_face_ts_ = 0;
};

} // namespace mosaic
