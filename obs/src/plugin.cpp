// SPDX-License-Identifier: GPL-2.0-or-later
#include "capture.hpp"
#include "mesh_data.hpp"
#include "tracker.hpp"

#include <obs-module.h>
#include <graphics/vec2.h>
#include <graphics/vec3.h>
#include <graphics/vec4.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

OBS_DECLARE_MODULE()

namespace {

using namespace mosaic;

constexpr uint32_t kCanonSize = 512;
constexpr size_t kMaxFacesRender = 5;
constexpr uint64_t kStaleFrameMs = 1500;

constexpr float kFaceScaleX = 1.0f;
constexpr float kFaceScaleYUp = 1.0f;
constexpr float kFaceScaleYDown = 1.1f;

constexpr float kFullMosaicU = 16.0f;
constexpr float kFullMosaicV = 12.0f;
constexpr float kHeadMosaicU = 36.0f;
constexpr float kHeadMosaicV = 27.0f;

inline vec4 make_vec4(float x, float y, float z, float w) {
    vec4 v{};
    vec4_set(&v, x, y, z, w);
    return v;
}

uint64_t steady_now_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

std::filesystem::path utf8_to_path(const char *utf8) {
    if (!utf8 || !utf8[0]) return {};
#ifdef _WIN32
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, nullptr, 0);
    if (needed <= 1) return {};
    std::wstring w(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8, -1, w.data(), needed);
    return std::filesystem::path(w);
#else
    return std::filesystem::path(utf8);
#endif
}

std::filesystem::path resolve_module_file(const char *relPath) {
    char *raw = obs_module_file(relPath);
    if (!raw) return {};
    std::filesystem::path p = utf8_to_path(raw);
    bfree(raw);
    return p;
}

void parse_resolution(const char *resStr, int &w, int &h) {
    if (resStr && std::string(resStr) == "1280x720") {
        w = 1280;
        h = 720;
    } else {
        w = 640;
        h = 480;
    }
}

enum class FramingPreset {
    Corner5x4 = 0,
    Standard4x3 = 1,
    Square1x1 = 2,
    Portrait4x5 = 3,
    FullCamera = 4,
};

FramingPreset parse_framing(const char *s) {
    if (!s) return FramingPreset::Corner5x4;
    const std::string v(s);
    if (v == "4:3") return FramingPreset::Standard4x3;
    if (v == "1:1") return FramingPreset::Square1x1;
    if (v == "4:5") return FramingPreset::Portrait4x5;
    if (v == "full") return FramingPreset::FullCamera;
    return FramingPreset::Corner5x4;
}

// Returns -1 for Auto (32% of OBS canvas height), 0 for Native camera size, or explicit px height.
int parse_output_height(const char *s) {
    if (!s) return -1;
    const std::string v(s);
    if (v == "360") return 360;
    if (v == "480") return 480;
    if (v == "720") return 720;
    if (v == "native") return 0;
    return -1;
}

uint32_t resolve_output_height(int outputHeightSetting) {
    if (outputHeightSetting == -1) {
        obs_video_info ovi{};
        if (obs_get_video_info(&ovi) && ovi.base_height >= 240) {
            const uint32_t h = static_cast<uint32_t>(std::lround(static_cast<double>(ovi.base_height) * 0.32));
            return std::max<uint32_t>(64, (h + 1u) & ~1u);
        }
        return 360;
    }
    return static_cast<uint32_t>(std::max(0, outputHeightSetting));
}

struct CropLayout {
    uint32_t subX = 0;
    uint32_t subY = 0;
    uint32_t subW = 600;
    uint32_t subH = 480;
    uint32_t outW = 450;
    uint32_t outH = 360;
};

CropLayout compute_crop_layout(uint32_t srcW, uint32_t srcH, FramingPreset framing, int outputHeightSetting, int zoomPct) {
    const uint32_t W = std::max<uint32_t>(16, srcW);
    const uint32_t H = std::max<uint32_t>(16, srcH);
    const float fw = static_cast<float>(W);
    const float fh = static_cast<float>(H);
    const float srcRatio = fw / fh;

    float targetRatio = srcRatio;
    switch (framing) {
    case FramingPreset::Corner5x4:   targetRatio = 5.0f / 4.0f; break;
    case FramingPreset::Standard4x3: targetRatio = 4.0f / 3.0f; break;
    case FramingPreset::Square1x1:   targetRatio = 1.0f; break;
    case FramingPreset::Portrait4x5: targetRatio = 4.0f / 5.0f; break;
    case FramingPreset::FullCamera:  targetRatio = srcRatio; break;
    }

    float baseW = fw;
    float baseH = fh;
    if (srcRatio > targetRatio) {
        baseH = fh;
        baseW = fh * targetRatio;
    } else {
        baseW = fw;
        baseH = fw / targetRatio;
    }

    const float zoom = std::max(1.0f, std::min(1.6f, static_cast<float>(zoomPct) / 100.0f));
    const uint32_t subW = std::max<uint32_t>(16, std::min(W, static_cast<uint32_t>(std::lround(baseW / zoom))));
    const uint32_t subH = std::max<uint32_t>(16, std::min(H, static_cast<uint32_t>(std::lround(baseH / zoom))));
    const uint32_t subX = (W - subW) / 2;
    const uint32_t subY = (H - subH) / 2;

    uint32_t outW = subW;
    uint32_t outH = subH;
    const uint32_t targetH = resolve_output_height(outputHeightSetting);
    if (targetH > 0) {
        outH = targetH;
        const uint32_t rawW = static_cast<uint32_t>(
            std::lround(static_cast<float>(outH) * static_cast<float>(subW) / static_cast<float>(subH)));
        outW = std::max<uint32_t>(16, (rawW + 1u) & ~1u);
    }

    return CropLayout{subX, subY, subW, subH, outW, outH};
}

struct MosaicCameraSource {
    // Configuration (guarded by cfg_mtx_ when read by worker thread)
    std::mutex cfg_mtx_;
    std::string device_id_;
    int pref_w_ = 640;
    int pref_h_ = 480;
    RenderMode mode_ = RenderMode::ShowBackground;
    bool head_fallback_ = true;
    int tiles_u_ = 12;
    int tiles_v_ = 14;
    bool flip_h_ = false;
    FramingPreset framing_ = FramingPreset::Corner5x4;
    int output_height_ = -1;
    int zoom_pct_ = 100;

    std::atomic<uint32_t> out_w_{450};
    std::atomic<uint32_t> out_h_{360};
    bool logged_layout_ = false;

    // Tracker + mesh data (tracker_ is accessed from capture callback thread or during lifecycle reset)
    std::mutex tracker_mtx_;
    FaceTracker tracker_;
    CanonicalMeshData mesh_;
    CameraCapture capture_;

    // Shared snapshot handoff between worker thread and OBS graphics thread
    std::mutex frame_mtx_;
    std::vector<uint8_t> pending_bgra_;
    int pending_w_ = 640;
    int pending_h_ = 480;
    TrackResult pending_result_{};
    uint64_t pending_ts_ms_ = 0;
    bool pending_dirty_ = false;
    bool pending_offline_ = true;

    // Render-thread-only state
    std::vector<uint8_t> upload_bgra_;
    uint32_t cur_w_ = 640;
    uint32_t cur_h_ = 480;
    TrackResult cur_result_{};
    uint64_t last_frame_ts_ms_ = 0;
    bool camera_offline_ = true;

    // Status introspection (atomic/mutex-safe for proc_handler)
    std::mutex status_mtx_;
    std::string status_text_ = "Initializing";
    int status_action_ = static_cast<int>(OutputAction::BlankBlack);
    int status_faces_ = 0;

    // OBS GPU resources (graphics thread only)
    gs_effect_t *effect_ = nullptr;
    gs_eparam_t *param_image_ = nullptr;
    gs_eparam_t *param_grid_ = nullptr;
    gs_eparam_t *param_box_ = nullptr;

    gs_texture_t *camera_tex_ = nullptr;
    uint32_t camera_tex_w_ = 0;
    uint32_t camera_tex_h_ = 0;

    gs_texrender_t *fbo_out_ = nullptr;
    gs_texrender_t *fbo_canon_[kMaxFacesRender] = {};
    gs_texrender_t *fbo_small_ = nullptr;

    gs_vertbuffer_t *vb_pass_a_ = nullptr;
    gs_vertbuffer_t *vb_pass_b_ = nullptr;
    size_t vb_num_verts_ = 0;

    bool gpu_ready_ = false;

    MosaicCameraSource() {
        cur_result_.action = OutputAction::BlankBlack;
        init_assets_and_gpu();
    }

    ~MosaicCameraSource() {
        capture_.stop();
        {
            std::lock_guard<std::mutex> lock(tracker_mtx_);
            tracker_.shutdown();
        }
        destroy_gpu();
    }

    void publish_status(const std::string &text, OutputAction action, size_t faces) {
        std::lock_guard<std::mutex> lock(status_mtx_);
        status_text_ = text;
        status_action_ = static_cast<int>(action);
        status_faces_ = static_cast<int>(faces);
    }

    void init_assets_and_gpu() {
        std::string err;
        const auto uvPath = resolve_module_file("canonical_468_uv.json");
        const auto triPath = resolve_module_file("triangulation_468.json");
        if (!load_canonical_mesh(uvPath, triPath, mesh_, err)) {
            blog(LOG_ERROR, "[mosaic-camera] Failed to load canonical mesh: %s", err.c_str());
            publish_status("Blocked (missing mesh data)", OutputAction::BlankBlack, 0);
            return;
        }

        TrackerPaths paths{};
#ifdef _WIN32
        paths.ortLibrary = resolve_module_file("bin/onnxruntime.dll");
#elif defined(__APPLE__)
        paths.ortLibrary = resolve_module_file("bin/libonnxruntime.dylib");
#else
        paths.ortLibrary = resolve_module_file("bin/libonnxruntime.so");
#endif
        paths.faceDetectorOnnx = resolve_module_file("models/face_detector.onnx");
        paths.faceLandmarksOnnx = resolve_module_file("models/face_landmarks_detector.onnx");
        paths.selfieSegmenterOnnx = resolve_module_file("models/selfie_segmenter.onnx");

        {
            std::lock_guard<std::mutex> lock(tracker_mtx_);
            if (!tracker_.init(paths, 4, err)) {
                blog(LOG_ERROR, "[mosaic-camera] Failed to initialize ONNX tracker: %s", err.c_str());
                publish_status("Blocked (models not ready)", OutputAction::BlankBlack, 0);
                return;
            }
        }

        obs_enter_graphics();
        char *fxPath = obs_module_file("mosaic.effect");
        if (fxPath) {
            char *fxErr = nullptr;
            effect_ = gs_effect_create_from_file(fxPath, &fxErr);
            if (!effect_) {
                blog(LOG_ERROR, "[mosaic-camera] Failed to compile mosaic.effect: %s",
                     fxErr ? fxErr : "unknown");
            }
            if (fxErr) bfree(fxErr);
            bfree(fxPath);
        }

        if (effect_) {
            param_image_ = gs_effect_get_param_by_name(effect_, "image");
            param_grid_ = gs_effect_get_param_by_name(effect_, "uGrid");
            param_box_ = gs_effect_get_param_by_name(effect_, "uBox");

            fbo_out_ = gs_texrender_create(GS_RGBA, GS_Z16);
            for (size_t i = 0; i < kMaxFacesRender; ++i) {
                fbo_canon_[i] = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
            }
            fbo_small_ = gs_texrender_create(GS_RGBA, GS_ZS_NONE);

            vb_num_verts_ = mesh_.indices.size();
            auto make_mesh_vb = [&](size_t numVerts) -> gs_vertbuffer_t * {
                auto *vbd = gs_vbdata_create();
                vbd->num = numVerts;
                vbd->points = static_cast<vec3 *>(bzalloc(sizeof(vec3) * numVerts));
                vbd->num_tex = 1;
                vbd->tvarray = static_cast<gs_tvertarray *>(bzalloc(sizeof(gs_tvertarray)));
                vbd->tvarray[0].width = 2;
                vbd->tvarray[0].array = bzalloc(sizeof(vec2) * numVerts);
                return gs_vertexbuffer_create(vbd, GS_DYNAMIC);
            };
            vb_pass_a_ = make_mesh_vb(vb_num_verts_);
            vb_pass_b_ = make_mesh_vb(vb_num_verts_);

            gpu_ready_ = (fbo_out_ != nullptr && fbo_small_ != nullptr &&
                          vb_pass_a_ != nullptr && vb_pass_b_ != nullptr &&
                          fbo_canon_[0] != nullptr);
        }
        obs_leave_graphics();

        if (!gpu_ready_) {
            blog(LOG_ERROR, "[mosaic-camera] Failed to initialize OBS GPU resources");
            publish_status("Blocked (GPU init failed)", OutputAction::BlankBlack, 0);
        } else {
            blog(LOG_INFO, "[mosaic-camera] Initialized ONNX tracker and GPU mosaic pipeline");
            publish_status("Starting camera", OutputAction::BlankBlack, 0);
        }
    }

    void destroy_gpu() {
        obs_enter_graphics();
        if (vb_pass_a_) { gs_vertexbuffer_destroy(vb_pass_a_); vb_pass_a_ = nullptr; }
        if (vb_pass_b_) { gs_vertexbuffer_destroy(vb_pass_b_); vb_pass_b_ = nullptr; }
        if (fbo_small_) { gs_texrender_destroy(fbo_small_); fbo_small_ = nullptr; }
        for (size_t i = 0; i < kMaxFacesRender; ++i) {
            if (fbo_canon_[i]) { gs_texrender_destroy(fbo_canon_[i]); fbo_canon_[i] = nullptr; }
        }
        if (fbo_out_) { gs_texrender_destroy(fbo_out_); fbo_out_ = nullptr; }
        if (camera_tex_) { gs_texture_destroy(camera_tex_); camera_tex_ = nullptr; }
        if (effect_) { gs_effect_destroy(effect_); effect_ = nullptr; }
        obs_leave_graphics();
        gpu_ready_ = false;
    }

    void mark_offline(const std::string &reason) {
        RenderMode mode;
        {
            std::lock_guard<std::mutex> lock(cfg_mtx_);
            mode = mode_;
        }
        {
            std::lock_guard<std::mutex> lock(tracker_mtx_);
            tracker_.reset_state(reason, true);
        }
        const OutputAction blankAct =
            (mode == RenderMode::FaceOnly) ? OutputAction::BlankChroma : OutputAction::BlankBlack;
        {
            std::lock_guard<std::mutex> lock(frame_mtx_);
            pending_offline_ = true;
            pending_result_ = TrackResult{};
            pending_result_.action = blankAct;
            pending_result_.statusText = "Blocked (" + reason + ")";
            pending_dirty_ = true;
        }
        publish_status("Blocked (" + reason + ")", blankAct, 0);
    }

    void on_camera_frame(const uint8_t *bgra, int w, int h, uint64_t nowMs) {
        TrackOptions opts{};
        {
            std::lock_guard<std::mutex> lock(cfg_mtx_);
            opts.mode = mode_;
            opts.allowHeadFallback = head_fallback_;
        }

        TrackResult res{};
        {
            std::lock_guard<std::mutex> lock(tracker_mtx_);
            res = tracker_.process_bgra(bgra, w, h, w * 4, nowMs, opts);
        }

        {
            std::lock_guard<std::mutex> lock(frame_mtx_);
            const size_t bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4;
            pending_bgra_.assign(bgra, bgra + bytes);
            pending_w_ = w;
            pending_h_ = h;
            pending_result_ = res;
            pending_ts_ms_ = nowMs;
            pending_offline_ = false;
            pending_dirty_ = true;
        }
        publish_status(res.statusText, res.action, res.faces.size());
    }

    void update(obs_data_t *settings) {
        const char *devStr = obs_data_get_string(settings, "device_id");
        const char *resStr = obs_data_get_string(settings, "resolution");
        const char *modeStr = obs_data_get_string(settings, "mode");
        const bool headFb = obs_data_get_bool(settings, "head_fallback");
        const int tu = std::max(6, std::min(24, static_cast<int>(obs_data_get_int(settings, "tiles_u"))));
        const int tv = std::max(6, std::min(28, static_cast<int>(obs_data_get_int(settings, "tiles_v"))));
        const bool flipH = obs_data_get_bool(settings, "flip_h");
        const FramingPreset newFraming = parse_framing(obs_data_get_string(settings, "framing"));
        const int newOutH = parse_output_height(obs_data_get_string(settings, "output_size"));
        const int newZoom = std::max(100, std::min(160, static_cast<int>(obs_data_get_int(settings, "zoom_pct"))));

        int newW = 640, newH = 480;
        parse_resolution(resStr, newW, newH);
        const RenderMode newMode =
            (modeStr && std::string(modeStr) == "face_only") ? RenderMode::FaceOnly : RenderMode::ShowBackground;
        const std::string newDev = devStr ? devStr : "";

        bool needRestartCamera = false;
        bool modeChanged = false;
        {
            std::lock_guard<std::mutex> lock(cfg_mtx_);
            needRestartCamera = !capture_.is_running() ||
                                newDev != device_id_ ||
                                newW != pref_w_ ||
                                newH != pref_h_;
            modeChanged = (newMode != mode_);
            device_id_ = newDev;
            pref_w_ = newW;
            pref_h_ = newH;
            mode_ = newMode;
            head_fallback_ = headFb;
            tiles_u_ = tu;
            tiles_v_ = tv;
            flip_h_ = flipH;
            framing_ = newFraming;
            output_height_ = newOutH;
            zoom_pct_ = newZoom;
        }
        const auto lay = compute_crop_layout(cur_w_, cur_h_, newFraming, newOutH, newZoom);
        out_w_.store(lay.outW);
        out_h_.store(lay.outH);

        if (modeChanged) {
            mark_offline("mode_changed");
        }

        if (needRestartCamera && gpu_ready_) {
            mark_offline("starting_camera");
            capture_.start(
                newDev,
                newW,
                newH,
                [this](const uint8_t *bgra, int w, int h, uint64_t nowMs) {
                    on_camera_frame(bgra, w, h, nowMs);
                },
                [this](const std::string &reason) {
                    mark_offline(reason);
                });
        }
    }

    void video_tick() {
        if (!gpu_ready_) return;

        bool hasUpdate = false;
        bool offline = false;
        int newW = 0, newH = 0;
        TrackResult newRes{};
        uint64_t newTs = 0;

        {
            std::lock_guard<std::mutex> lock(frame_mtx_);
            if (pending_dirty_) {
                hasUpdate = true;
                offline = pending_offline_;
                if (!offline) {
                    upload_bgra_.swap(pending_bgra_);
                    newW = pending_w_;
                    newH = pending_h_;
                    newTs = pending_ts_ms_;
                }
                newRes = std::move(pending_result_);
                pending_dirty_ = false;
            }
        }

        if (hasUpdate) {
            camera_offline_ = offline;
            cur_result_ = std::move(newRes);
            if (!offline && newW > 0 && newH > 0 &&
                upload_bgra_.size() == static_cast<size_t>(newW) * static_cast<size_t>(newH) * 4) {
                cur_w_ = static_cast<uint32_t>(newW);
                cur_h_ = static_cast<uint32_t>(newH);
                last_frame_ts_ms_ = newTs;

                obs_enter_graphics();
                if (!camera_tex_ || camera_tex_w_ != cur_w_ || camera_tex_h_ != cur_h_) {
                    if (camera_tex_) gs_texture_destroy(camera_tex_);
                    const uint8_t *src = upload_bgra_.data();
                    camera_tex_ = gs_texture_create(cur_w_, cur_h_, GS_BGRA, 1, &src, GS_DYNAMIC);
                    camera_tex_w_ = cur_w_;
                    camera_tex_h_ = cur_h_;
                } else {
                    gs_texture_set_image(camera_tex_, upload_bgra_.data(), cur_w_ * 4, false);
                }
                obs_leave_graphics();
            }
        }

        // Stale frame watchdog: fail closed if camera freezes for > 1500 ms.
        if (!camera_offline_ && last_frame_ts_ms_ > 0) {
            const uint64_t now = steady_now_ms();
            if (now > last_frame_ts_ms_ && (now - last_frame_ts_ms_ > kStaleFrameMs)) {
                camera_offline_ = true;
                RenderMode mode;
                {
                    std::lock_guard<std::mutex> lock(cfg_mtx_);
                    mode = mode_;
                }
                cur_result_ = TrackResult{};
                cur_result_.action =
                    (mode == RenderMode::FaceOnly) ? OutputAction::BlankChroma : OutputAction::BlankBlack;
                publish_status("Blocked (camera stale)", cur_result_.action, 0);
            }
        }
    }

    void fill_face_vertex_buffers(const FaceLandmarks &lm, uint32_t W, uint32_t H) {
        const float fw = static_cast<float>(W);
        const float fh = static_cast<float>(H);
        const float invW = 1.0f / fw;
        const float invH = 1.0f / fh;

        float centerX = 0.0f, centerY = 0.0f;
        float zmin = std::numeric_limits<float>::infinity();
        float zmax = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < kRequiredLandmarks; ++i) {
            centerX += lm[i].x;
            centerY += lm[i].y;
            if (lm[i].z < zmin) zmin = lm[i].z;
            if (lm[i].z > zmax) zmax = lm[i].z;
        }
        centerX = (centerX / static_cast<float>(kRequiredLandmarks)) * fw;
        centerY = (centerY / static_cast<float>(kRequiredLandmarks)) * fh;
        const float zSpan = (zmax - zmin) + 1e-6f;

        gs_vb_data *da = gs_vertexbuffer_get_data(vb_pass_a_);
        gs_vb_data *db = gs_vertexbuffer_get_data(vb_pass_b_);
        auto *uvA = static_cast<vec2 *>(da->tvarray[0].array);
        auto *uvB = static_cast<vec2 *>(db->tvarray[0].array);

        const bool isOpenGL = (gs_get_device_type() == GS_DEVICE_OPENGL);

        for (size_t t = 0; t < vb_num_verts_; ++t) {
            const uint16_t idx = mesh_.indices[t];
            const auto &p = lm[idx];

            const float sx = centerX + (p.x * fw - centerX) * kFaceScaleX;
            float sy = p.y * fh;
            if (sy > centerY) {
                sy = centerY + (sy - centerY) * kFaceScaleYDown;
            } else {
                sy = centerY + (sy - centerY) * kFaceScaleYUp;
            }

            // With gs_ortho(..., -1.0f, 1.0f):
            //  - OpenGL maps z = +0.90 to depth 0.05 (nearest) and z = -0.90 to depth 0.95 (farthest).
            //  - D3D11  maps z = -0.90 to depth 0.05 (nearest) and z = +0.90 to depth 0.95 (farthest).
            const float zFrac = (p.z - zmin) / zSpan;
            const float sz = isOpenGL ? (0.90f - 1.80f * zFrac) : (-0.90f + 1.80f * zFrac);
            const float u = mesh_.uvs[static_cast<size_t>(idx) * 2 + 0];
            const float v = mesh_.uvs[static_cast<size_t>(idx) * 2 + 1];

            // Pass A: rasterize into canonical UV space [0..1]x[0..1], sampling camera at (sx/W, sy/H).
            vec3_set(&da->points[t], u, v, 0.0f);
            vec2_set(&uvA[t], sx * invW, sy * invH);

            // Pass B: rasterize into screen space [0..W]x[0..H] with 3D depth sz, sampling canonical UV (u, v).
            vec3_set(&db->points[t], sx, sy, sz);
            vec2_set(&uvB[t], u, v);
        }

        gs_vertexbuffer_flush(vb_pass_a_);
        gs_vertexbuffer_flush(vb_pass_b_);
    }

    void draw_sprite_tech(const char *tech, gs_texture_t *tex, uint32_t w, uint32_t h) {
        gs_effect_set_texture(param_image_, tex);
        while (gs_effect_loop(effect_, tech)) {
            gs_draw_sprite(tex, 0, w, h);
        }
    }

    void prepare_canonical_mosaic_for_face(size_t faceIdx, const FaceLandmarks &lm, uint32_t W, uint32_t H, int tilesU, int tilesV) {
        fill_face_vertex_buffers(lm, W, H);
        gs_texrender_t *canon = fbo_canon_[faceIdx];

        // 1. PASS A: Unwrap face from camera_tex_ into 512x512 canonical UV space.
        const vec4 colorTransparent = make_vec4(0.0f, 0.0f, 0.0f, 0.0f);
        const vec4 colorFallbackSolid = make_vec4(0.08f, 0.08f, 0.08f, 1.0f);
        gs_texrender_reset(canon);
        if (gs_texrender_begin(canon, kCanonSize, kCanonSize)) {
            gs_ortho(0.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f);
            gs_clear(GS_CLEAR_COLOR, &colorTransparent, 1.0f, 0);
            gs_enable_blending(false);
            gs_enable_depth_test(false);
            gs_set_cull_mode(GS_NEITHER);

            gs_effect_set_texture(param_image_, camera_tex_);
            gs_load_vertexbuffer(vb_pass_a_);
            while (gs_effect_loop(effect_, "PassA")) {
                gs_draw(GS_TRIS, 0, static_cast<uint32_t>(vb_num_verts_));
            }
            gs_load_vertexbuffer(nullptr);
            gs_texrender_end(canon);
        }

        // 2. TILE DOWNSAMPLE: 4x4 box filter 512x512 -> tilesU x tilesV.
        gs_texrender_reset(fbo_small_);
        if (gs_texrender_begin(fbo_small_, static_cast<uint32_t>(tilesU), static_cast<uint32_t>(tilesV))) {
            gs_ortho(0.0f, static_cast<float>(tilesU), 0.0f, static_cast<float>(tilesV), -1.0f, 1.0f);
            gs_clear(GS_CLEAR_COLOR, &colorTransparent, 1.0f, 0);
            gs_enable_blending(false);
            gs_enable_depth_test(false);

            vec2 grid{};
            vec2_set(&grid, static_cast<float>(tilesU), static_cast<float>(tilesV));
            gs_effect_set_vec2(param_grid_, &grid);
            draw_sprite_tech("TileDownsample", gs_texrender_get_texture(canon),
                             static_cast<uint32_t>(tilesU), static_cast<uint32_t>(tilesV));
            gs_texrender_end(fbo_small_);
        }

        // 3. OPAQUE UPSAMPLE: Point-sample tilesU x tilesV -> 512x512 with solid opaque fallback.
        gs_texrender_reset(canon);
        if (gs_texrender_begin(canon, kCanonSize, kCanonSize)) {
            gs_ortho(0.0f, static_cast<float>(kCanonSize), 0.0f, static_cast<float>(kCanonSize), -1.0f, 1.0f);
            gs_clear(GS_CLEAR_COLOR, &colorFallbackSolid, 1.0f, 0);
            gs_enable_blending(false);
            gs_enable_depth_test(false);

            draw_sprite_tech("OpaqueBlit", gs_texrender_get_texture(fbo_small_), kCanonSize, kCanonSize);
            gs_texrender_end(canon);
        }
    }

    void video_render() {
        if (!gpu_ready_) return;

        int tilesU = 12, tilesV = 14;
        bool flipH = false;
        FramingPreset framing = FramingPreset::Corner5x4;
        int outputHeight = -1;
        int zoomPct = 100;
        {
            std::lock_guard<std::mutex> lock(cfg_mtx_);
            tilesU = tiles_u_;
            tilesV = tiles_v_;
            flipH = flip_h_;
            framing = framing_;
            outputHeight = output_height_;
            zoomPct = zoom_pct_;
        }

        const uint32_t W = std::max<uint32_t>(16, cur_w_);
        const uint32_t H = std::max<uint32_t>(16, cur_h_);
        const CropLayout crop = compute_crop_layout(W, H, framing, outputHeight, zoomPct);
        out_w_.store(crop.outW);
        out_h_.store(crop.outH);
        if (!logged_layout_ && camera_tex_) {
            logged_layout_ = true;
            blog(LOG_INFO, "[mosaic-camera] Active framing: cam=%ux%u crop=%ux%u out=%ux%u",
                 W, H, crop.subW, crop.subH, crop.outW, crop.outH);
        }

        // Fail-closed guard: if camera texture doesn't exist yet, force blank output.
        OutputAction action = cur_result_.action;
        if (!camera_tex_ || camera_offline_) {
            if (action != OutputAction::BlankChroma) {
                action = OutputAction::BlankBlack;
            }
        }

        gs_blend_state_push();
        const enum gs_cull_mode prevCull = gs_get_cull_mode();

        // Step 1: Precompute canonical mosaic textures BEFORE opening fbo_out_ (zero nested texrenders!).
        const size_t numFaces = std::min(cur_result_.faces.size(), kMaxFacesRender);
        const bool drawMeshes = (action == OutputAction::ProtectedFaces || action == OutputAction::FaceOnlyMesh);
        if (drawMeshes && camera_tex_) {
            for (size_t f = 0; f < numFaces; ++f) {
                prepare_canonical_mosaic_for_face(f, cur_result_.faces[f], W, H, tilesU, tilesV);
            }
        }

        // Step 2: Compose final frame into fbo_out_ (with dedicated GS_Z16 depth buffer).
        const vec4 colorBlack = make_vec4(0.0f, 0.0f, 0.0f, 1.0f);
        const vec4 colorChromaGreen = make_vec4(0.0f, 1.0f, 0.0f, 1.0f);
        gs_texrender_reset(fbo_out_);
        if (gs_texrender_begin(fbo_out_, W, H)) {
            gs_ortho(0.0f, static_cast<float>(W), 0.0f, static_cast<float>(H), -1.0f, 1.0f);
            gs_enable_blending(false);
            gs_enable_depth_test(false);
            gs_set_cull_mode(GS_NEITHER);

            switch (action) {
            case OutputAction::BlankBlack:
                gs_clear(GS_CLEAR_COLOR | GS_CLEAR_DEPTH, &colorBlack, 1.0f, 0);
                break;

            case OutputAction::BlankChroma:
                gs_clear(GS_CLEAR_COLOR | GS_CLEAR_DEPTH, &colorChromaGreen, 1.0f, 0);
                break;

            case OutputAction::FullMosaic: {
                gs_clear(GS_CLEAR_COLOR | GS_CLEAR_DEPTH, &colorBlack, 1.0f, 0);
                vec2 grid{};
                vec2_set(&grid, kFullMosaicU, kFullMosaicV);
                gs_effect_set_vec2(param_grid_, &grid);
                draw_sprite_tech("FullMosaic", camera_tex_, W, H);
                break;
            }

            case OutputAction::HeadMosaic: {
                gs_clear(GS_CLEAR_COLOR | GS_CLEAR_DEPTH, &colorBlack, 1.0f, 0);
                draw_sprite_tech("Blit", camera_tex_, W, H);
                vec2 grid{};
                vec2_set(&grid, kHeadMosaicU, kHeadMosaicV);
                gs_effect_set_vec2(param_grid_, &grid);
                for (const auto &b : cur_result_.regionBoxes) {
                    vec4 box{};
                    vec4_set(&box, b.minX, b.minY, b.maxX, b.maxY);
                    gs_effect_set_vec4(param_box_, &box);
                    draw_sprite_tech("RegionMosaic", camera_tex_, W, H);
                }
                break;
            }

            case OutputAction::ProtectedFaces:
            case OutputAction::FaceOnlyMesh: {
                if (action == OutputAction::ProtectedFaces) {
                    gs_clear(GS_CLEAR_COLOR | GS_CLEAR_DEPTH, &colorBlack, 1.0f, 0);
                    draw_sprite_tech("Blit", camera_tex_, W, H);
                } else {
                    gs_clear(GS_CLEAR_COLOR | GS_CLEAR_DEPTH, &colorChromaGreen, 1.0f, 0);
                }

                // PASS B: Render each face's 3D mosaic mesh with depth test enabled and blending OFF!
                gs_enable_depth_test(true);
                gs_depth_function(GS_LEQUAL);
                gs_enable_blending(false);

                for (size_t f = 0; f < numFaces; ++f) {
                    fill_face_vertex_buffers(cur_result_.faces[f], W, H);
                    gs_clear(GS_CLEAR_DEPTH, nullptr, 1.0f, 0);
                    gs_effect_set_texture(param_image_, gs_texrender_get_texture(fbo_canon_[f]));
                    gs_load_vertexbuffer(vb_pass_b_);
                    while (gs_effect_loop(effect_, "PassB")) {
                        gs_draw(GS_TRIS, 0, static_cast<uint32_t>(vb_num_verts_));
                    }
                    gs_load_vertexbuffer(nullptr);
                }

                gs_enable_depth_test(false);

                // Cover any extra detected background face with a localized opaque mosaic patch.
                if (action == OutputAction::ProtectedFaces && !cur_result_.regionBoxes.empty()) {
                    vec2 grid{};
                    vec2_set(&grid, kHeadMosaicU, kHeadMosaicV);
                    gs_effect_set_vec2(param_grid_, &grid);
                    for (const auto &b : cur_result_.regionBoxes) {
                        vec4 box{};
                        vec4_set(&box, b.minX, b.minY, b.maxX, b.maxY);
                        gs_effect_set_vec4(param_box_, &box);
                        draw_sprite_tech("RegionMosaic", camera_tex_, W, H);
                    }
                }
                break;
            }
            }

            gs_texrender_end(fbo_out_);
        }

        gs_enable_depth_test(false);
        gs_set_cull_mode(prevCull);
        gs_blend_state_pop();

        // Step 3: Draw center-cropped, scaled opaque output texture onto OBS's scene.
        gs_texture_t *outTex = gs_texrender_get_texture(fbo_out_);
        if (outTex) {
            gs_matrix_push();
            gs_matrix_scale3f(
                static_cast<float>(crop.outW) / static_cast<float>(crop.subW),
                static_cast<float>(crop.outH) / static_cast<float>(crop.subH),
                1.0f);
            gs_effect_t *baseFx = obs_get_base_effect(OBS_EFFECT_DEFAULT);
            gs_effect_set_texture(gs_effect_get_param_by_name(baseFx, "image"), outTex);
            while (gs_effect_loop(baseFx, "Draw")) {
                gs_draw_sprite_subregion(
                    outTex, flipH ? GS_FLIP_U : 0, crop.subX, crop.subY, crop.subW, crop.subH);
            }
            gs_matrix_pop();
        }
    }
};

} // namespace

const char *obs_module_name(void) {
    return "Mosaic Camera";
}

const char *obs_module_description(void) {
    return "Fail-closed native face mosaic webcam input source for OBS Studio.";
}

bool obs_module_load(void) {
    static obs_source_info info{};
    info.id = "mosaic_camera_input";
    info.type = OBS_SOURCE_TYPE_INPUT;
    info.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW;
    info.get_name = [](void *) { return "Mosaic Camera"; };

    info.get_defaults = [](obs_data_t *s) {
        obs_data_set_default_string(s, "device_id", "");
        obs_data_set_default_string(s, "resolution", "640x480");
        obs_data_set_default_string(s, "mode", "show_bg");
        obs_data_set_default_string(s, "framing", "5:4");
        obs_data_set_default_string(s, "output_size", "auto");
        obs_data_set_default_int(s, "zoom_pct", 100);
        obs_data_set_default_bool(s, "head_fallback", true);
        obs_data_set_default_int(s, "tiles_u", 12);
        obs_data_set_default_int(s, "tiles_v", 14);
        obs_data_set_default_bool(s, "flip_h", false);
    };

    info.create = [](obs_data_t *settings, obs_source_t *source) -> void * {
        try {
            auto ctx = std::make_unique<MosaicCameraSource>();
            ctx->update(settings);

            // Expose safe status metadata (never raw pixels or landmarks).
            proc_handler_add(
                obs_source_get_proc_handler(source),
                "void mosaic_camera_state(out string status, out int action, out int faces)",
                [](void *p, calldata_t *out) {
                    auto *self = static_cast<MosaicCameraSource *>(p);
                    std::lock_guard<std::mutex> lock(self->status_mtx_);
                    calldata_set_string(out, "status", self->status_text_.c_str());
                    calldata_set_int(out, "action", self->status_action_);
                    calldata_set_int(out, "faces", self->status_faces_);
                },
                ctx.get());

            return ctx.release();
        } catch (...) {
            return nullptr;
        }
    };

    info.destroy = [](void *p) { delete static_cast<MosaicCameraSource *>(p); };

    info.get_width = [](void *p) { return static_cast<MosaicCameraSource *>(p)->out_w_.load(); };
    info.get_height = [](void *p) { return static_cast<MosaicCameraSource *>(p)->out_h_.load(); };

    info.get_properties = [](void *p) -> obs_properties_t * {
        obs_properties_t *props = obs_properties_create();

        obs_property_t *devList = obs_properties_add_list(
            props, "device_id", "Camera", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
        obs_property_list_add_string(devList, "Auto (first webcam)", "");
        const auto devices = enumerate_cameras();
        std::string currentDev;
        if (p) {
            auto *self = static_cast<MosaicCameraSource *>(p);
            std::lock_guard<std::mutex> lock(self->cfg_mtx_);
            currentDev = self->device_id_;
        }
        bool foundCurrent = currentDev.empty();
        for (const auto &d : devices) {
            obs_property_list_add_string(devList, d.friendlyName.c_str(), d.symbolicLink.c_str());
            if (d.symbolicLink == currentDev) foundCurrent = true;
        }
        if (!foundCurrent) {
            obs_property_list_add_string(devList, "(Saved camera disconnected)", currentDev.c_str());
        }

        obs_property_t *resList = obs_properties_add_list(
            props, "resolution", "Resolution", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
        obs_property_list_add_string(resList, "640x480 (Recommended)", "640x480");
        obs_property_list_add_string(resList, "1280x720 (HD)", "1280x720");

        obs_property_t *modeList = obs_properties_add_list(
            props, "mode", "Mode", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
        obs_property_list_add_string(modeList, "Show Background", "show_bg");
        obs_property_list_add_string(modeList, "Face Only (Chroma Green)", "face_only");

        obs_property_t *framingList = obs_properties_add_list(
            props, "framing", "Framing", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
        obs_property_list_add_string(framingList, "Streamer Corner (5:4) - Recommended", "5:4");
        obs_property_list_add_string(framingList, "Standard (4:3)", "4:3");
        obs_property_list_add_string(framingList, "Square (1:1)", "1:1");
        obs_property_list_add_string(framingList, "Portrait (4:5)", "4:5");
        obs_property_list_add_string(framingList, "Full Camera (Uncropped)", "full");

        obs_property_t *sizeList = obs_properties_add_list(
            props, "output_size", "Output Size", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
        obs_property_list_add_string(sizeList, "Auto Corner (32% canvas height)", "auto");
        obs_property_list_add_string(sizeList, "Compact 360p", "360");
        obs_property_list_add_string(sizeList, "Standard 480p", "480");
        obs_property_list_add_string(sizeList, "HD 720p", "720");
        obs_property_list_add_string(sizeList, "Native Camera Size", "native");

        obs_properties_add_int_slider(props, "zoom_pct", "Zoom (%)", 100, 160, 5);
        obs_properties_add_bool(props, "head_fallback", "Side-turn head-only mosaic (keep room crisp)");
        obs_properties_add_int_slider(props, "tiles_u", "Mosaic Columns", 6, 24, 1);
        obs_properties_add_int_slider(props, "tiles_v", "Mosaic Rows", 6, 28, 1);
        obs_properties_add_bool(props, "flip_h", "Mirror horizontally");

        return props;
    };

    info.update = [](void *p, obs_data_t *s) { static_cast<MosaicCameraSource *>(p)->update(s); };
    info.video_tick = [](void *p, float) { static_cast<MosaicCameraSource *>(p)->video_tick(); };
    info.video_render = [](void *p, gs_effect_t *) { static_cast<MosaicCameraSource *>(p)->video_render(); };

    obs_register_source(&info);
    return true;
}
