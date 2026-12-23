// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mosaic {

inline constexpr size_t kRequiredLandmarks = 468;
inline constexpr float kMinFaceExtent = 0.03f;
inline constexpr float kMaxFaceExtent = 1.6f;
inline constexpr int kDefaultLockFrames = 3;
inline constexpr uint64_t kHeadFallbackMaxAgeMs = 20000;

struct Landmark3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

using FaceLandmarks = std::array<Landmark3, kRequiredLandmarks>;

struct NormBox {
    float minX = 0.0f;
    float minY = 0.0f;
    float maxX = 0.0f;
    float maxY = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
};

struct PixelBox {
    float originX = 0.0f;
    float originY = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
};

struct ValidatedFace {
    FaceLandmarks landmarks{};
    NormBox box{};
};

struct OverlapMetrics {
    float iou = 0.0f;
    float detCoverage = 0.0f;
    float lmCoverage = 0.0f;
    bool centerInside = false;
    bool covered = false;
};

struct FrameCheck {
    bool safe = false;
    std::string reason;
    std::vector<FaceLandmarks> validFaces;
    std::vector<NormBox> validBoxes;
    std::vector<NormBox> extraDetBoxes;
};

struct GateVerdict {
    bool allowVideo = false;
    std::string reason;
    int streak = 0;
    int required = kDefaultLockFrames;
    std::vector<FaceLandmarks> faces;
    std::vector<NormBox> boxes;
    std::vector<NormBox> extraDetBoxes;
};

struct HeadFallbackResult {
    bool ok = false;
    std::string reason;
    NormBox box{};
};

std::optional<ValidatedFace> validate_landmark_face(const std::vector<Landmark3> &landmarks);
std::optional<NormBox> normalize_detection_box(const PixelBox &bb, int frameWidth, int frameHeight);
OverlapMetrics box_overlap_metrics(const NormBox &detBox, const NormBox &lmBox);

FrameCheck evaluate_background_frame(
    const std::vector<std::vector<Landmark3>> &rawLandmarks,
    const std::vector<PixelBox> &rawDetections,
    int frameWidth,
    int frameHeight,
    bool requireDetector = true,
    bool allowProfileLandmarks = false);

HeadFallbackResult compute_head_fallback_box(
    const float *maskData,
    int maskWidth,
    int maskHeight,
    const std::optional<NormBox> &lastFaceBox = std::nullopt,
    const std::vector<NormBox> &detBoxes = {},
    float threshold = 0.45f);

class SafetyGate {
public:
    explicit SafetyGate(int lockFrames = kDefaultLockFrames);

    void reset(const std::string &reason = "reset");
    GateVerdict update(const FrameCheck &frameCheck);

    int streak() const { return streak_; }
    int required() const { return required_; }
    bool locked() const { return streak_ >= required_; }
    const std::string &last_reason() const { return last_reason_; }

private:
    int required_ = kDefaultLockFrames;
    int streak_ = 0;
    std::string last_reason_ = "initializing";
};

// Velocity-adaptive landmark smoother: freezes micro-jitter when sitting still so mosaic
// panels never shimmer or crawl, while tracking fast head turns with near-zero lag.
class LandmarkSmoother {
public:
    void reset() { smoothed_.clear(); }
    const std::vector<FaceLandmarks> &update(const std::vector<FaceLandmarks> &rawFaces);

private:
    std::vector<FaceLandmarks> smoothed_;
};

// Asymmetric head-box smoother: expands immediately when head turns outward,
// smoothly damps minor inward jitter.
class FallbackBoxSmoother {
public:
    void reset() { smoothed_.reset(); }
    NormBox update(const NormBox &box);

private:
    std::optional<NormBox> smoothed_;
};

} // namespace mosaic
