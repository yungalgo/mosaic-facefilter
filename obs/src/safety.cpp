// SPDX-License-Identifier: GPL-2.0-or-later
#include "safety.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace mosaic {

namespace {
constexpr float kCenterMarginRatio = 0.15f;
constexpr float kMinIouMatch = 0.2f;
constexpr float kMinCoverageMatch = 0.35f;

inline bool is_finite(float v) {
    return std::isfinite(v);
}

inline std::pair<float, float> face_centroid(const FaceLandmarks &face) {
    float sx = 0.0f;
    float sy = 0.0f;
    for (const auto &p : face) {
        sx += p.x;
        sy += p.y;
    }
    constexpr float inv = 1.0f / static_cast<float>(kRequiredLandmarks);
    return {sx * inv, sy * inv};
}
} // namespace

std::optional<ValidatedFace> validate_landmark_face(const std::vector<Landmark3> &landmarks) {
    if (landmarks.size() < kRequiredLandmarks) {
        return std::nullopt;
    }

    float minX = std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();

    ValidatedFace out{};
    for (size_t i = 0; i < kRequiredLandmarks; ++i) {
        const auto &lm = landmarks[i];
        if (!is_finite(lm.x) || !is_finite(lm.y) || !is_finite(lm.z)) {
            return std::nullopt;
        }
        out.landmarks[i] = lm;
        if (lm.x < minX) minX = lm.x;
        if (lm.x > maxX) maxX = lm.x;
        if (lm.y < minY) minY = lm.y;
        if (lm.y > maxY) maxY = lm.y;
    }

    const float width = maxX - minX;
    const float height = maxY - minY;
    if (width < kMinFaceExtent || height < kMinFaceExtent ||
        width > kMaxFaceExtent || height > kMaxFaceExtent) {
        return std::nullopt;
    }

    // Must intersect the visible [0, 1] x [0, 1] frame.
    if (maxX <= 0.0f || minX >= 1.0f || maxY <= 0.0f || minY >= 1.0f) {
        return std::nullopt;
    }

    out.box = NormBox{
        minX,
        minY,
        maxX,
        maxY,
        width,
        height,
        (minX + maxX) * 0.5f,
        (minY + maxY) * 0.5f,
    };
    return out;
}

std::optional<NormBox> normalize_detection_box(const PixelBox &bb, int frameWidth, int frameHeight) {
    if (frameWidth <= 0 || frameHeight <= 0) {
        return std::nullopt;
    }
    if (!is_finite(bb.originX) || !is_finite(bb.originY) ||
        !is_finite(bb.width) || !is_finite(bb.height) ||
        bb.width <= 0.0f || bb.height <= 0.0f) {
        return std::nullopt;
    }

    const float fw = static_cast<float>(frameWidth);
    const float fh = static_cast<float>(frameHeight);
    const float minX = bb.originX / fw;
    const float minY = bb.originY / fh;
    const float normW = bb.width / fw;
    const float normH = bb.height / fh;
    const float maxX = minX + normW;
    const float maxY = minY + normH;

    return NormBox{
        minX,
        minY,
        maxX,
        maxY,
        normW,
        normH,
        minX + normW * 0.5f,
        minY + normH * 0.5f,
    };
}

OverlapMetrics box_overlap_metrics(const NormBox &detBox, const NormBox &lmBox) {
    const float interW = std::max(0.0f, std::min(detBox.maxX, lmBox.maxX) - std::max(detBox.minX, lmBox.minX));
    const float interH = std::max(0.0f, std::min(detBox.maxY, lmBox.maxY) - std::max(detBox.minY, lmBox.minY));
    const float interArea = interW * interH;
    const float detArea = detBox.width * detBox.height;
    const float lmArea = lmBox.width * lmBox.height;
    const float unionArea = detArea + lmArea - interArea;

    const float iou = unionArea > 0.0f ? interArea / unionArea : 0.0f;
    const float detCoverage = detArea > 0.0f ? interArea / detArea : 0.0f;
    const float lmCoverage = lmArea > 0.0f ? interArea / lmArea : 0.0f;

    const float marginX = lmBox.width * kCenterMarginRatio;
    const float marginY = lmBox.height * kCenterMarginRatio;
    const bool centerInside =
        detBox.cx >= lmBox.minX - marginX &&
        detBox.cx <= lmBox.maxX + marginX &&
        detBox.cy >= lmBox.minY - marginY &&
        detBox.cy <= lmBox.maxY + marginY;

    const bool covered =
        centerInside &&
        (iou >= kMinIouMatch || detCoverage >= kMinCoverageMatch || lmCoverage >= kMinCoverageMatch);

    return OverlapMetrics{iou, detCoverage, lmCoverage, centerInside, covered};
}

FrameCheck evaluate_background_frame(
    const std::vector<std::vector<Landmark3>> &rawLandmarks,
    const std::vector<PixelBox> &rawDetections,
    int frameWidth,
    int frameHeight,
    bool requireDetector,
    bool allowProfileLandmarks) {

    FrameCheck res{};
    if (rawLandmarks.empty()) {
        res.safe = false;
        res.reason = "no_face_landmarks";
        return res;
    }

    std::vector<ValidatedFace> validFaces;
    validFaces.reserve(rawLandmarks.size());
    for (const auto &lm : rawLandmarks) {
        auto validated = validate_landmark_face(lm);
        if (!validated) {
            res.safe = false;
            res.reason = "invalid_landmarks";
            return res;
        }
        validFaces.push_back(*validated);
    }

    if (requireDetector) {
        if (rawDetections.empty()) {
            if (!allowProfileLandmarks) {
                res.safe = false;
                res.reason = "no_face_detection";
                return res;
            }
            res.safe = true;
            res.reason = "ok_profile";
            for (const auto &vf : validFaces) {
                res.validFaces.push_back(vf.landmarks);
                res.validBoxes.push_back(vf.box);
            }
            return res;
        }

        std::vector<NormBox> detBoxes;
        detBoxes.reserve(rawDetections.size());
        for (const auto &det : rawDetections) {
            auto box = normalize_detection_box(det, frameWidth, frameHeight);
            if (!box) {
                res.safe = false;
                res.reason = "invalid_detection";
                return res;
            }
            detBoxes.push_back(*box);
        }

        struct Candidate {
            size_t d;
            size_t l;
            float score;
        };
        std::vector<Candidate> candidates;
        for (size_t d = 0; d < detBoxes.size(); ++d) {
            for (size_t l = 0; l < validFaces.size(); ++l) {
                const auto metrics = box_overlap_metrics(detBoxes[d], validFaces[l].box);
                if (metrics.covered) {
                    candidates.push_back({d, l, metrics.iou + metrics.detCoverage});
                }
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
            return a.score > b.score;
        });

        std::vector<bool> matchedDet(detBoxes.size(), false);
        std::vector<bool> matchedLm(validFaces.size(), false);
        size_t matchedCount = 0;
        for (const auto &c : candidates) {
            if (matchedDet[c.d] || matchedLm[c.l]) continue;
            matchedDet[c.d] = true;
            matchedLm[c.l] = true;
            ++matchedCount;
        }

        if (matchedCount != detBoxes.size()) {
            for (size_t d = 0; d < detBoxes.size(); ++d) {
                if (!matchedDet[d]) {
                    res.extraDetBoxes.push_back(detBoxes[d]);
                }
            }
            if (!allowProfileLandmarks) {
                res.safe = false;
                res.reason = "unmasked_face";
                return res;
            }
            res.safe = true;
            res.reason = "ok_with_extra_mosaic";
            for (const auto &vf : validFaces) {
                res.validFaces.push_back(vf.landmarks);
                res.validBoxes.push_back(vf.box);
            }
            return res;
        }
    }

    res.safe = true;
    res.reason = "ok";
    for (const auto &vf : validFaces) {
        res.validFaces.push_back(vf.landmarks);
        res.validBoxes.push_back(vf.box);
    }
    return res;
}

HeadFallbackResult compute_head_fallback_box(
    const float *maskData,
    int maskWidth,
    int maskHeight,
    const std::optional<NormBox> &lastFaceBox,
    const std::vector<NormBox> &detBoxes,
    float threshold) {

    if (!maskData || maskWidth < 8 || maskHeight < 8) {
        return {false, "invalid_mask", {}};
    }

    int topRow = -1;
    for (int y = 0; y < maskHeight; ++y) {
        int count = 0;
        const float *row = maskData + static_cast<size_t>(y) * static_cast<size_t>(maskWidth);
        for (int x = 0; x < maskWidth; ++x) {
            if (row[x] >= threshold) ++count;
        }
        if (count >= 2) {
            topRow = y;
            break;
        }
    }
    if (topRow == -1) {
        return {false, "no_person", {}};
    }

    const float mw = static_cast<float>(maskWidth);
    const float mh = static_cast<float>(maskHeight);
    const float segTopY = static_cast<float>(topRow) / mh;
    const float baseHeadH = lastFaceBox ? std::max(lastFaceBox->height * 1.45f, 0.28f) : 0.36f;
    const float headH = std::min(baseHeadH, 0.62f);
    const float bandBottomY = std::min(1.0f, segTopY + headH);
    const int bottomRow = std::min(maskHeight - 1, static_cast<int>(std::floor(bandBottomY * mh)));
    const int pureHeadEndRow = std::min(
        bottomRow,
        topRow + std::max(2, static_cast<int>(std::floor(static_cast<float>(bottomRow - topRow) * 0.65f))));

    const int minGapPx = std::max(3, static_cast<int>(std::floor(mw * 0.12f)));
    const int minBlobPx = std::max(2, static_cast<int>(std::floor(mw * 0.04f)));
    int multiBlobRows = 0;

    int minCol = maskWidth;
    int maxCol = -1;
    std::vector<std::pair<int, int>> runs;
    std::vector<std::pair<int, int>> merged;
    std::vector<std::pair<int, int>> sigBlobs;

    for (int y = topRow; y <= bottomRow; ++y) {
        const float *row = maskData + static_cast<size_t>(y) * static_cast<size_t>(maskWidth);
        runs.clear();
        int runStart = -1;
        for (int x = 0; x < maskWidth; ++x) {
            const bool on = row[x] >= threshold;
            if (on && runStart == -1) {
                runStart = x;
            } else if (!on && runStart != -1) {
                runs.emplace_back(runStart, x - 1);
                runStart = -1;
            }
        }
        if (runStart != -1) {
            runs.emplace_back(runStart, maskWidth - 1);
        }

        merged.clear();
        for (const auto &r : runs) {
            if (!merged.empty() && r.first - merged.back().second < minGapPx) {
                merged.back().second = r.second;
            } else {
                merged.push_back(r);
            }
        }

        sigBlobs.clear();
        for (const auto &b : merged) {
            if (b.second - b.first + 1 >= minBlobPx) {
                sigBlobs.push_back(b);
            }
        }
        if (sigBlobs.size() >= 2) {
            ++multiBlobRows;
        }
        if (y <= pureHeadEndRow && sigBlobs.size() == 1) {
            minCol = std::min(minCol, sigBlobs[0].first);
            maxCol = std::max(maxCol, sigBlobs[0].second);
        }
    }

    if (multiBlobRows >= 3) {
        return {false, "multiple_heads", {}};
    }
    if (maxCol < minCol) {
        return {false, "head_box_invalid", {}};
    }

    float minX = static_cast<float>(minCol) / mw;
    float maxX = static_cast<float>(maxCol + 1) / mw;
    float minY = segTopY;
    float maxY = bandBottomY;

    const float rawW = maxX - minX;
    if (lastFaceBox && rawW < lastFaceBox->width * 0.85f) {
        const float cx = (minX + maxX) * 0.5f;
        const float half = lastFaceBox->width * 0.5f;
        minX = cx - half;
        maxX = cx + half;
    }

    const float w = maxX - minX;
    const float h = maxY - minY;
    const float padX = std::max(w * 0.18f, 0.035f);
    const float padTop = std::max(h * 0.06f, 0.015f);
    const float padBot = std::max(h * 0.08f, 0.02f);

    minX = std::max(0.0f, minX - padX);
    maxX = std::min(1.0f, maxX + padX);
    minY = std::max(0.0f, minY - padTop);
    maxY = std::min(1.0f, maxY + padBot);

    if (!detBoxes.empty()) {
        if (detBoxes.size() > 1) {
            return {false, "multiple_heads", {}};
        }
        const auto &d = detBoxes[0];
        const float dpx = d.width * 0.2f;
        const float dpy = d.height * 0.2f;
        minX = std::max(0.0f, std::min(minX, d.minX - dpx));
        maxX = std::min(1.0f, std::max(maxX, d.maxX + dpx));
        minY = std::max(0.0f, std::min(minY, d.minY - dpy));
        maxY = std::min(1.0f, std::max(maxY, d.maxY + dpy));
    }

    const float finalW = maxX - minX;
    const float finalH = maxY - minY;
    if (finalW < 0.08f || finalW > 0.78f || finalH < 0.12f || finalH > 0.78f) {
        return {false, "head_box_invalid", {}};
    }

    return {
        true,
        "head_mosaic",
        NormBox{minX, minY, maxX, maxY, finalW, finalH, (minX + maxX) * 0.5f, (minY + maxY) * 0.5f},
    };
}

SafetyGate::SafetyGate(int lockFrames)
    : required_(std::max(1, lockFrames)) {}

void SafetyGate::reset(const std::string &reason) {
    streak_ = 0;
    last_reason_ = reason;
}

GateVerdict SafetyGate::update(const FrameCheck &frameCheck) {
    GateVerdict v{};
    v.required = required_;
    if (!frameCheck.safe) {
        streak_ = 0;
        last_reason_ = frameCheck.reason.empty() ? "unsafe" : frameCheck.reason;
        v.allowVideo = false;
        v.reason = last_reason_;
        v.streak = 0;
        return v;
    }

    ++streak_;
    if (streak_ < required_) {
        last_reason_ = "locking";
        v.allowVideo = false;
        v.reason = "locking";
        v.streak = streak_;
        return v;
    }

    last_reason_ = "locked";
    v.allowVideo = true;
    v.reason = "locked";
    v.streak = streak_;
    v.faces = frameCheck.validFaces;
    v.boxes = frameCheck.validBoxes;
    v.extraDetBoxes = frameCheck.extraDetBoxes;
    return v;
}

const std::vector<FaceLandmarks> &LandmarkSmoother::update(const std::vector<FaceLandmarks> &rawFaces) {
    if (rawFaces.empty()) {
        smoothed_.clear();
        return smoothed_;
    }
    if (smoothed_.size() != rawFaces.size()) {
        smoothed_ = rawFaces;
        return smoothed_;
    }

    // Reorder rawFaces to match previous smoothed centroids so multi-face swaps never blend.
    std::vector<size_t> order(rawFaces.size());
    std::vector<bool> used(rawFaces.size(), false);
    for (size_t i = 0; i < smoothed_.size(); ++i) {
        const auto [px, py] = face_centroid(smoothed_[i]);
        size_t bestIdx = 0;
        float bestDist = std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < rawFaces.size(); ++j) {
            if (used[j]) continue;
            const auto [cx, cy] = face_centroid(rawFaces[j]);
            const float d2 = (cx - px) * (cx - px) + (cy - py) * (cy - py);
            if (d2 < bestDist) {
                bestDist = d2;
                bestIdx = j;
            }
        }
        used[bestIdx] = true;
        order[i] = bestIdx;
    }

    for (size_t f = 0; f < smoothed_.size(); ++f) {
        const auto &curr = rawFaces[order[f]];
        auto &prev = smoothed_[f];
        float sumDisp = 0.0f;
        for (size_t i = 0; i < kRequiredLandmarks; ++i) {
            const float dx = curr[i].x - prev[i].x;
            const float dy = curr[i].y - prev[i].y;
            sumDisp += std::hypot(dx, dy);
        }
        const float avgDisp = sumDisp / static_cast<float>(kRequiredLandmarks);
        float alpha = 0.06f;
        if (avgDisp < 0.0014f) {
            alpha = 0.06f;
        } else if (avgDisp < 0.0028f) {
            alpha = 0.16f;
        } else if (avgDisp >= 0.014f) {
            alpha = 0.96f;
        } else {
            const float t = (avgDisp - 0.0028f) / (0.014f - 0.0028f);
            alpha = 0.16f + t * (0.96f - 0.16f);
        }
        const float inv = 1.0f - alpha;
        for (size_t i = 0; i < kRequiredLandmarks; ++i) {
            prev[i].x = prev[i].x * inv + curr[i].x * alpha;
            prev[i].y = prev[i].y * inv + curr[i].y * alpha;
            prev[i].z = prev[i].z * inv + curr[i].z * alpha;
        }
    }

    return smoothed_;
}

NormBox FallbackBoxSmoother::update(const NormBox &box) {
    if (!smoothed_) {
        smoothed_ = box;
        return *smoothed_;
    }

    const auto &prev = *smoothed_;
    const float disp = std::max({
        std::abs(box.minX - prev.minX),
        std::abs(box.maxX - prev.maxX),
        std::abs(box.minY - prev.minY),
        std::abs(box.maxY - prev.maxY),
    });

    constexpr float alphaGrow = 0.92f;
    const float alphaShrink = disp < 0.01f ? 0.14f : 0.45f;
    auto lerpSide = [&](float p, float c, bool isGrow) {
        return p + (c - p) * (isGrow ? alphaGrow : alphaShrink);
    };

    NormBox next{};
    next.minX = lerpSide(prev.minX, box.minX, box.minX < prev.minX);
    next.minY = lerpSide(prev.minY, box.minY, box.minY < prev.minY);
    next.maxX = lerpSide(prev.maxX, box.maxX, box.maxX > prev.maxX);
    next.maxY = lerpSide(prev.maxY, box.maxY, box.maxY > prev.maxY);
    next.width = next.maxX - next.minX;
    next.height = next.maxY - next.minY;
    next.cx = (next.minX + next.maxX) * 0.5f;
    next.cy = (next.minY + next.maxY) * 0.5f;
    smoothed_ = next;
    return next;
}

} // namespace mosaic
