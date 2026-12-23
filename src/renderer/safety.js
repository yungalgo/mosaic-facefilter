// Pure fail-closed safety logic for live camera background modes.
// Kept dependency-free so it runs directly in Electron's renderer ES modules
// and can be unit-tested cleanly under Bun/Node.

export const REQUIRED_LANDMARKS = 468;
export const MIN_FACE_EXTENT = 0.03;
export const MAX_FACE_EXTENT = 1.6;
export const DEFAULT_LOCK_FRAMES = 3;

const CENTER_MARGIN_RATIO = 0.15;
const MIN_IOU_MATCH = 0.2;
const MIN_COVERAGE_MATCH = 0.35;

/**
 * Validate a single 468-point MediaPipe FaceLandmarker result and compute its
 * normalized bounding box. Returns null if the landmark array is malformed,
 * degenerate, or entirely outside the frame.
 */
export function validateLandmarkFace(landmarks) {
    if (!landmarks || landmarks.length < REQUIRED_LANDMARKS) {
        return null;
    }

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (let i = 0; i < REQUIRED_LANDMARKS; i++) {
        const lm = landmarks[i];
        if (
            !lm ||
            !Number.isFinite(lm.x) ||
            !Number.isFinite(lm.y) ||
            !Number.isFinite(lm.z)
        ) {
            return null;
        }
        if (lm.x < minX) minX = lm.x;
        if (lm.x > maxX) maxX = lm.x;
        if (lm.y < minY) minY = lm.y;
        if (lm.y > maxY) maxY = lm.y;
    }

    const width = maxX - minX;
    const height = maxY - minY;
    if (
        width < MIN_FACE_EXTENT ||
        height < MIN_FACE_EXTENT ||
        width > MAX_FACE_EXTENT ||
        height > MAX_FACE_EXTENT
    ) {
        return null;
    }

    // Must actually intersect the visible [0, 1] x [0, 1] frame.
    if (maxX <= 0 || minX >= 1 || maxY <= 0 || minY >= 1) {
        return null;
    }

    return {
        landmarks,
        box: {
            minX,
            minY,
            maxX,
            maxY,
            width,
            height,
            cx: (minX + maxX) * 0.5,
            cy: (minY + maxY) * 0.5,
        },
    };
}

/**
 * Convert a MediaPipe FaceDetector detection's pixel bounding box into
 * normalized [0..1] coordinates. Returns null if malformed.
 */
export function normalizeDetectionBox(detection, frameWidth, frameHeight) {
    if (
        !Number.isFinite(frameWidth) ||
        !Number.isFinite(frameHeight) ||
        frameWidth <= 0 ||
        frameHeight <= 0
    ) {
        return null;
    }
    const bb = detection && detection.boundingBox;
    if (!bb) return null;

    const { originX, originY, width, height } = bb;
    if (
        !Number.isFinite(originX) ||
        !Number.isFinite(originY) ||
        !Number.isFinite(width) ||
        !Number.isFinite(height) ||
        width <= 0 ||
        height <= 0
    ) {
        return null;
    }

    const minX = originX / frameWidth;
    const minY = originY / frameHeight;
    const normW = width / frameWidth;
    const normH = height / frameHeight;
    const maxX = minX + normW;
    const maxY = minY + normH;

    return {
        minX,
        minY,
        maxX,
        maxY,
        width: normW,
        height: normH,
        cx: minX + normW * 0.5,
        cy: minY + normH * 0.5,
    };
}

/**
 * Compute overlap metrics between a FaceDetector box and a validated
 * FaceLandmarker bounding box.
 */
export function boxOverlapMetrics(detBox, lmBox) {
    const interW = Math.max(
        0,
        Math.min(detBox.maxX, lmBox.maxX) - Math.max(detBox.minX, lmBox.minX)
    );
    const interH = Math.max(
        0,
        Math.min(detBox.maxY, lmBox.maxY) - Math.max(detBox.minY, lmBox.minY)
    );
    const interArea = interW * interH;
    const detArea = detBox.width * detBox.height;
    const lmArea = lmBox.width * lmBox.height;
    const unionArea = detArea + lmArea - interArea;

    const iou = unionArea > 0 ? interArea / unionArea : 0;
    const detCoverage = detArea > 0 ? interArea / detArea : 0;
    const lmCoverage = lmArea > 0 ? interArea / lmArea : 0;

    const marginX = lmBox.width * CENTER_MARGIN_RATIO;
    const marginY = lmBox.height * CENTER_MARGIN_RATIO;
    const centerInside =
        detBox.cx >= lmBox.minX - marginX &&
        detBox.cx <= lmBox.maxX + marginX &&
        detBox.cy >= lmBox.minY - marginY &&
        detBox.cy <= lmBox.maxY + marginY;

    const covered =
        centerInside &&
        (iou >= MIN_IOU_MATCH ||
            detCoverage >= MIN_COVERAGE_MATCH ||
            lmCoverage >= MIN_COVERAGE_MATCH);

    return { iou, detCoverage, lmCoverage, centerInside, covered };
}

/**
 * Evaluate whether a single video frame is safe to render with visible camera
 * background. Fails closed unless:
 *  1. FaceLandmarker returns >= 1 valid 468-point face mesh (and zero malformed ones).
 *  2. Stateless FaceDetector confirms >= 1 face (prevents tracker drift on
 *     turning away / occlusion).
 *  3. Every FaceDetector face is matched 1-to-1 with a covering validated
 *     FaceLandmarker mesh (prevents an unmasked second person or a drifted mesh).
 */
export function evaluateBackgroundFrame({
    rawLandmarks,
    rawDetections,
    frameWidth,
    frameHeight,
    requireDetector = true,
    allowProfileLandmarks = false,
}) {
    if (!Array.isArray(rawLandmarks) || rawLandmarks.length === 0) {
        return { safe: false, reason: 'no_face_landmarks', validFaces: [], validBoxes: [], extraDetBoxes: [] };
    }

    const validFaces = [];
    for (const lm of rawLandmarks) {
        const validated = validateLandmarkFace(lm);
        if (!validated) {
            return { safe: false, reason: 'invalid_landmarks', validFaces: [], validBoxes: [], extraDetBoxes: [] };
        }
        validFaces.push(validated);
    }

    let extraDetBoxes = [];

    if (requireDetector) {
        const hasDetections = Array.isArray(rawDetections) && rawDetections.length > 0;
        if (!hasDetections) {
            if (!allowProfileLandmarks) {
                return { safe: false, reason: 'no_face_detection', validFaces: [], validBoxes: [], extraDetBoxes: [] };
            }
            return {
                safe: true,
                reason: 'ok_profile',
                validFaces: validFaces.map((f) => f.landmarks),
                validBoxes: validFaces.map((f) => f.box),
                extraDetBoxes: [],
            };
        }

        const detBoxes = [];
        for (const det of rawDetections) {
            const box = normalizeDetectionBox(det, frameWidth, frameHeight);
            if (!box) {
                return { safe: false, reason: 'invalid_detection', validFaces: [], validBoxes: [], extraDetBoxes: [] };
            }
            detBoxes.push(box);
        }

        // Greedy 1-to-1 matching sorted by highest overlap so a single mesh
        // cannot satisfy two separate people.
        const candidates = [];
        for (let d = 0; d < detBoxes.length; d++) {
            for (let l = 0; l < validFaces.length; l++) {
                const metrics = boxOverlapMetrics(detBoxes[d], validFaces[l].box);
                if (metrics.covered) {
                    candidates.push({ d, l, score: metrics.iou + metrics.detCoverage });
                }
            }
        }
        candidates.sort((a, b) => b.score - a.score);

        const matchedDet = new Set();
        const matchedLm = new Set();
        for (const c of candidates) {
            if (matchedDet.has(c.d) || matchedLm.has(c.l)) continue;
            matchedDet.add(c.d);
            matchedLm.add(c.l);
        }

        if (matchedDet.size !== detBoxes.length) {
            extraDetBoxes = detBoxes.filter((_, idx) => !matchedDet.has(idx));
            if (!allowProfileLandmarks) {
                return { safe: false, reason: 'unmasked_face', validFaces: [], validBoxes: [], extraDetBoxes };
            }
            // In graceful live mode: return the uncovered detection boxes so the renderer
            // masks each extra detected face/poster directly with an opaque mosaic patch
            // instead of wiping the whole camera frame.
            return {
                safe: true,
                reason: 'ok_with_extra_mosaic',
                validFaces: validFaces.map((f) => f.landmarks),
                validBoxes: validFaces.map((f) => f.box),
                extraDetBoxes,
            };
        }
    }

    return {
        safe: true,
        reason: 'ok',
        validFaces: validFaces.map((f) => f.landmarks),
        validBoxes: validFaces.map((f) => f.box),
        extraDetBoxes,
    };
}

/**
 * Locate the seated user's head region from the live person segmentation mask when
 * FaceLandmarker drops on a deep side turn (70-90 deg profile) or hand occlusion.
 * Returns a generously padded normalized [0..1] box covering hairline through chin/profile
 * so the background can stay crisp instead of triggering a full-screen drop.
 * Fails closed (`ok: false`) if the room is empty, a second head blob is detected, or the
 * mask is degenerate.
 */
export function computeHeadFallbackBox({
    maskData,
    maskWidth,
    maskHeight,
    lastFaceBox = null,
    detBoxes = [],
    threshold = 0.45,
}) {
    if (
        !maskData ||
        !Number.isFinite(maskWidth) ||
        !Number.isFinite(maskHeight) ||
        maskWidth < 8 ||
        maskHeight < 8 ||
        maskData.length < maskWidth * maskHeight
    ) {
        return { ok: false, reason: 'invalid_mask', box: null };
    }

    // 1. Find top of person silhouette (require >= 2 pixels in row to ignore 1px speckle).
    let topRow = -1;
    for (let y = 0; y < maskHeight; y++) {
        let count = 0;
        const rowOff = y * maskWidth;
        for (let x = 0; x < maskWidth; x++) {
            if (maskData[rowOff + x] >= threshold) count++;
        }
        if (count >= 2) {
            topRow = y;
            break;
        }
    }
    if (topRow === -1) {
        return { ok: false, reason: 'no_person', box: null };
    }

    const segTopY = topRow / maskHeight;
    const baseHeadH = lastFaceBox
        ? Math.max(lastFaceBox.height * 1.45, 0.28)
        : 0.36;
    const headH = Math.min(baseHeadH, 0.62);
    const bandBottomY = Math.min(1.0, segTopY + headH);
    const bottomRow = Math.min(maskHeight - 1, Math.floor(bandBottomY * maskHeight));
    // Measure pure head width in the upper 65% of the head band (strictly above shoulders).
    const pureHeadEndRow = Math.min(
        bottomRow,
        topRow + Math.max(2, Math.floor((bottomRow - topRow) * 0.65))
    );

    const minGapPx = Math.max(3, Math.floor(maskWidth * 0.12));
    const minBlobPx = Math.max(2, Math.floor(maskWidth * 0.04));
    let multiBlobRows = 0;

    let minCol = maskWidth;
    let maxCol = -1;
    for (let y = topRow; y <= bottomRow; y++) {
        const rowOff = y * maskWidth;
        // Detect separated horizontal blobs in the head band (second person entering).
        const runs = [];
        let runStart = -1;
        for (let x = 0; x < maskWidth; x++) {
            const on = maskData[rowOff + x] >= threshold;
            if (on && runStart === -1) {
                runStart = x;
            } else if (!on && runStart !== -1) {
                runs.push([runStart, x - 1]);
                runStart = -1;
            }
        }
        if (runStart !== -1) runs.push([runStart, maskWidth - 1]);

        // Merge tiny holes (< minGapPx) and count distinct head-sized blobs.
        const merged = [];
        for (const r of runs) {
            if (merged.length > 0 && r[0] - merged[merged.length - 1][1] < minGapPx) {
                merged[merged.length - 1][1] = r[1];
            } else {
                merged.push([r[0], r[1]]);
            }
        }
        const sigBlobs = merged.filter(([a, b]) => b - a + 1 >= minBlobPx);
        if (sigBlobs.length >= 2) {
            multiBlobRows++;
        }

        if (y <= pureHeadEndRow && sigBlobs.length === 1) {
            minCol = Math.min(minCol, sigBlobs[0][0]);
            maxCol = Math.max(maxCol, sigBlobs[0][1]);
        }
    }

    // If multiple distinct head-sized blobs appear across >= 3 rows, fail safe to full mosaic.
    if (multiBlobRows >= 3) {
        return { ok: false, reason: 'multiple_heads', box: null };
    }
    if (maxCol < minCol) {
        return { ok: false, reason: 'head_box_invalid', box: null };
    }

    let minX = minCol / maskWidth;
    let maxX = (maxCol + 1) / maskWidth;
    let minY = segTopY;
    let maxY = bandBottomY;

    // Ensure at least lastFaceBox's width (for profile nose/chin safety).
    const rawW = maxX - minX;
    if (lastFaceBox && rawW < lastFaceBox.width * 0.85) {
        const cx = (minX + maxX) * 0.5;
        const half = lastFaceBox.width * 0.5;
        minX = cx - half;
        maxX = cx + half;
    }

    // Generous padding around hairline, nose profile, ears, and jaw.
    const w = maxX - minX;
    const h = maxY - minY;
    const padX = Math.max(w * 0.18, 0.035);
    const padTop = Math.max(h * 0.06, 0.015);
    const padBot = Math.max(h * 0.08, 0.02);

    minX = Math.max(0, minX - padX);
    maxX = Math.min(1, maxX + padX);
    minY = Math.max(0, minY - padTop);
    maxY = Math.min(1, maxY + padBot);

    // Union with any valid FaceDetector box if present (e.g. partial profile detection).
    if (Array.isArray(detBoxes) && detBoxes.length > 0) {
        if (detBoxes.length > 1) {
            return { ok: false, reason: 'multiple_heads', box: null };
        }
        const d = detBoxes[0];
        if (d) {
            const dpx = d.width * 0.2;
            const dpy = d.height * 0.2;
            minX = Math.max(0, Math.min(minX, d.minX - dpx));
            maxX = Math.min(1, Math.max(maxX, d.maxX + dpx));
            minY = Math.max(0, Math.min(minY, d.minY - dpy));
            maxY = Math.min(1, Math.max(maxY, d.maxY + dpy));
        }
    }

    const finalW = maxX - minX;
    const finalH = maxY - minY;
    if (finalW < 0.08 || finalW > 0.78 || finalH < 0.12 || finalH > 0.78) {
        return { ok: false, reason: 'head_box_invalid', box: null };
    }

    return {
        ok: true,
        reason: 'head_mosaic',
        box: { minX, minY, maxX, maxY, width: finalW, height: finalH },
    };
}

/**
 * Temporal fail-closed gate:
 * - Instant 0-frame blackout on any uncertain/unsafe frame or lifecycle reset.
 * - Requires `lockFrames` consecutive safe frames before re-revealing video
 *   on startup, re-entry, mode change, or camera reconnect.
 */
export function createSafetyGate({ lockFrames = DEFAULT_LOCK_FRAMES } = {}) {
    const required = Math.max(1, Math.floor(lockFrames));
    let streak = 0;
    let lastReason = 'initializing';

    return {
        reset(reason = 'reset') {
            streak = 0;
            lastReason = reason;
        },

        get state() {
            return { streak, required, lastReason, locked: streak >= required };
        },

        update(frameCheck) {
            if (!frameCheck || !frameCheck.safe) {
                streak = 0;
                lastReason = (frameCheck && frameCheck.reason) || 'unsafe';
                return {
                    allowVideo: false,
                    reason: lastReason,
                    streak: 0,
                    required,
                    faces: [],
                };
            }

            streak += 1;
            if (streak < required) {
                lastReason = 'locking';
                return {
                    allowVideo: false,
                    reason: 'locking',
                    streak,
                    required,
                    faces: [],
                };
            }

            lastReason = 'locked';
            return {
                allowVideo: true,
                reason: 'locked',
                streak,
                required,
                faces: frameCheck.validFaces,
                boxes: frameCheck.validBoxes || [],
                extraDetBoxes: frameCheck.extraDetBoxes || [],
            };
        },
    };
}
