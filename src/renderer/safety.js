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
}) {
    if (!Array.isArray(rawLandmarks) || rawLandmarks.length === 0) {
        return { safe: false, reason: 'no_face_landmarks', validFaces: [] };
    }

    const validFaces = [];
    for (const lm of rawLandmarks) {
        const validated = validateLandmarkFace(lm);
        if (!validated) {
            return { safe: false, reason: 'invalid_landmarks', validFaces: [] };
        }
        validFaces.push(validated);
    }

    if (requireDetector) {
        if (!Array.isArray(rawDetections) || rawDetections.length === 0) {
            return { safe: false, reason: 'no_face_detection', validFaces: [] };
        }

        const detBoxes = [];
        for (const det of rawDetections) {
            const box = normalizeDetectionBox(det, frameWidth, frameHeight);
            if (!box) {
                return { safe: false, reason: 'invalid_detection', validFaces: [] };
            }
            detBoxes.push(box);
        }

        if (detBoxes.length > validFaces.length) {
            return { safe: false, reason: 'unmasked_face', validFaces: [] };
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
            return { safe: false, reason: 'unmasked_face', validFaces: [] };
        }
    }

    return {
        safe: true,
        reason: 'ok',
        validFaces: validFaces.map((f) => f.landmarks),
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
            };
        },
    };
}
