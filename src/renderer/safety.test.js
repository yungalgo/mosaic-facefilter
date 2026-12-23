import { describe, expect, test } from "bun:test";
import {
    DEFAULT_LOCK_FRAMES,
    REQUIRED_LANDMARKS,
    computeHeadFallbackBox,
    createSafetyGate,
    evaluateBackgroundFrame,
    normalizeDetectionBox,
    validateLandmarkFace,
} from "./safety.js";

function makeFaceLandmarks({ minX = 0.35, minY = 0.25, maxX = 0.55, maxY = 0.55, count = REQUIRED_LANDMARKS } = {}) {
    const pts = [];
    for (let i = 0; i < count; i++) {
        const t = count > 1 ? i / (count - 1) : 0;
        const x = minX + (maxX - minX) * t;
        const y = minY + (maxY - minY) * t;
        pts.push({ x, y, z: -0.05 + 0.1 * t });
    }
    return pts;
}

function makeDetection({ minX = 0.35, minY = 0.25, maxX = 0.55, maxY = 0.55, frameWidth = 640, frameHeight = 480 } = {}) {
    return {
        boundingBox: {
            originX: minX * frameWidth,
            originY: minY * frameHeight,
            width: (maxX - minX) * frameWidth,
            height: (maxY - minY) * frameHeight,
            angle: 0,
        },
        categories: [{ score: 0.9 }],
        keypoints: [],
    };
}

describe("validateLandmarkFace", () => {
    test("accepts a valid 468-point face inside the frame", () => {
        const res = validateLandmarkFace(makeFaceLandmarks());
        expect(res).not.toBeNull();
        expect(res.box.width).toBeCloseTo(0.2, 5);
        expect(res.box.height).toBeCloseTo(0.3, 5);
    });

    test("rejects incomplete, NaN, collapsed, or offscreen landmarks", () => {
        expect(validateLandmarkFace(makeFaceLandmarks({ count: 100 }))).toBeNull();

        const withNaN = makeFaceLandmarks();
        withNaN[123].x = Number.NaN;
        expect(validateLandmarkFace(withNaN)).toBeNull();

        expect(validateLandmarkFace(makeFaceLandmarks({ minX: 0.5, maxX: 0.505, minY: 0.5, maxY: 0.505 }))).toBeNull();
        expect(validateLandmarkFace(makeFaceLandmarks({ minX: 1.2, maxX: 1.4, minY: 0.2, maxY: 0.4 }))).toBeNull();
    });
});

describe("normalizeDetectionBox", () => {
    test("normalizes valid pixel boxes and rejects malformed ones", () => {
        const box = normalizeDetectionBox(makeDetection(), 640, 480);
        expect(box).not.toBeNull();
        expect(box.minX).toBeCloseTo(0.35, 5);
        expect(box.maxY).toBeCloseTo(0.55, 5);

        expect(normalizeDetectionBox({}, 640, 480)).toBeNull();
        expect(normalizeDetectionBox({ boundingBox: { originX: 0, originY: 0, width: 0, height: 100 } }, 640, 480)).toBeNull();
        expect(normalizeDetectionBox(makeDetection(), 0, 480)).toBeNull();
    });
});

describe("evaluateBackgroundFrame", () => {
    test("passes when one face is matched by both landmarker and detector", () => {
        const face = makeFaceLandmarks();
        const det = makeDetection();
        const res = evaluateBackgroundFrame({
            rawLandmarks: [face],
            rawDetections: [det],
            frameWidth: 640,
            frameHeight: 480,
        });
        expect(res.safe).toBe(true);
        expect(res.validFaces).toHaveLength(1);
    });

    test("passes when two people are both landmarked and detected", () => {
        const hostFace = makeFaceLandmarks({ minX: 0.35, minY: 0.25, maxX: 0.55, maxY: 0.55 });
        const guestFace = makeFaceLandmarks({ minX: 0.72, minY: 0.2, maxX: 0.86, maxY: 0.42 });
        const hostDet = makeDetection({ minX: 0.35, minY: 0.25, maxX: 0.55, maxY: 0.55 });
        const guestDet = makeDetection({ minX: 0.72, minY: 0.2, maxX: 0.86, maxY: 0.42 });

        const res = evaluateBackgroundFrame({
            rawLandmarks: [hostFace, guestFace],
            rawDetections: [hostDet, guestDet],
            frameWidth: 640,
            frameHeight: 480,
        });
        expect(res.safe).toBe(true);
        expect(res.validFaces).toHaveLength(2);
    });

    test("fails closed when a second person is detected but not landmarked", () => {
        const hostFace = makeFaceLandmarks({ minX: 0.35, minY: 0.25, maxX: 0.55, maxY: 0.55 });
        const hostDet = makeDetection({ minX: 0.35, minY: 0.25, maxX: 0.55, maxY: 0.55 });
        const guestDet = makeDetection({ minX: 0.72, minY: 0.2, maxX: 0.86, maxY: 0.42 });

        const res = evaluateBackgroundFrame({
            rawLandmarks: [hostFace],
            rawDetections: [hostDet, guestDet],
            frameWidth: 640,
            frameHeight: 480,
        });
        expect(res.safe).toBe(false);
        expect(res.reason).toBe("unmasked_face");
    });

    test("fails closed even when a second unmasked face slightly overlaps the host box", () => {
        const hostFace = makeFaceLandmarks({ minX: 0.35, minY: 0.25, maxX: 0.55, maxY: 0.55 });
        const hostDet = makeDetection({ minX: 0.35, minY: 0.25, maxX: 0.55, maxY: 0.55 });
        const shoulderGuestDet = makeDetection({ minX: 0.48, minY: 0.25, maxX: 0.66, maxY: 0.52 });

        const res = evaluateBackgroundFrame({
            rawLandmarks: [hostFace],
            rawDetections: [hostDet, shoulderGuestDet],
            frameWidth: 640,
            frameHeight: 480,
        });
        expect(res.safe).toBe(false);
        expect(res.reason).toBe("unmasked_face");
    });

    test("fails closed when face turns away or is occluded (missing landmarks)", () => {
        const res = evaluateBackgroundFrame({
            rawLandmarks: [],
            rawDetections: [makeDetection()],
            frameWidth: 640,
            frameHeight: 480,
        });
        expect(res.safe).toBe(false);
        expect(res.reason).toBe("no_face_landmarks");
    });

    test("fails closed when landmarker drifts but stateless detector sees no face", () => {
        const res = evaluateBackgroundFrame({
            rawLandmarks: [makeFaceLandmarks()],
            rawDetections: [],
            frameWidth: 640,
            frameHeight: 480,
        });
        expect(res.safe).toBe(false);
        expect(res.reason).toBe("no_face_detection");
    });

    test("fails closed when landmark mesh does not cover detected face position", () => {
        const driftedFace = makeFaceLandmarks({ minX: 0.05, minY: 0.05, maxX: 0.25, maxY: 0.35 });
        const realDet = makeDetection({ minX: 0.55, minY: 0.3, maxX: 0.75, maxY: 0.6 });

        const res = evaluateBackgroundFrame({
            rawLandmarks: [driftedFace],
            rawDetections: [realDet],
            frameWidth: 640,
            frameHeight: 480,
        });
        expect(res.safe).toBe(false);
        expect(res.reason).toBe("unmasked_face");
    });

    test("allows profile landmarks when allowProfileLandmarks is true and detector drops out", () => {
        const res = evaluateBackgroundFrame({
            rawLandmarks: [makeFaceLandmarks()],
            rawDetections: [],
            frameWidth: 640,
            frameHeight: 480,
            allowProfileLandmarks: true,
        });
        expect(res.safe).toBe(true);
        expect(res.reason).toBe("ok_profile");
        expect(res.validFaces).toHaveLength(1);
    });

    test("fails closed if any detection or landmark entry is malformed", () => {
        const resBadDet = evaluateBackgroundFrame({
            rawLandmarks: [makeFaceLandmarks()],
            rawDetections: [{ boundingBox: null }],
            frameWidth: 640,
            frameHeight: 480,
        });
        expect(resBadDet.safe).toBe(false);
        expect(resBadDet.reason).toBe("invalid_detection");

        const resBadLm = evaluateBackgroundFrame({
            rawLandmarks: [makeFaceLandmarks(), []],
            rawDetections: [makeDetection()],
            frameWidth: 640,
            frameHeight: 480,
        });
        expect(resBadLm.safe).toBe(false);
        expect(resBadLm.reason).toBe("invalid_landmarks");
    });
});

describe("createSafetyGate", () => {
    test("stays black during startup/re-entry until lockFrames consecutive safe frames, then blacks out in 0 frames on drop", () => {
        const gate = createSafetyGate({ lockFrames: DEFAULT_LOCK_FRAMES });
        const safeCheck = { safe: true, reason: "ok", validFaces: [makeFaceLandmarks()] };
        const unsafeCheck = { safe: false, reason: "no_face_landmarks", validFaces: [] };

        // Startup: blocked for first 2 frames, unlocks on 3rd consecutive safe frame.
        expect(gate.update(safeCheck)).toMatchObject({ allowVideo: false, reason: "locking", streak: 1 });
        expect(gate.update(safeCheck)).toMatchObject({ allowVideo: false, reason: "locking", streak: 2 });
        const locked = gate.update(safeCheck);
        expect(locked.allowVideo).toBe(true);
        expect(locked.faces).toHaveLength(1);

        // Occlusion / turning away: 0-frame delay to blackout.
        const dropped = gate.update(unsafeCheck);
        expect(dropped.allowVideo).toBe(false);
        expect(dropped.reason).toBe("no_face_landmarks");
        expect(dropped.faces).toHaveLength(0);

        // Re-entry requires a full fresh lock streak.
        expect(gate.update(safeCheck).allowVideo).toBe(false);
        expect(gate.update(safeCheck).allowVideo).toBe(false);
        expect(gate.update(safeCheck).allowVideo).toBe(true);

        // Camera reconnect / mode toggle resets immediately.
        gate.reset("camera_disconnected");
        expect(gate.update(safeCheck).allowVideo).toBe(false);
    });
});

describe("computeHeadFallbackBox", () => {
    function makePersonMask(w, h, rects) {
        const data = new Float32Array(w * h);
        for (const [x0, y0, x1, y1] of rects) {
            for (let y = Math.floor(y0 * h); y < Math.ceil(y1 * h); y++) {
                for (let x = Math.floor(x0 * w); x < Math.ceil(x1 * w); x++) {
                    if (x >= 0 && x < w && y >= 0 && y < h) data[y * w + x] = 0.95;
                }
            }
        }
        return data;
    }

    test("tracks single turned head silhouette with generous padding", () => {
        const mask = makePersonMask(64, 48, [
            [0.4, 0.2, 0.6, 0.55],   // head
            [0.25, 0.55, 0.75, 1.0], // shoulders/torso
        ]);
        const res = computeHeadFallbackBox({
            maskData: mask,
            maskWidth: 64,
            maskHeight: 48,
            lastFaceBox: { minX: 0.42, minY: 0.24, maxX: 0.58, maxY: 0.5, width: 0.16, height: 0.26 },
        });
        expect(res.ok).toBe(true);
        expect(res.box.minX).toBeLessThan(0.4);
        expect(res.box.maxX).toBeGreaterThan(0.6);
        expect(res.box.minY).toBeLessThan(0.2);
        expect(res.box.maxY).toBeGreaterThan(0.55);
    });

    test("fails safe on empty room or two separated heads in frame", () => {
        const empty = makePersonMask(64, 48, []);
        expect(computeHeadFallbackBox({ maskData: empty, maskWidth: 64, maskHeight: 48 }).ok).toBe(false);

        const twoHeads = makePersonMask(64, 48, [
            [0.15, 0.2, 0.32, 0.55],
            [0.65, 0.2, 0.82, 0.55],
        ]);
        const res = computeHeadFallbackBox({ maskData: twoHeads, maskWidth: 64, maskHeight: 48 });
        expect(res.ok).toBe(false);
        expect(res.reason).toBe("multiple_heads");
    });
});
