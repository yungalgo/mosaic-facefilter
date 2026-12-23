// Bundled local MediaPipe Tasks Vision runtime (zero remote CDN requests).
import {
    FaceLandmarker,
    FaceDetector,
    ImageSegmenter,
    FilesetResolver,
} from "/vendor/mediapipe/vision_bundle.mjs";
import {
    computeHeadFallbackBox,
    createSafetyGate,
    evaluateBackgroundFrame,
    normalizeDetectionBox,
    validateLandmarkFace,
} from "./safety.js";
import {
    vertexShaderPassA,
    fragmentShaderPassA,
    fragmentShaderTileDownsample,
    fragmentShaderOpaqueBlit,
    vertexShaderPassB,
    fragmentShaderPassB,
    vertexShaderBlit,
    fragmentShaderBlit,
    fragmentShaderFullMosaic,
    fragmentShaderRegionMosaic,
    fragmentShaderMasked,
    fragmentShaderScramble,
} from "./shaders.js";

const video = document.getElementById('webcam');
const canvas = document.getElementById('output');
const cameraSelect = document.getElementById('cameraSelect');
const faceOnlyToggle = document.getElementById('faceOnlyToggle');
const scrambleToggle = document.getElementById('scrambleToggle');
const showBgToggle = document.getElementById('showBgToggle');
const safetyStatus = document.getElementById('safetyStatus');
const gl = canvas.getContext('webgl', {
    premultipliedAlpha: false,
    antialias: false,
    depth: true
});

if (!gl) {
    setSafetyStatus('WebGL unavailable', '#ff6b6b');
    alert('WebGL not supported');
    throw new Error('WebGL not supported');
}

// Configuration
const CANON_SIZE = 512;      // Canonical UV texture size (stays square)

// How many chunky blocks across and down the face
const TILES_U = 12;
const TILES_V = 14;

// Face mesh scale - extend downward slightly for chin coverage (original crisp silhouette)
const FACE_SCALE_X = 1.0;
const FACE_SCALE_Y_UP = 1.0;
const FACE_SCALE_Y_DOWN = 1.1;

// Full-frame fallback mosaic grid (startup / empty room / multi-person unmasked fallback)
const FULL_MOSAIC_U = 16;
const FULL_MOSAIC_V = 12;

// Local head-region fallback mosaic grid (matches the chunky face-mosaic tile size on side turns)
const HEAD_MOSAIC_U = 36;
const HEAD_MOSAIC_V = 27;
const HEAD_FALLBACK_MAX_AGE_MS = 20000;

// Multi-face tracking & fail-closed safety thresholds
const MAX_FACES = 5;
const STALE_FRAME_MS = 1500;
const RECONNECT_DELAY_MS = 1500;

// ---------------------------------------------------------------------------
// Anti-reconstruction: configuration
// ---------------------------------------------------------------------------

// Geometry distortion amplitude (fraction of face bounding box).
// Higher = more warping, harder to reconstruct, but more visual distortion.
const DISTORT_AMPLITUDE = 0.012;

// Base rotation interval (ms) for entropy subkeys. Each key (geometry and
// color) rotates independently; actual interval = BASE ± JITTER_MS/2.
const SUBKEY_ROTATE_MS = 1000;

// Random ± jitter added to each rotation interval so the rotation cadence
// has no fixed period that could be used as a synchronisation fingerprint.
const JITTER_MS = 300;

// Geometry crossfade duration (ms). On geometry-key rotation the displacement
// field lerps from old to new so head shape morphs smoothly.
const GEOM_HYSTERESIS_MS = 200;

// Black-tile mask duration (ms). On color-key rotation the face tiles fade
// briefly to black, destroying frame-boundary correlations for the attacker.
const MASK_MS = 80;

// ---------------------------------------------------------------------------
// Anti-reconstruction: dual-domain keyed PRNG engine
// ---------------------------------------------------------------------------

// --- Geometry subkey ---
let subKeyGeom     = crypto.getRandomValues(new Uint32Array(4)); // hot-start
let subKeyGeomPrev = new Uint32Array(subKeyGeom);                // copy for lerp
let geomKeyTs      = performance.now();                          // treat as just-rotated
let nextGeomRotMs  = SUBKEY_ROTATE_MS + (Math.random() - 0.5) * JITTER_MS;

// --- Color subkey ---
let subKeyColor    = crypto.getRandomValues(new Uint32Array(4)); // hot-start
let colorKeyTs     = performance.now();
let nextColorRotMs = SUBKEY_ROTATE_MS + (Math.random() - 0.5) * JITTER_MS;

// --- Boundary mask (color channel) ---
let boundaryMaskTs = -MASK_MS; // start fully decayed (no initial flash)

function nextInterval() {
    return SUBKEY_ROTATE_MS + (Math.random() - 0.5) * JITTER_MS;
}

function rotateGeomKeyIfNeeded(now) {
    if (now - geomKeyTs < nextGeomRotMs) return false;
    subKeyGeomPrev.set(subKeyGeom);
    crypto.getRandomValues(subKeyGeom);
    geomKeyTs     = now;
    nextGeomRotMs = nextInterval();
    return true;
}

function rotateColorKeyIfNeeded(now) {
    if (now - colorKeyTs < nextColorRotMs) return false;
    crypto.getRandomValues(subKeyColor);
    colorKeyTs     = now;
    nextColorRotMs = nextInterval();
    return true;
}

function getGeomBlend(now) {
    return Math.min((now - geomKeyTs) / GEOM_HYSTERESIS_MS, 1.0);
}

function getBoundaryMask(now) {
    return Math.max(0.0, 1.0 - (now - boundaryMaskTs) / MASK_MS);
}

function seededRand(seed, key) {
    let s = ((seed ^ key[0] ^ (key[1] << 3)) >>> 0) || 1;
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    return (s >>> 0) / 4294967296;
}

let faceLandmarker = null;
let faceDetector = null;
let imageSegmenter = null;
let visionModelsReady = false;
let currentStream = null;
let webglInitialized = false;
let webglLost = false;
let webcamRunning = false;
let lastVideoTime = -1;
let lastNewFrameWallMs = 0;
let lastDetectTimestampMs = 0;
let cameraSessionId = 0;
let rafId = null;
let reconnectTimer = null;
let preferredDeviceId = null;

const safetyGate = createSafetyGate();

// WebGL resources
let programPassA, programPassB, programBlit, programDownsample, programOpaqueBlit, programFullMosaic, programRegionMosaic, programMasked, programScramble;
let fboCanon, texCanon, fboSmall, texSmall, fboScramble, texScramble;
let cameraTexture, maskTexture;
let quadVBO = null;
let canonicalUVs = null;
let TRI = null;
let smoothedFaces = [];
let lastSafeFaceBox = null;
let lastSafeFaceTs = 0;
let smoothedFallbackBox = null;

// Anti-reconstruction: per-vertex displacement state
let displaceCurr = new Float32Array(468 * 3);
let displacePrev = new Float32Array(468 * 3);

function generateDisplacementField(key) {
    const field = new Float32Array(468 * 3);
    for (let i = 0; i < 468; i++) {
        const seed = i * 7919;
        field[i * 3 + 0] = (seededRand(seed,     key) - 0.5) * DISTORT_AMPLITUDE;
        field[i * 3 + 1] = (seededRand(seed + 1, key) - 0.5) * DISTORT_AMPLITUDE;
        field[i * 3 + 2] = (seededRand(seed + 2, key) - 0.5) * DISTORT_AMPLITUDE * 0.3;
    }
    return field;
}

function refreshDisplacements() {
    displacePrev.set(displaceCurr);
    displaceCurr = generateDisplacementField(subKeyGeom);
}

function setSafetyStatus(text, color = '#f5c542') {
    if (!safetyStatus) return;
    safetyStatus.textContent = text;
    safetyStatus.style.color = color;
}

function isShowBgMode() {
    return !!(showBgToggle && showBgToggle.checked);
}

function isFaceOnlyMode() {
    return !!(faceOnlyToggle && faceOnlyToggle.checked);
}

function clearOpaqueBlack() {
    if (webglLost) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.0, 0.0, 0.0, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
}

function clearChromaGreen() {
    if (webglLost) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.0, 1.0, 0.0, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
}

function clearSafeBlank(showBgMode) {
    if (showBgMode) {
        clearOpaqueBlack();
    } else {
        clearChromaGreen();
    }
}

function formatBlockReason(reason) {
    switch (reason) {
        case 'no_face_landmarks':
        case 'no_face_detection':
            return 'Blocked (no face)';
        case 'unmasked_face':
            return 'Blocked (unmasked face)';
        case 'invalid_landmarks':
        case 'invalid_detection':
            return 'Blocked (tracking invalid)';
        case 'camera_disconnected':
        case 'camera_muted':
        case 'stream_unavailable':
        case 'frame_stale':
            return 'Blocked (camera offline)';
        case 'model_load_failed':
        case 'models_not_ready':
            return 'Blocked (models not ready)';
        case 'segmenter_unavailable':
            return 'Blocked (segmenter unavailable)';
        case 'render_error':
            return 'Blocked (render error)';
        default:
            return 'Blocked';
    }
}

function failClosed(reason) {
    smoothedFaces = [];
    smoothedFallbackBox = null;
    if (reason === 'camera_disconnected' || reason === 'camera_muted' || reason === 'mode_changed' || reason === 'starting_camera') {
        lastSafeFaceBox = null;
        lastSafeFaceTs = 0;
    }
    safetyGate.reset(reason);
    clearSafeBlank(isShowBgMode());
    setSafetyStatus(formatBlockReason(reason), '#ff6b6b');
}

function smoothFallbackBox(box) {
    if (!smoothedFallbackBox) {
        smoothedFallbackBox = { ...box };
        return smoothedFallbackBox;
    }
    const disp = Math.max(
        Math.abs(box.minX - smoothedFallbackBox.minX),
        Math.abs(box.maxX - smoothedFallbackBox.maxX),
        Math.abs(box.minY - smoothedFallbackBox.minY),
        Math.abs(box.maxY - smoothedFallbackBox.maxY)
    );
    // Expand immediately when head moves outward (never lag behind turning head),
    // smoothly damp minor inward jitter so the head mosaic feels rock-solid.
    const alphaGrow = 0.92;
    const alphaShrink = disp < 0.01 ? 0.14 : 0.45;
    const lerpSide = (prev, curr, isGrow) => prev + (curr - prev) * (isGrow ? alphaGrow : alphaShrink);
    smoothedFallbackBox = {
        minX: lerpSide(smoothedFallbackBox.minX, box.minX, box.minX < smoothedFallbackBox.minX),
        minY: lerpSide(smoothedFallbackBox.minY, box.minY, box.minY < smoothedFallbackBox.minY),
        maxX: lerpSide(smoothedFallbackBox.maxX, box.maxX, box.maxX > smoothedFallbackBox.maxX),
        maxY: lerpSide(smoothedFallbackBox.maxY, box.maxY, box.maxY > smoothedFallbackBox.maxY),
    };
    return smoothedFallbackBox;
}

// Velocity-adaptive landmark smoother: freezes micro-jitter when sitting still so mosaic
// panels never shimmer or crawl, while tracking fast head turns with near-zero lag.
function smoothFaces(rawFaces) {
    if (!rawFaces || rawFaces.length === 0) {
        smoothedFaces = [];
        return [];
    }
    if (smoothedFaces.length !== rawFaces.length) {
        smoothedFaces = rawFaces.map((face) => face.map((p) => ({ x: p.x, y: p.y, z: p.z })));
        return smoothedFaces;
    }
    for (let f = 0; f < rawFaces.length; f++) {
        const curr = rawFaces[f];
        const prev = smoothedFaces[f];
        let sumDisp = 0;
        for (let i = 0; i < 468; i++) {
            const dx = curr[i].x - prev[i].x;
            const dy = curr[i].y - prev[i].y;
            sumDisp += Math.hypot(dx, dy);
        }
        const avgDisp = sumDisp / 468;
        let alpha;
        if (avgDisp < 0.0014) {
            alpha = 0.06;
        } else if (avgDisp < 0.0028) {
            alpha = 0.16;
        } else if (avgDisp >= 0.014) {
            alpha = 0.96;
        } else {
            const t = (avgDisp - 0.0028) / (0.014 - 0.0028);
            alpha = 0.16 + t * (0.96 - 0.16);
        }
        const inv = 1.0 - alpha;
        for (let i = 0; i < 468; i++) {
            prev[i].x = prev[i].x * inv + curr[i].x * alpha;
            prev[i].y = prev[i].y * inv + curr[i].y * alpha;
            prev[i].z = prev[i].z * inv + curr[i].z * alpha;
        }
    }
    return smoothedFaces;
}

function hasLiveVideoTrack() {
    if (!currentStream) return false;
    const tracks = currentStream.getVideoTracks();
    return tracks.length > 0 && tracks[0].readyState === 'live' && !tracks[0].muted;
}

// Initialize locally bundled MediaPipe models (shared local wasm fileset; zero CDN fetches)
async function initVisionModels() {
    const filesetResolver = await FilesetResolver.forVisionTasks(
        "/vendor/mediapipe/wasm"
    );

    faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
            modelAssetPath: "/assets/models/face_landmarker.task",
            delegate: "GPU"
        },
        runningMode: "VIDEO",
        numFaces: MAX_FACES,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5
    });

    // Independent stateless face detector used to catch any face missed by
    // FaceLandmarker (e.g. second person entering frame, profile turns, or
    // tracker drift during occlusion).
    const detectorModel = "/assets/models/blaze_face_short_range.tflite";
    try {
        faceDetector = await FaceDetector.createFromOptions(filesetResolver, {
            baseOptions: {
                modelAssetPath: detectorModel,
                delegate: "GPU"
            },
            runningMode: "VIDEO",
            minDetectionConfidence: 0.65
        });
    } catch {
        faceDetector = await FaceDetector.createFromOptions(filesetResolver, {
            baseOptions: {
                modelAssetPath: detectorModel,
                delegate: "CPU"
            },
            runningMode: "VIDEO",
            minDetectionConfidence: 0.65
        });
    }

    // Optional person/background segmenter (only used when Show BG and Face Only
    // are both unchecked). Failure here must never block Show BG or Face Only.
    try {
        imageSegmenter = await ImageSegmenter.createFromOptions(filesetResolver, {
            baseOptions: {
                modelAssetPath: "/assets/models/selfie_segmenter.tflite",
                delegate: "GPU"
            },
            runningMode: "VIDEO",
            outputCategoryMask: false,
            outputConfidenceMasks: true
        });
    } catch {
        imageSegmenter = null;
    }
}

async function loadCanonicalUVs() {
    const response = await fetch('canonical_468_uv.json');
    if (!response.ok) throw new Error(`Failed to load canonical_468_uv.json (${response.status})`);
    const uvArray = await response.json();
    canonicalUVs = new Float32Array(uvArray);
    if (canonicalUVs.length !== 468 * 2) {
        throw new Error(`Bad UV length: ${canonicalUVs.length}`);
    }
}

async function loadTriangulation() {
    const response = await fetch('triangulation_468.json');
    if (!response.ok) throw new Error(`Failed to load triangulation_468.json (${response.status})`);
    const triArray = await response.json();
    TRI = new Uint16Array(triArray);
}

// Initialize WebGL resources
function initWebGL() {
    if (webglInitialized || webglLost) return webglInitialized;

    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);

    programPassA = createProgram(vertexShaderPassA, fragmentShaderPassA);
    programPassB = createProgram(vertexShaderPassB, fragmentShaderPassB);
    programBlit = createProgram(vertexShaderBlit, fragmentShaderBlit);
    programDownsample = createProgram(vertexShaderBlit, fragmentShaderTileDownsample);
    programOpaqueBlit = createProgram(vertexShaderBlit, fragmentShaderOpaqueBlit);
    programFullMosaic = createProgram(vertexShaderBlit, fragmentShaderFullMosaic);
    programRegionMosaic = createProgram(vertexShaderBlit, fragmentShaderRegionMosaic);
    programMasked = createProgram(vertexShaderBlit, fragmentShaderMasked);
    programScramble = createProgram(vertexShaderBlit, fragmentShaderScramble);

    if (!programPassA || !programPassB || !programBlit || !programDownsample || !programOpaqueBlit || !programFullMosaic || !programRegionMosaic || !programMasked || !programScramble) {
        webglInitialized = false;
        clearOpaqueBlack();
        return false;
    }

    ({ fbo: fboCanon, texture: texCanon } = createFramebuffer(CANON_SIZE, CANON_SIZE));
    ({ fbo: fboSmall, texture: texSmall } = createFramebuffer(TILES_U, TILES_V));
    ({ fbo: fboScramble, texture: texScramble } = createFramebuffer(TILES_U, TILES_V));

    if (!fboCanon || !fboSmall || !fboScramble) {
        webglInitialized = false;
        clearOpaqueBlack();
        return false;
    }

    quadVBO = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVBO);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
        -1, -1,  0, 0,
         1, -1,  1, 0,
        -1,  1,  0, 1,
         1,  1,  1, 1
    ]), gl.STATIC_DRAW);

    cameraTexture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, cameraTexture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    maskTexture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, maskTexture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    webglInitialized = true;
    clearSafeBlank(isShowBgMode());
    return true;
}

function createProgram(vertexSource, fragmentSource) {
    const vertexShader = compileShader(gl.VERTEX_SHADER, vertexSource);
    const fragmentShader = compileShader(gl.FRAGMENT_SHADER, fragmentSource);
    if (!vertexShader || !fragmentShader) return null;

    const program = gl.createProgram();
    gl.attachShader(program, vertexShader);
    gl.attachShader(program, fragmentShader);
    gl.linkProgram(program);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        return null;
    }

    return program;
}

function compileShader(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);

    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        return null;
    }

    return shader;
}

function createFramebuffer(width, height) {
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);

    const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!complete) {
        return { fbo: null, texture: null };
    }

    return { fbo, texture };
}

// Enumerate available cameras (cross-platform)
async function getCameras() {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter(d => d.kind === 'videoinput');
}

// Populate selector with available cameras
async function populateCameraList() {
    if (!cameraSelect) return;
    const cameras = await getCameras();
    cameraSelect.innerHTML = '';

    let activeId = null;
    if (currentStream) {
        const track = currentStream.getVideoTracks()[0];
        const settings = track && track.getSettings ? track.getSettings() : {};
        activeId = settings.deviceId || null;
    }

    cameras.forEach((cam, idx) => {
        const opt = document.createElement('option');
        opt.value = cam.deviceId;
        const label = cam.label || `Camera ${idx + 1}`;
        const short = label.length > 12 ? label.slice(0, 12) + '…' : label;
        opt.text = short;
        if (activeId && cam.deviceId === activeId) opt.selected = true;
        cameraSelect.appendChild(opt);
    });
}

function clearReconnectTimer() {
    if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
    }
}

function scheduleReconnect() {
    if (!visionModelsReady || reconnectTimer !== null) return;
    reconnectTimer = setTimeout(async () => {
        reconnectTimer = null;
        if (hasLiveVideoTrack()) return;
        await startCamera(preferredDeviceId, { silent: true });
    }, RECONNECT_DELAY_MS);
}

// Stop current camera stream and immediately fail closed
function stopCamera(reason = 'camera_stopped') {
    if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
    }
    clearReconnectTimer();
    webcamRunning = false;
    lastVideoTime = -1;
    lastNewFrameWallMs = 0;

    if (currentStream) {
        currentStream.getTracks().forEach(t => {
            t.onended = null;
            t.onmute = null;
            t.onunmute = null;
            t.stop();
        });
        currentStream = null;
    }
    video.srcObject = null;
    failClosed(reason);
}

// Start webcam (optionally with a specific deviceId)
async function startCamera(deviceId = null, { silent = false } = {}) {
    const sessionId = ++cameraSessionId;
    preferredDeviceId = deviceId;
    stopCamera('starting_camera');

    if (!visionModelsReady) {
        failClosed('models_not_ready');
        return;
    }

    try {
        let constraints = { video: { width: 640, height: 480 } };
        if (deviceId) {
            constraints = { video: { deviceId: { exact: deviceId }, width: 640, height: 480 } };
        }

        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        if (sessionId !== cameraSessionId) {
            stream.getTracks().forEach(t => t.stop());
            return;
        }

        currentStream = stream;
        const [videoTrack] = stream.getVideoTracks();
        if (videoTrack) {
            videoTrack.onmute = () => {
                if (sessionId !== cameraSessionId) return;
                failClosed('camera_muted');
            };
            videoTrack.onunmute = () => {
                if (sessionId !== cameraSessionId) return;
                safetyGate.reset('camera_resumed');
            };
            videoTrack.onended = () => {
                if (sessionId !== cameraSessionId) return;
                stopCamera('camera_disconnected');
                scheduleReconnect();
            };
        }

        let started = false;
        const beginLoop = () => {
            if (started || sessionId !== cameraSessionId) return;
            if (!video.videoWidth || !video.videoHeight) return;
            started = true;

            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            if (!initWebGL()) {
                failClosed('render_error');
                return;
            }
            failClosed('camera_started');
            webcamRunning = true;
            lastVideoTime = -1;
            lastNewFrameWallMs = performance.now();
            predictWebcam(sessionId);
        };

        video.addEventListener('loadeddata', beginLoop, { once: true });
        video.srcObject = stream;
        if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
            beginLoop();
        }

        await populateCameraList();
    } catch {
        if (sessionId !== cameraSessionId) return;
        if (deviceId) {
            return startCamera(null, { silent });
        }
        failClosed('camera_disconnected');
        if (silent) {
            scheduleReconnect();
        } else {
            alert('Please allow camera access');
        }
    }
}

function setupControlsAndLifecycle() {
    if (cameraSelect) {
        cameraSelect.addEventListener('change', async () => {
            const id = cameraSelect.value;
            await startCamera(id);
        });
    }

    const onModeChange = () => {
        failClosed('mode_changed');
    };
    if (showBgToggle) showBgToggle.addEventListener('change', onModeChange);
    if (faceOnlyToggle) faceOnlyToggle.addEventListener('change', onModeChange);

    for (const evt of ['emptied', 'stalled', 'waiting', 'pause', 'error']) {
        video.addEventListener(evt, () => {
            if (!webcamRunning) return;
            failClosed('stream_unavailable');
        });
    }

    canvas.addEventListener('webglcontextlost', (e) => {
        e.preventDefault();
        webglLost = true;
        webglInitialized = false;
        safetyGate.reset('webgl_lost');
        setSafetyStatus('Blocked (GPU reset)', '#ff6b6b');
    });

    canvas.addEventListener('webglcontextrestored', () => {
        webglLost = false;
        initWebGL();
        failClosed('webgl_restored');
    });

    document.addEventListener('visibilitychange', () => {
        if (!document.hidden) {
            safetyGate.reset('window_resumed');
        }
    });

    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
        navigator.mediaDevices.addEventListener('devicechange', async () => {
            try {
                await populateCameraList();
            } catch {
                // Ignore enumeration errors during hot-unplug transitions.
            }
            if (visionModelsReady && !hasLiveVideoTrack()) {
                failClosed('camera_disconnected');
                scheduleReconnect();
            }
        });
    }
}

// Main prediction loop
function predictWebcam(sessionId) {
    if (sessionId !== cameraSessionId || !webcamRunning) return;
    rafId = requestAnimationFrame(() => predictWebcam(sessionId));

    const now = performance.now();

    // Fail closed immediately if models, WebGL, or camera stream are unhealthy.
    if (
        !visionModelsReady ||
        !webglInitialized ||
        webglLost ||
        !hasLiveVideoTrack() ||
        video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
        !video.videoWidth ||
        !video.videoHeight
    ) {
        failClosed('stream_unavailable');
        return;
    }

    // Rotate geometry and color keys independently on their jittered schedules
    const scrambleOn = scrambleToggle && scrambleToggle.checked;
    if (scrambleOn) {
        if (rotateGeomKeyIfNeeded(now))  refreshDisplacements();
        if (rotateColorKeyIfNeeded(now)) boundaryMaskTs = now;
    }

    // Detect silently frozen/stalled camera feeds
    if (lastVideoTime === video.currentTime) {
        if (lastNewFrameWallMs > 0 && now - lastNewFrameWallMs > STALE_FRAME_MS) {
            failClosed('frame_stale');
        }
        return;
    }

    lastVideoTime = video.currentTime;
    lastNewFrameWallMs = now;

    // Handle mid-stream resolution changes safely
    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        safetyGate.reset('resolution_changed');
    }

    const detectTs = Math.max(Math.floor(now), lastDetectTimestampMs + 1);
    lastDetectTimestampMs = detectTs;

    const showBgMode = isShowBgMode();
    const faceOnlyMode = isFaceOnlyMode();

    try {
        if (showBgMode || !faceOnlyMode) {
            // Any mode that shows room/body pixels MUST pass fail-closed checks
            // before raw camera pixels are ever drawn to the screen framebuffer.
            const landmarkerResults = faceLandmarker.detectForVideo(video, detectTs);
            const detectorResults = faceDetector.detectForVideo(video, detectTs);

            const frameCheck = evaluateBackgroundFrame({
                rawLandmarks: landmarkerResults && landmarkerResults.faceLandmarks,
                rawDetections: detectorResults && detectorResults.detections,
                frameWidth: video.videoWidth,
                frameHeight: video.videoHeight,
                requireDetector: true,
                allowProfileLandmarks: true,
            });
            const verdict = safetyGate.update(frameCheck);

            if (!verdict.allowVideo) {
                smoothedFaces = [];
                if (showBgMode) {
                    gl.bindTexture(gl.TEXTURE_2D, cameraTexture);
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);

                    // Elegant side-turn fallback: if we recently locked onto a seated user
                    // and ImageSegmenter tracks a single head silhouette (with no unmasked
                    // second person), cover ONLY the head/profile region with opaque mosaic
                    // while keeping the room background crisp — zero full-screen drop!
                    const detList = (detectorResults && detectorResults.detections) || [];
                    const normDets = detList
                        .map((d) => normalizeDetectionBox(d, video.videoWidth, video.videoHeight))
                        .filter(Boolean);
                    const hasRecentFace = lastSafeFaceBox && (now - lastSafeFaceTs <= HEAD_FALLBACK_MAX_AGE_MS);
                    let usedHeadMosaic = false;

                    if (
                        hasRecentFace &&
                        imageSegmenter &&
                        verdict.reason !== 'unmasked_face' &&
                        normDets.length <= 1
                    ) {
                        const seg = imageSegmenter.segmentForVideo(video, detectTs);
                        try {
                            if (seg && seg.confidenceMasks && seg.confidenceMasks.length > 0) {
                                const maskTex = seg.confidenceMasks[Math.min(1, seg.confidenceMasks.length - 1)];
                                const headRes = computeHeadFallbackBox({
                                    maskData: maskTex.getAsFloat32Array(),
                                    maskWidth: maskTex.width,
                                    maskHeight: maskTex.height,
                                    lastFaceBox: lastSafeFaceBox,
                                    detBoxes: normDets,
                                });
                                if (headRes.ok && headRes.box) {
                                    const box = smoothFallbackBox(headRes.box);
                                    clearOpaqueBlack();
                                    drawFullscreenQuad(programBlit, cameraTexture, canvas.width, canvas.height);
                                    drawRegionMosaic(box);
                                    usedHeadMosaic = true;
                                }
                            }
                        } finally {
                            if (seg && typeof seg.close === 'function') seg.close();
                        }
                    }

                    if (!usedHeadMosaic) {
                        smoothedFallbackBox = null;
                        drawFullFrameMosaic();
                    }

                    if (verdict.reason === 'locking') {
                        setSafetyStatus(`Locking ${verdict.streak}/${verdict.required}…`, '#f5c542');
                    } else {
                        setSafetyStatus(usedHeadMosaic ? 'Protected (side profile)' : 'Full Mosaic Shield', '#6ee7b7');
                    }
                } else {
                    smoothedFallbackBox = null;
                    clearSafeBlank(false);
                    if (verdict.reason === 'locking') {
                        setSafetyStatus(`Locking ${verdict.streak}/${verdict.required}…`, '#f5c542');
                    } else {
                        setSafetyStatus(formatBlockReason(verdict.reason), '#ff6b6b');
                    }
                }
                return;
            }

            // Record last verified face box for seamless side-profile head fallback.
            if (verdict.boxes && verdict.boxes.length === 1) {
                lastSafeFaceBox = verdict.boxes[0];
                lastSafeFaceTs = now;
            }
            smoothedFallbackBox = null;

            // Frame is verified: upload camera frame and composite background + ALL faces.
            gl.bindTexture(gl.TEXTURE_2D, cameraTexture);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);

            if (showBgMode) {
                clearOpaqueBlack();
                drawFullscreenQuad(programBlit, cameraTexture, canvas.width, canvas.height);
            } else {
                // Segmented person mode: never fall back to raw unmasked background.
                if (!imageSegmenter) {
                    failClosed('segmenter_unavailable');
                    return;
                }
                const seg = imageSegmenter.segmentForVideo(video, detectTs);
                if (!seg || !seg.confidenceMasks || seg.confidenceMasks.length === 0) {
                    failClosed('segmenter_unavailable');
                    return;
                }
                const maskTex = seg.confidenceMasks[Math.min(1, seg.confidenceMasks.length - 1)];
                const maskData = maskTex.getAsFloat32Array();
                const mw = maskTex.width;
                const mh = maskTex.height;
                const rgba = new Uint8Array(mw * mh * 4);
                for (let i = 0; i < maskData.length; i++) {
                    const a = Math.max(0, Math.min(255, Math.round(maskData[i] * 255)));
                    const o = i * 4;
                    rgba[o + 0] = 255;
                    rgba[o + 1] = 255;
                    rgba[o + 2] = 255;
                    rgba[o + 3] = a;
                }
                gl.bindTexture(gl.TEXTURE_2D, maskTexture);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, mw, mh, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
                clearChromaGreen();
                gl.enable(gl.BLEND);
                gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
                drawMaskedVideo();
                gl.disable(gl.BLEND);
            }

            const stableFaces = smoothFaces(verdict.faces);
            for (const landmarks of stableFaces) {
                renderPixelatedFace(landmarks);
            }
            // Cover any extra detected face (e.g. second person in background) with an
            // expanded opaque mosaic patch without wiping the entire camera frame.
            if (verdict.extraDetBoxes && verdict.extraDetBoxes.length > 0) {
                for (const d of verdict.extraDetBoxes) {
                    const px = d.width * 0.2;
                    const py = d.height * 0.2;
                    drawRegionMosaic({
                        minX: Math.max(0, d.minX - px),
                        minY: Math.max(0, d.minY - py),
                        maxX: Math.min(1, d.maxX + px),
                        maxY: Math.min(1, d.maxY + py),
                    });
                }
            }

            const count = verdict.faces.length;
            setSafetyStatus(
                count === 1 ? 'Protected (1 face)' : `Protected (${count} faces)`,
                '#6ee7b7'
            );
        } else {
            // Face-only mode: never draws raw camera background.
            clearChromaGreen();
            const landmarkerResults = faceLandmarker.detectForVideo(video, detectTs);
            const rawFaces = (landmarkerResults && landmarkerResults.faceLandmarks) || [];
            const validFaces = rawFaces
                .map(validateLandmarkFace)
                .filter(Boolean);

            if (validFaces.length > 0) {
                gl.bindTexture(gl.TEXTURE_2D, cameraTexture);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
                const stableFaces = smoothFaces(validFaces.map(f => f.landmarks));
                for (const landmarks of stableFaces) {
                    renderPixelatedFace(landmarks);
                }
                setSafetyStatus('Face Only', '#6ee7b7');
            } else {
                smoothedFaces = [];
                setSafetyStatus('Face Only (blank)', '#9ca3af');
            }
        }
    } catch {
        // Any exception during detection or multi-face rendering overwrites the
        // default framebuffer before the browser composites this frame.
        failClosed('render_error');
    }
}

function drawScramblePass(srcTexture) {
    gl.useProgram(programScramble);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVBO);

    const aPos = gl.getAttribLocation(programScramble, 'aPos');
    const aUV  = gl.getAttribLocation(programScramble, 'aUV');
    gl.enableVertexAttribArray(aPos);
    gl.enableVertexAttribArray(aUV);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(aUV,  2, gl.FLOAT, false, 16, 8);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTexture);
    gl.uniform1i(gl.getUniformLocation(programScramble, 'uTex'), 0);
    gl.uniform2f(gl.getUniformLocation(programScramble, 'uTileGrid'), TILES_U, TILES_V);

    gl.uniform4f(
        gl.getUniformLocation(programScramble, 'uScrambleKey'),
        (subKeyColor[0] >>> 0) / 4294967296,
        (subKeyColor[1] >>> 0) / 4294967296,
        (subKeyColor[2] >>> 0) / 4294967296,
        (subKeyColor[3] >>> 0) / 4294967296
    );

    gl.uniform1f(
        gl.getUniformLocation(programScramble, 'uBoundaryMask'),
        getBoundaryMask(performance.now())
    );

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function drawFullFrameMosaic() {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(programFullMosaic);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVBO);

    const aPos = gl.getAttribLocation(programFullMosaic, 'aPos');
    const aUV  = gl.getAttribLocation(programFullMosaic, 'aUV');
    gl.enableVertexAttribArray(aPos);
    gl.enableVertexAttribArray(aUV);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(aUV,  2, gl.FLOAT, false, 16, 8);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, cameraTexture);
    gl.uniform1i(gl.getUniformLocation(programFullMosaic, 'uTex'), 0);
    gl.uniform2f(gl.getUniformLocation(programFullMosaic, 'uGrid'), FULL_MOSAIC_U, FULL_MOSAIC_V);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function drawRegionMosaic(box) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(programRegionMosaic);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVBO);

    const aPos = gl.getAttribLocation(programRegionMosaic, 'aPos');
    const aUV  = gl.getAttribLocation(programRegionMosaic, 'aUV');
    gl.enableVertexAttribArray(aPos);
    gl.enableVertexAttribArray(aUV);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(aUV,  2, gl.FLOAT, false, 16, 8);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, cameraTexture);
    gl.uniform1i(gl.getUniformLocation(programRegionMosaic, 'uTex'), 0);
    gl.uniform4f(gl.getUniformLocation(programRegionMosaic, 'uBox'), box.minX, box.minY, box.maxX, box.maxY);
    gl.uniform2f(gl.getUniformLocation(programRegionMosaic, 'uGrid'), HEAD_MOSAIC_U, HEAD_MOSAIC_V);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function drawTileDownsample(srcTexture) {
    gl.useProgram(programDownsample);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVBO);

    const aPos = gl.getAttribLocation(programDownsample, 'aPos');
    const aUV  = gl.getAttribLocation(programDownsample, 'aUV');
    gl.enableVertexAttribArray(aPos);
    gl.enableVertexAttribArray(aUV);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(aUV,  2, gl.FLOAT, false, 16, 8);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTexture);
    gl.uniform1i(gl.getUniformLocation(programDownsample, 'uTex'), 0);
    gl.uniform2f(gl.getUniformLocation(programDownsample, 'uTileGrid'), TILES_U, TILES_V);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

// Render the pixelated face effect (multi-pass opaque pipeline — zero see-through tiles)
function renderPixelatedFace(landmarks) {
    const scrambleOn = scrambleToggle && scrambleToggle.checked;

    // PASS A: Unwrap camera to canonical UV space (LINEAR for downsample averaging)
    gl.bindTexture(gl.TEXTURE_2D, texCanon);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fboCanon);
    gl.viewport(0, 0, CANON_SIZE, CANON_SIZE);
    gl.clearColor(0.0, 0.0, 0.0, 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.disable(gl.BLEND);

    renderFaceMesh(programPassA, landmarks, TRI, cameraTexture, true);

    // PIXELATION: 3x3 sub-tile downsample canonical UV -> tile grid (eliminates hollow edge tiles)
    gl.bindFramebuffer(gl.FRAMEBUFFER, fboSmall);
    gl.viewport(0, 0, TILES_U, TILES_V);
    gl.clearColor(0.0, 0.0, 0.0, 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    drawTileDownsample(texCanon);

    // Choose upsample source: scrambled tiles (with empty-tile fallback) or plain tiles
    let upsampleTex = texSmall;
    if (scrambleOn) {
        gl.bindTexture(gl.TEXTURE_2D, texSmall);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

        gl.bindFramebuffer(gl.FRAMEBUFFER, fboScramble);
        gl.viewport(0, 0, TILES_U, TILES_V);
        gl.clearColor(0.0, 0.0, 0.0, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        drawScramblePass(texSmall);
        upsampleTex = texScramble;
    }

    // PIXELATION: Upsample with NEAREST + solid opaque fallback for every tile
    gl.bindTexture(gl.TEXTURE_2D, upsampleTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fboCanon);
    gl.viewport(0, 0, CANON_SIZE, CANON_SIZE);
    gl.clearColor(0.08, 0.08, 0.08, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    drawFullscreenQuad(programOpaqueBlit, upsampleTex, CANON_SIZE, CANON_SIZE);

    // PASS B: Rewrap canonical UV to screen space — LINEAR on 512x512 upsampled canvas for
    // smooth edges without NEAREST snapping jumps, strictly opaque (no alpha blending!).
    gl.bindTexture(gl.TEXTURE_2D, texCanon);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.BLEND);

    renderFaceMesh(programPassB, landmarks, TRI, texCanon, false);

    gl.disable(gl.DEPTH_TEST);
}

// Render face mesh with specified shader program
function renderFaceMesh(program, landmarks, triIndexBuffer, texture, isPassA) {
    gl.useProgram(program);

    const W = canvas.width, H = canvas.height;

    // Compute face center for scaling
    let centerX = 0, centerY = 0;
    for (let i = 0; i < 468; i++) {
        centerX += landmarks[i].x;
        centerY += landmarks[i].y;
    }
    centerX = (centerX / 468) * W;
    centerY = (centerY / 468) * H;

    // Compute z range this frame (MediaPipe: negative toward camera)
    let zmin = 1e9, zmax = -1e9;
    for (let i = 0; i < 468; i++) {
        const z = landmarks[i].z;
        if (z < zmin) zmin = z;
        if (z > zmax) zmax = z;
    }
    const zEps = 1e-6;

    const VERTS = new Float32Array(triIndexBuffer.length * 5);

    const scrambleOn = scrambleToggle && scrambleToggle.checked;
    const blend = scrambleOn ? getGeomBlend(performance.now()) : 0;

    for (let t = 0; t < triIndexBuffer.length; t++) {
        const i = triIndexBuffer[t];
        const lm = landmarks[i];

        let sx = centerX + (lm.x * W - centerX) * FACE_SCALE_X;
        let sy = lm.y * H;

        if (sy > centerY) {
            sy = centerY + (sy - centerY) * FACE_SCALE_Y_DOWN;
        } else {
            sy = centerY + (sy - centerY) * FACE_SCALE_Y_UP;
        }

        if (scrambleOn) {
            const di = i * 3;
            const dx = displacePrev[di + 0] * (1 - blend) + displaceCurr[di + 0] * blend;
            const dy = displacePrev[di + 1] * (1 - blend) + displaceCurr[di + 1] * blend;
            sx += dx * W;
            sy += dy * H;
        }

        const znorm = (lm.z - zmax) / ((zmin - zmax) + zEps);
        let szNDC = -1.0 + 2.0 * (1.0 - znorm);
        if (scrambleOn) {
            const di = i * 3;
            const dz = displacePrev[di + 2] * (1 - blend) + displaceCurr[di + 2] * blend;
            szNDC += dz;
        }

        const u = canonicalUVs[i * 2 + 0];
        const v = canonicalUVs[i * 2 + 1];

        const o = t * 5;
        VERTS[o + 0] = sx;
        VERTS[o + 1] = sy;
        VERTS[o + 2] = szNDC;
        VERTS[o + 3] = u;
        VERTS[o + 4] = v;
    }

    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, VERTS, gl.DYNAMIC_DRAW);

    const aScreenPos = gl.getAttribLocation(program, 'aScreenPos');
    const aCanonUV = gl.getAttribLocation(program, 'aCanonUV');

    gl.enableVertexAttribArray(aScreenPos);
    gl.enableVertexAttribArray(aCanonUV);

    const stride = 20;
    gl.vertexAttribPointer(aScreenPos, 3, gl.FLOAT, false, stride, 0);
    gl.vertexAttribPointer(aCanonUV, 2, gl.FLOAT, false, stride, 12);

    gl.uniform2f(gl.getUniformLocation(program, 'uCanvasSize'), canvas.width, canvas.height);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform1i(gl.getUniformLocation(program, isPassA ? 'uCameraTex' : 'uPixelCanonTex'), 0);

    gl.drawArrays(gl.TRIANGLES, 0, triIndexBuffer.length);

    gl.deleteBuffer(vbo);
}

function drawFullscreenQuad(program, texture, width, height) {
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVBO);

    const aPos = gl.getAttribLocation(program, 'aPos');
    const aUV  = gl.getAttribLocation(program, 'aUV');
    gl.enableVertexAttribArray(aPos);
    gl.enableVertexAttribArray(aUV);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(aUV,  2, gl.FLOAT, false, 16, 8);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform1i(gl.getUniformLocation(program, 'uTex'), 0);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function drawMaskedVideo() {
    gl.useProgram(programMasked);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVBO);

    const aPos = gl.getAttribLocation(programMasked, 'aPos');
    const aUV  = gl.getAttribLocation(programMasked, 'aUV');
    gl.enableVertexAttribArray(aPos);
    gl.enableVertexAttribArray(aUV);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(aUV,  2, gl.FLOAT, false, 16, 8);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, cameraTexture);
    gl.uniform1i(gl.getUniformLocation(programMasked, 'uTex'), 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, maskTexture);
    gl.uniform1i(gl.getUniformLocation(programMasked, 'uMask'), 1);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

// Resolve a preferred camera deviceId by case-insensitive label substring (e.g. "C920").
async function findCameraByName(nameQuery) {
    if (!nameQuery) return null;
    const needle = nameQuery.trim().toLowerCase();
    if (!needle) return null;
    const cameras = await getCameras();
    const match = cameras.find(c => (c.label || '').toLowerCase().includes(needle));
    return match ? match.deviceId : null;
}

// Initialize everything — canvas stays opaque black until models load and
// tracking locks.
async function init() {
    canvas.width = 640;
    canvas.height = 480;
    clearOpaqueBlack();
    setSafetyStatus('Loading models…', '#f5c542');

    // Apply optional CLI startup flags passed via query params (e.g. --show-bg, --camera C920)
    const params = new URLSearchParams(window.location.search);
    if (params.get('showBg') === '1') {
        if (showBgToggle) showBgToggle.checked = true;
        if (faceOnlyToggle) faceOnlyToggle.checked = false;
    }
    if (params.get('scramble') === '1' && scrambleToggle) {
        scrambleToggle.checked = true;
    }
    if (params.get('autoHideUi') === '1') {
        document.body.classList.add('auto-hide-ui');
    }
    const preferredCameraQuery = params.get('camera') || '';

    setupControlsAndLifecycle();

    try {
        await Promise.all([
            initVisionModels(),
            loadCanonicalUVs(),
            loadTriangulation(),
        ]);
        visionModelsReady = !!(faceLandmarker && faceDetector && canonicalUVs && TRI);
        if (!visionModelsReady) {
            throw new Error('Required safety models unavailable');
        }
        const initialDeviceId = await findCameraByName(preferredCameraQuery);
        await startCamera(initialDeviceId);
        // If labels were hidden before initial permission grant, re-check once now that labels are unlocked.
        if (preferredCameraQuery && !initialDeviceId) {
            const matchedAfterGrant = await findCameraByName(preferredCameraQuery);
            if (matchedAfterGrant && matchedAfterGrant !== preferredDeviceId) {
                await startCamera(matchedAfterGrant);
            }
        }
    } catch {
        visionModelsReady = false;
        failClosed('model_load_failed');
    }
}

init();
