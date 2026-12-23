// Shared WebGL shaders for both the live app (app.js) and offline video CLI (processor.js).
// Every face-mesh output pixel is forced fully opaque (alpha = 1.0) with a solid fallback
// for any empty tile outside the canonical UV oval, so raw underlying video can NEVER bleed through.

export const SOLID_FALLBACK_RGB = [0.08, 0.08, 0.08];

// PASS A: Unwrap camera pixels to canonical UV space (always alpha = 1.0 inside mesh).
export const vertexShaderPassA = `
attribute vec2 aCanonUV;
attribute vec3 aScreenPos;
uniform vec2 uCanvasSize;
varying vec2 vScreenUV;

void main() {
    vec2 posNDC = aCanonUV * 2.0 - 1.0;
    gl_Position = vec4(posNDC, 0.0, 1.0);
    vScreenUV = aScreenPos.xy / uCanvasSize;
}
`;

export const fragmentShaderPassA = `
precision mediump float;
uniform sampler2D uCameraTex;
varying vec2 vScreenUV;

void main() {
    vec3 rgb = texture2D(uCameraTex, vec2(vScreenUV.x, 1.0 - vScreenUV.y)).rgb;
    gl_FragColor = vec4(rgb, 1.0);
}
`;

// TILE DOWNSAMPLE (fboCanon -> fboSmall):
// Full-tile 4x4 evenly spaced box filter so tile colors stay rock-solid at rest (no 1px shimmer)
// and edge tiles overlapping the canonical UV oval pick up full-brightness interior face color
// (alpha = 1.0). Completely empty outside-oval tiles emit alpha = 0.0 ONLY so the scramble pass
// can avoid sampling them; upsample and Pass B both force alpha = 1.0 with a solid fallback.
export const fragmentShaderTileDownsample = `
precision mediump float;
uniform sampler2D uTex;
uniform vec2 uTileGrid;
varying vec2 vUV;

void main() {
    vec2 tileSize = 1.0 / uTileGrid;
    vec2 tileOrigin = floor(vUV * uTileGrid) * tileSize;
    vec3 sumRgb = vec3(0.0);
    float sumA = 0.0;
    for (int dy = 0; dy < 4; dy++) {
        for (int dx = 0; dx < 4; dx++) {
            vec2 offset = vec2((float(dx) + 0.5) * 0.25, (float(dy) + 0.5) * 0.25);
            vec2 p = clamp(tileOrigin + offset * tileSize, vec2(0.0), vec2(1.0));
            vec4 s = texture2D(uTex, p);
            sumRgb += s.rgb * s.a;
            sumA += s.a;
        }
    }
    if (sumA > 0.05) {
        gl_FragColor = vec4(clamp(sumRgb / sumA, 0.0, 1.0), 1.0);
    } else {
        gl_FragColor = vec4(0.08, 0.08, 0.08, 0.0);
    }
}
`;

// OPAQUE TILE UPSAMPLE (fboSmall/fboScramble -> fboCanon):
// Fills any remaining empty tile with solid opaque color so the upsampled canonical mosaic
// texture has alpha = 1.0 at every single texel.
export const fragmentShaderOpaqueBlit = `
precision mediump float;
uniform sampler2D uTex;
varying vec2 vUV;

void main() {
    vec4 c = texture2D(uTex, vUV);
    vec3 rgb = c.a > 0.5 ? c.rgb : vec3(0.08, 0.08, 0.08);
    gl_FragColor = vec4(rgb, 1.0);
}
`;

// PASS B: Rewrap canonical mosaic UV back onto screen space.
// Unconditionally outputs alpha = 1.0 (used with gl.disable(gl.BLEND)) so 0% of the raw
// camera face behind the mesh can ever show through.
export const vertexShaderPassB = `
attribute vec3 aScreenPos;
attribute vec2 aCanonUV;
uniform vec2 uCanvasSize;
varying vec2 vCanonUV;

void main() {
    vec2 posNDC_xy = (aScreenPos.xy / uCanvasSize) * 2.0 - 1.0;
    posNDC_xy.y = -posNDC_xy.y;
    gl_Position = vec4(posNDC_xy, aScreenPos.z, 1.0);
    vCanonUV = aCanonUV;
}
`;

export const fragmentShaderPassB = `
precision mediump float;
uniform sampler2D uPixelCanonTex;
varying vec2 vCanonUV;

void main() {
    vec4 c = texture2D(uPixelCanonTex, vCanonUV);
    vec3 rgb = c.a > 0.5 ? c.rgb : vec3(0.08, 0.08, 0.08);
    gl_FragColor = vec4(rgb, 1.0);
}
`;

// Fullscreen quad vertex & plain blit shader
export const vertexShaderBlit = `
attribute vec2 aPos;
attribute vec2 aUV;
varying vec2 vUV;

void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vUV = aUV;
}
`;

export const fragmentShaderBlit = `
precision mediump float;
uniform sampler2D uTex;
varying vec2 vUV;

void main() {
    gl_FragColor = texture2D(uTex, vUV);
}
`;

// Masked blit - applies alpha from segmentation mask
export const fragmentShaderMasked = `
precision mediump float;
uniform sampler2D uTex;
uniform sampler2D uMask;
varying vec2 vUV;

void main() {
    vec2 uv = vec2(vUV.x, vUV.y);
    vec4 color = texture2D(uTex, uv);
    vec4 mask = texture2D(uMask, uv);
    gl_FragColor = vec4(color.rgb, color.a * mask.a);
}
`;

// Anti-reconstruction: tile scramble + color remap shader.
// If the scrambled neighbor lands on an empty outside-oval tile (alpha < 0.5),
// falls back to the unshifted tile, then face center, then solid dark fill — ALWAYS opaque.
export const fragmentShaderScramble = `
precision mediump float;
uniform sampler2D uTex;
uniform vec2  uTileGrid;
uniform vec4  uScrambleKey;
uniform float uBoundaryMask;
varying vec2 vUV;

float hash(vec2 p, float seed) {
    return fract(sin(dot(p + seed, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    vec2 tileCoord = floor(vUV * uTileGrid);

    float h = hash(tileCoord, uScrambleKey.x);
    vec2 offset = vec2(
        floor(h * 3.0) - 1.0,
        floor(fract(h * 7.0) * 3.0) - 1.0
    );
    vec2 srcTile = clamp(tileCoord + offset, vec2(0.0), uTileGrid - 1.0);
    vec2 srcUV   = (srcTile + 0.5) / uTileGrid;

    vec4 color = texture2D(uTex, srcUV);
    if (color.a < 0.5) {
        color = texture2D(uTex, (tileCoord + 0.5) / uTileGrid);
    }
    if (color.a < 0.5) {
        color = texture2D(uTex, vec2(0.5, 0.5));
    }
    vec3 rgb = color.a >= 0.5 ? color.rgb : vec3(0.08, 0.08, 0.08);

    float hShift = hash(tileCoord, uScrambleKey.y) * 0.3 - 0.15;
    float bShift = hash(tileCoord, uScrambleKey.z) * 0.2 - 0.1;
    rgb.r = clamp(rgb.r + hShift + bShift, 0.0, 1.0);
    rgb.g = clamp(rgb.g - abs(hShift) * 0.5, 0.0, 1.0);
    rgb.b = clamp(rgb.b - hShift + bShift, 0.0, 1.0);

    gl_FragColor = vec4(mix(rgb, vec3(0.0), uBoundaryMask), 1.0);
}
`;

// Full-frame chunky opaque mosaic fallback (used when Show BG is enabled and face tracking
// momentarily drops, e.g. turning far to the side — 0-frame fail-closed privacy without a jarring
// black screen). Averages a 4x4 grid inside each large block and outputs alpha = 1.0.
export const fragmentShaderFullMosaic = `
precision mediump float;
uniform sampler2D uTex;
uniform vec2 uGrid;
varying vec2 vUV;

void main() {
    vec2 cellSize = 1.0 / uGrid;
    vec2 cellOrigin = floor(vUV * uGrid) * cellSize;
    vec3 sumRgb = vec3(0.0);
    for (int dy = 0; dy < 4; dy++) {
        for (int dx = 0; dx < 4; dx++) {
            vec2 offset = vec2((float(dx) + 0.5) * 0.25, (float(dy) + 0.5) * 0.25);
            vec2 p = clamp(cellOrigin + offset * cellSize, vec2(0.0), vec2(1.0));
            sumRgb += texture2D(uTex, p).rgb;
        }
    }
    gl_FragColor = vec4(clamp(sumRgb / 16.0, 0.0, 1.0), 1.0);
}
`;

// Localized head-region opaque mosaic (used on deep 70-90 deg side turns when FaceLandmarker
// drops while the live person silhouette tracks the head). Leaves the surrounding room crisp
// and covers the entire head/profile with chunky opaque tiles (alpha = 1.0 inside the rounded box).
// uBox = vec4(minX, minY, maxX, maxY) in top-left normalized [0..1] screen coords.
export const fragmentShaderRegionMosaic = `
precision mediump float;
uniform sampler2D uTex;
uniform vec4 uBox;
uniform vec2 uGrid;
varying vec2 vUV;

void main() {
    // Convert WebGL bottom-left vUV to top-left screen coordinates to match uBox
    vec2 screenP = vec2(vUV.x, 1.0 - vUV.y);
    vec2 bMin = uBox.xy;
    vec2 bMax = uBox.zw;
    vec2 bSize = max(bMax - bMin, vec2(0.001));
    vec2 bCenter = (bMin + bMax) * 0.5;
    vec2 halfSize = bSize * 0.5;

    // Rounded-rectangle SDF (modest 18% corner radius keeps full face/nose/jaw deeply covered)
    float radius = min(halfSize.x, halfSize.y) * 0.36;
    vec2 q = abs(screenP - bCenter) - (halfSize - vec2(radius));
    float sdf = length(max(q, vec2(0.0))) - radius;
    if (sdf > 0.0) {
        discard;
    }

    vec2 cellSize = 1.0 / uGrid;
    vec2 cellOrigin = floor(vUV * uGrid) * cellSize;
    vec3 sumRgb = vec3(0.0);
    for (int dy = 0; dy < 4; dy++) {
        for (int dx = 0; dx < 4; dx++) {
            vec2 offset = vec2((float(dx) + 0.5) * 0.25, (float(dy) + 0.5) * 0.25);
            vec2 p = clamp(cellOrigin + offset * cellSize, vec2(0.0), vec2(1.0));
            sumRgb += texture2D(uTex, p).rgb;
        }
    }
    gl_FragColor = vec4(clamp(sumRgb / 16.0, 0.0, 1.0), 1.0);
}
`;
