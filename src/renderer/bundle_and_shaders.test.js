import { describe, expect, test } from "bun:test";
import crypto from "crypto";
import fs from "fs";
import path from "path";
import {
    fragmentShaderFullMosaic,
    fragmentShaderOpaqueBlit,
    fragmentShaderPassA,
    fragmentShaderPassB,
    fragmentShaderRegionMosaic,
    fragmentShaderTileDownsample,
} from "./shaders.js";

const ROOT = path.resolve(import.meta.dir, "../..");

describe("offline MediaPipe bundle & security hardening", () => {
    test("renderer contains zero remote CDN or storage URLs", () => {
        const rendererDir = path.join(ROOT, "src", "renderer");
        for (const name of fs.readdirSync(rendererDir)) {
            if (!/\.(js|mjs|html|css)$/.test(name) || name.endsWith(".test.js")) continue;
            const src = fs.readFileSync(path.join(rendererDir, name), "utf8");
            expect(src).not.toContain("cdn.jsdelivr.net");
            expect(src).not.toContain("storage.googleapis.com");
            expect(src).not.toMatch(/https?:\/\//);
        }
    });

    test("main.js never disables webSecurity and installs strict CSP + network blocker", () => {
        const mainSrc = fs.readFileSync(path.join(ROOT, "src", "main.js"), "utf8");
        expect(mainSrc).not.toMatch(/webSecurity\s*:\s*false/);
        expect(mainSrc).toContain("Content-Security-Policy");
        expect(mainSrc).toContain("onBeforeRequest");
        expect(mainSrc).toContain("protocol.handle");
    });

    test("all bundled MediaPipe models exist and match SHA256SUMS", () => {
        const modelsDir = path.join(ROOT, "assets", "models");
        const sums = fs
            .readFileSync(path.join(modelsDir, "SHA256SUMS"), "utf8")
            .trim()
            .split("\n")
            .filter(Boolean);
        expect(sums.length).toBeGreaterThanOrEqual(3);

        for (const line of sums) {
            const [expectedHash, filename] = line.trim().split(/\s+/);
            const full = path.join(modelsDir, filename);
            expect(fs.existsSync(full)).toBe(true);
            const got = crypto.createHash("sha256").update(fs.readFileSync(full)).digest("hex");
            expect(got).toBe(expectedHash);
        }
    });

    test("local @mediapipe/tasks-vision JS bundle and WASM runtime exist", () => {
        const mpDir = path.join(ROOT, "node_modules", "@mediapipe", "tasks-vision");
        expect(fs.existsSync(path.join(mpDir, "vision_bundle.mjs"))).toBe(true);
        expect(fs.existsSync(path.join(mpDir, "wasm", "vision_wasm_internal.js"))).toBe(true);
        expect(fs.existsSync(path.join(mpDir, "wasm", "vision_wasm_internal.wasm"))).toBe(true);
    });
});

describe("opaque edge tile shader invariants", () => {
    test("all mosaic shaders enforce opaque alpha = 1.0 and solid fallback on empty tiles", () => {
        expect(fragmentShaderPassA).toContain("vec4(rgb, 1.0)");
        expect(fragmentShaderTileDownsample).toContain("sumRgb / sumA");
        expect(fragmentShaderOpaqueBlit).toContain("vec4(rgb, 1.0)");
        expect(fragmentShaderPassB).toContain("vec4(rgb, 1.0)");
        expect(fragmentShaderFullMosaic).toContain("vec4(clamp(sumRgb / 16.0, 0.0, 1.0), 1.0)");
        expect(fragmentShaderRegionMosaic).toContain("vec4(clamp(sumRgb / 16.0, 0.0, 1.0), 1.0)");
    });

    test("neither app.js nor processor.js enables alpha blending during Pass B", () => {
        for (const file of ["app.js", "processor.js"]) {
            const src = fs.readFileSync(path.join(ROOT, "src", "renderer", file), "utf8");
            const idx = src.indexOf("renderFaceMesh(programPassB");
            expect(idx).toBeGreaterThan(-1);
            const beforePassB = src.slice(Math.max(0, idx - 400), idx);
            expect(beforePassB).toContain("gl.disable(gl.BLEND)");
            expect(beforePassB).not.toContain("gl.enable(gl.BLEND)");
        }
    });

    test("native OBS plugin models match SHA256SUMS and enforce opaque Pass B", () => {
        const obsModelsDir = path.join(ROOT, "obs", "data", "models");
        const sums = fs
            .readFileSync(path.join(obsModelsDir, "SHA256SUMS"), "utf8")
            .trim()
            .split("\n")
            .filter(Boolean);
        expect(sums.length).toBe(3);
        for (const line of sums) {
            const [expectedHash, filename] = line.trim().split(/\s+/);
            const full = path.join(obsModelsDir, filename);
            expect(fs.existsSync(full)).toBe(true);
            const got = crypto.createHash("sha256").update(fs.readFileSync(full)).digest("hex");
            expect(got).toBe(expectedHash);
        }

        const fx = fs.readFileSync(path.join(ROOT, "obs", "data", "mosaic.effect"), "utf8");
        expect(fx).toContain("return float4(rgb, 1.0);");
        expect(fx).toContain("return float4(saturate(sumRgb / 16.0), 1.0);");

        const plugin = fs.readFileSync(path.join(ROOT, "obs", "src", "plugin.cpp"), "utf8");
        const passBIdx = plugin.indexOf('gs_effect_loop(effect_, "PassB")');
        expect(passBIdx).toBeGreaterThan(-1);
        const beforePassB = plugin.slice(Math.max(0, passBIdx - 500), passBIdx);
        expect(beforePassB).toContain("gs_enable_blending(false)");
        expect(beforePassB).not.toContain("gs_enable_blending(true)");
        expect(plugin.toLowerCase()).not.toContain("scramble");
    });
});
