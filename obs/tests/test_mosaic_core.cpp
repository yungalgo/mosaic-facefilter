// SPDX-License-Identifier: GPL-2.0-or-later
#include "../src/mesh_data.hpp"
#include "../src/safety.hpp"
#include "../src/tracker.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace mosaic;

namespace {

int g_failed = 0;
int g_passed = 0;

void check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
        ++g_failed;
    } else {
        ++g_passed;
    }
}

#define EXPECT(expr) check((expr), #expr, __LINE__)

std::vector<Landmark3> make_face(
    float minX = 0.35f, float minY = 0.25f, float maxX = 0.55f, float maxY = 0.55f,
    size_t count = kRequiredLandmarks) {
    std::vector<Landmark3> pts(count);
    for (size_t i = 0; i < count; ++i) {
        const float t = count > 1 ? static_cast<float>(i) / static_cast<float>(count - 1) : 0.0f;
        pts[i] = Landmark3{
            minX + (maxX - minX) * t,
            minY + (maxY - minY) * t,
            -0.05f + 0.1f * t,
        };
    }
    return pts;
}

PixelBox make_det(
    float minX = 0.35f, float minY = 0.25f, float maxX = 0.55f, float maxY = 0.55f,
    int fw = 640, int fh = 480) {
    return PixelBox{
        minX * static_cast<float>(fw),
        minY * static_cast<float>(fh),
        (maxX - minX) * static_cast<float>(fw),
        (maxY - minY) * static_cast<float>(fh),
    };
}

std::vector<float> make_mask(int w, int h, const std::vector<std::array<float, 4>> &rects) {
    std::vector<float> data(static_cast<size_t>(w) * static_cast<size_t>(h), 0.0f);
    for (const auto &r : rects) {
        const int y0 = std::max(0, static_cast<int>(std::floor(r[1] * h)));
        const int y1 = std::min(h, static_cast<int>(std::ceil(r[3] * h)));
        const int x0 = std::max(0, static_cast<int>(std::floor(r[0] * w)));
        const int x1 = std::min(w, static_cast<int>(std::ceil(r[2] * w)));
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                data[static_cast<size_t>(y) * w + x] = 0.95f;
            }
        }
    }
    return data;
}

void test_safety_unit() {
    // 1. validate_landmark_face
    auto vf = validate_landmark_face(make_face());
    EXPECT(vf.has_value());
    EXPECT(std::abs(vf->box.width - 0.2f) < 1e-4f);
    EXPECT(std::abs(vf->box.height - 0.3f) < 1e-4f);

    EXPECT(!validate_landmark_face(make_face(0.35f, 0.25f, 0.55f, 0.55f, 100)).has_value());
    auto withNan = make_face();
    withNan[123].x = std::numeric_limits<float>::quiet_NaN();
    EXPECT(!validate_landmark_face(withNan).has_value());
    EXPECT(!validate_landmark_face(make_face(0.5f, 0.5f, 0.505f, 0.505f)).has_value());
    EXPECT(!validate_landmark_face(make_face(1.2f, 0.2f, 1.4f, 0.4f)).has_value());

    // 2. normalize_detection_box
    auto nb = normalize_detection_box(make_det(), 640, 480);
    EXPECT(nb.has_value());
    EXPECT(std::abs(nb->minX - 0.35f) < 1e-4f);
    EXPECT(std::abs(nb->maxY - 0.55f) < 1e-4f);
    EXPECT(!normalize_detection_box(PixelBox{0, 0, 0, 100}, 640, 480).has_value());
    EXPECT(!normalize_detection_box(make_det(), 0, 480).has_value());

    // 3. evaluate_background_frame
    {
        auto r = evaluate_background_frame({make_face()}, {make_det()}, 640, 480);
        EXPECT(r.safe && r.validFaces.size() == 1);
    }
    {
        auto hostF = make_face(0.35f, 0.25f, 0.55f, 0.55f);
        auto guestF = make_face(0.72f, 0.20f, 0.86f, 0.42f);
        auto hostD = make_det(0.35f, 0.25f, 0.55f, 0.55f);
        auto guestD = make_det(0.72f, 0.20f, 0.86f, 0.42f);
        auto r = evaluate_background_frame({hostF, guestF}, {hostD, guestD}, 640, 480);
        EXPECT(r.safe && r.validFaces.size() == 2);

        // Second person unmasked -> fails closed in strict mode, returns extraDetBoxes in graceful mode.
        auto rStrict = evaluate_background_frame({hostF}, {hostD, guestD}, 640, 480, true, false);
        EXPECT(!rStrict.safe && rStrict.reason == "unmasked_face");

        auto rGraceful = evaluate_background_frame({hostF}, {hostD, guestD}, 640, 480, true, true);
        EXPECT(rGraceful.safe && rGraceful.reason == "ok_with_extra_mosaic" && rGraceful.extraDetBoxes.size() == 1);
    }
    {
        // Profile turn: landmarks valid, frontal detector dropped
        auto rStrict = evaluate_background_frame({make_face()}, {}, 640, 480, true, false);
        EXPECT(!rStrict.safe && rStrict.reason == "no_face_detection");
        auto rProf = evaluate_background_frame({make_face()}, {}, 640, 480, true, true);
        EXPECT(rProf.safe && rProf.reason == "ok_profile");
    }
    {
        // Missing landmarks
        auto r = evaluate_background_frame({}, {make_det()}, 640, 480);
        EXPECT(!r.safe && r.reason == "no_face_landmarks");
    }
    {
        // Drifted landmarks not covering detection
        auto drifted = make_face(0.05f, 0.05f, 0.25f, 0.35f);
        auto realDet = make_det(0.55f, 0.30f, 0.75f, 0.60f);
        auto r = evaluate_background_frame({drifted}, {realDet}, 640, 480, true, false);
        EXPECT(!r.safe && r.reason == "unmasked_face");
    }

    // 4. SafetyGate: 3-frame lock, 0-frame instant drop
    {
        SafetyGate gate(kDefaultLockFrames);
        FrameCheck safeCheck{true, "ok", {validate_landmark_face(make_face())->landmarks}, {}, {}};
        FrameCheck unsafeCheck{false, "no_face_landmarks", {}, {}, {}};

        auto v1 = gate.update(safeCheck);
        EXPECT(!v1.allowVideo && v1.reason == "locking" && v1.streak == 1);
        auto v2 = gate.update(safeCheck);
        EXPECT(!v2.allowVideo && v2.reason == "locking" && v2.streak == 2);
        auto v3 = gate.update(safeCheck);
        EXPECT(v3.allowVideo && v3.faces.size() == 1);

        auto drop = gate.update(unsafeCheck);
        EXPECT(!drop.allowVideo && drop.reason == "no_face_landmarks" && drop.faces.empty());
        EXPECT(!gate.update(safeCheck).allowVideo);
        EXPECT(!gate.update(safeCheck).allowVideo);
        EXPECT(gate.update(safeCheck).allowVideo);

        gate.reset("camera_disconnected");
        EXPECT(!gate.update(safeCheck).allowVideo);
    }

    // 5. compute_head_fallback_box
    {
        auto mask = make_mask(64, 48, {{0.4f, 0.2f, 0.6f, 0.55f}, {0.25f, 0.55f, 0.75f, 1.0f}});
        NormBox lastFace{0.42f, 0.24f, 0.58f, 0.50f, 0.16f, 0.26f, 0.50f, 0.37f};
        auto res = compute_head_fallback_box(mask.data(), 64, 48, lastFace);
        EXPECT(res.ok);
        EXPECT(res.box.minX < 0.4f && res.box.maxX > 0.6f);
        EXPECT(res.box.minY < 0.2f && res.box.maxY > 0.55f);

        auto empty = make_mask(64, 48, {});
        EXPECT(!compute_head_fallback_box(empty.data(), 64, 48).ok);

        auto twoHeads = make_mask(64, 48, {{0.15f, 0.2f, 0.32f, 0.55f}, {0.65f, 0.2f, 0.82f, 0.55f}});
        auto res2 = compute_head_fallback_box(twoHeads.data(), 64, 48);
        EXPECT(!res2.ok && res2.reason == "multiple_heads");
    }

    // 6. LandmarkSmoother: micro-jitter damped heavily, fast turn tracked immediately
    {
        LandmarkSmoother smoother;
        auto base = validate_landmark_face(make_face(0.30f, 0.30f, 0.50f, 0.50f))->landmarks;
        smoother.update({base});

        auto jitter = base;
        for (auto &p : jitter) p.x += 0.0008f; // < 0.0014 threshold -> alpha=0.06
        auto s1 = smoother.update({jitter});
        EXPECT(std::abs(s1[0][0].x - base[0].x) < 0.0001f);

        auto jump = base;
        for (auto &p : jump) p.x += 0.05f; // >= 0.014 threshold -> alpha=0.96
        auto s2 = smoother.update({jump});
        EXPECT(std::abs(s2[0][0].x - jump[0].x) < 0.003f);
    }
}

bool load_ppm_as_bgra(const std::filesystem::path &path, std::vector<uint8_t> &bgra, int &w, int &h) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string magic;
    int maxv = 0;
    in >> magic >> w >> h >> maxv;
    if (magic != "P6" || w <= 0 || h <= 0 || maxv != 255) return false;
    in.get(); // consume single whitespace byte
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    in.read(reinterpret_cast<char *>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    if (!in) return false;
    bgra.resize(static_cast<size_t>(w) * h * 4);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        bgra[i * 4 + 0] = rgb[i * 3 + 2];
        bgra[i * 4 + 1] = rgb[i * 3 + 1];
        bgra[i * 4 + 2] = rgb[i * 3 + 0];
        bgra[i * 4 + 3] = 255;
    }
    return true;
}

void test_data_and_onnx(const std::filesystem::path &dataDir, const std::filesystem::path &ortLibPath) {
    CanonicalMeshData mesh;
    std::string err;
    EXPECT(load_canonical_mesh(dataDir / "canonical_468_uv.json", dataDir / "triangulation_468.json", mesh, err));
    EXPECT(mesh.valid());
    EXPECT(mesh.indices.size() == 2694);

    if (ortLibPath.empty()) {
        std::cout << "Skipping live ONNX test (no --ort-lib passed)\n";
        return;
    }

    TrackerPaths paths{
        ortLibPath,
        dataDir / "models" / "face_detector.onnx",
        dataDir / "models" / "face_landmarks_detector.onnx",
        dataDir / "models" / "selfie_segmenter.onnx",
    };

    FaceTracker tracker;
    const bool okInit = tracker.init(paths, 4, err);
    if (!okInit) std::cerr << "tracker.init error: " << err << "\n";
    EXPECT(okInit);

    // Test 1: Blank frame MUST fail closed to FullMosaic in ShowBackground and BlankChroma in FaceOnly.
    const int W = 640, H = 480;
    std::vector<uint8_t> blank(static_cast<size_t>(W) * H * 4, 24);
    for (size_t i = 3; i < blank.size(); i += 4) blank[i] = 255;

    TrackOptions bgOpts{RenderMode::ShowBackground, true, 4};
    auto rBlank = tracker.process_bgra(blank.data(), W, H, W * 4, 1000, bgOpts);
    EXPECT(rBlank.action == OutputAction::FullMosaic);
    EXPECT(rBlank.faces.empty());

    TrackOptions foOpts{RenderMode::FaceOnly, true, 4};
    auto rBlankFo = tracker.process_bgra(blank.data(), W, H, W * 4, 1033, foOpts);
    EXPECT(rBlankFo.action == OutputAction::BlankChroma);

    // Test 2 (optional local real-face PPM): verify full 3-frame lock -> ProtectedFaces + segmenter mask.
    const char *facePpm = std::getenv("MOSAIC_TEST_FACE_PPM");
    if (facePpm && facePpm[0] != '\0') {
        std::vector<uint8_t> faceBgra;
        int fw = 0, fh = 0;
        EXPECT(load_ppm_as_bgra(facePpm, faceBgra, fw, fh));
        tracker.reset_state("test_real_face", true);

        auto f1 = tracker.process_bgra(faceBgra.data(), fw, fh, fw * 4, 2000, bgOpts);
        auto f2 = tracker.process_bgra(faceBgra.data(), fw, fh, fw * 4, 2033, bgOpts);
        auto f3 = tracker.process_bgra(faceBgra.data(), fw, fh, fw * 4, 2066, bgOpts);
        EXPECT(f1.action == OutputAction::FullMosaic);
        EXPECT(f2.action == OutputAction::FullMosaic);
        EXPECT(f3.action == OutputAction::ProtectedFaces);
        EXPECT(f3.faces.size() == 1);

        // Verify selfie_segmenter produces a valid head fallback box on the same frame!
        std::vector<float> segMask;
        EXPECT(tracker.run_selfie_segmenter(faceBgra.data(), fw, fh, fw * 4, segMask));
        EXPECT(segMask.size() == 256 * 256);
        auto headRes = compute_head_fallback_box(segMask.data(), 256, 256);
        EXPECT(headRes.ok);
        std::cout << "Real face ONNX parity verified: locked on frame 3, head fallback box=("
                  << headRes.box.minX << "," << headRes.box.minY << ","
                  << headRes.box.maxX << "," << headRes.box.maxY << ")\n";
    }
}

} // namespace

int main(int argc, char **argv) {
    std::filesystem::path dataDir = "obs/data";
    std::filesystem::path ortLib;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--data-dir" && i + 1 < argc) {
            dataDir = argv[++i];
        } else if (arg == "--ort-lib" && i + 1 < argc) {
            ortLib = argv[++i];
        }
    }

    test_safety_unit();
    test_data_and_onnx(dataDir, ortLib);

    std::cout << "mosaic_core_tests: " << g_passed << " passed, " << g_failed << " failed\n";
    return g_failed == 0 ? 0 : 1;
}
