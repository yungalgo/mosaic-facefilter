// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mosaic {

struct CanonicalMeshData {
    // 468 canonical UV pairs = 936 floats
    std::vector<float> uvs;
    // Triangle vertex indices (each in [0, 467]), length divisible by 3
    std::vector<uint16_t> indices;

    bool valid() const {
        return uvs.size() == 468 * 2 && !indices.empty() && (indices.size() % 3 == 0);
    }
};

inline bool parse_json_float_array(const std::filesystem::path &path, std::vector<float> &out, std::string &errOut) {
    std::ifstream in(path);
    if (!in) {
        errOut = "Failed to open " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    out.clear();
    const char *p = text.c_str();
    const char *end = p + text.size();
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == '[' || *p == ']' || *p == ',')) {
            ++p;
        }
        if (p >= end) break;
        char *next = nullptr;
        float val = std::strtof(p, &next);
        if (next == p) {
            errOut = "Invalid float token in " + path.string();
            return false;
        }
        out.push_back(val);
        p = next;
    }
    return !out.empty();
}

inline bool parse_json_u16_array(const std::filesystem::path &path, std::vector<uint16_t> &out, std::string &errOut) {
    std::ifstream in(path);
    if (!in) {
        errOut = "Failed to open " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();

    out.clear();
    const char *p = text.c_str();
    const char *end = p + text.size();
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == '[' || *p == ']' || *p == ',')) {
            ++p;
        }
        if (p >= end) break;
        char *next = nullptr;
        long val = std::strtol(p, &next, 10);
        if (next == p || val < 0 || val > 65535) {
            errOut = "Invalid index token in " + path.string();
            return false;
        }
        out.push_back(static_cast<uint16_t>(val));
        p = next;
    }
    return !out.empty();
}

inline bool load_canonical_mesh(
    const std::filesystem::path &uvPath,
    const std::filesystem::path &triPath,
    CanonicalMeshData &mesh,
    std::string &errOut) {

    if (!parse_json_float_array(uvPath, mesh.uvs, errOut)) return false;
    if (!parse_json_u16_array(triPath, mesh.indices, errOut)) return false;
    if (mesh.uvs.size() != 468 * 2) {
        errOut = "Expected 936 canonical UV floats, got " + std::to_string(mesh.uvs.size());
        return false;
    }
    if (mesh.indices.empty() || (mesh.indices.size() % 3) != 0) {
        errOut = "Invalid triangulation index count: " + std::to_string(mesh.indices.size());
        return false;
    }
    for (uint16_t idx : mesh.indices) {
        if (idx >= 468) {
            errOut = "Triangulation index out of range: " + std::to_string(idx);
            return false;
        }
    }
    return true;
}

} // namespace mosaic
