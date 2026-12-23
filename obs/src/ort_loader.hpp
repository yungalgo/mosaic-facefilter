// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "../third_party/onnxruntime_c_api.h"

#include <filesystem>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace mosaic {

// Dynamically loads a private copy of onnxruntime (dll / dylib / so) at runtime
// so the OBS plugin never links against onnxruntime.lib and cannot collide with
// another plugin's ONNX Runtime version in OBS's global plugin directory.
class OrtLibrary {
public:
    OrtLibrary() = default;
    ~OrtLibrary() { unload(); }

    OrtLibrary(const OrtLibrary &) = delete;
    OrtLibrary &operator=(const OrtLibrary &) = delete;

    bool load(const std::filesystem::path &libPath, std::string &errOut) {
        unload();
        if (!std::filesystem::exists(libPath)) {
            errOut = "ONNX Runtime library not found: " + libPath.string();
            return false;
        }

        using GetApiBaseFn = const OrtApiBase *(ORT_API_CALL *)();
        GetApiBaseFn getApiBase = nullptr;

#ifdef _WIN32
        std::wstring absPath = std::filesystem::absolute(libPath).wstring();
        handle_ = LoadLibraryExW(absPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!handle_) {
            errOut = "LoadLibraryExW failed for " + libPath.string() +
                     " (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        getApiBase = reinterpret_cast<GetApiBaseFn>(GetProcAddress(handle_, "OrtGetApiBase"));
#else
        std::string absPath = std::filesystem::absolute(libPath).string();
        handle_ = dlopen(absPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle_) {
            const char *dlErr = dlerror();
            errOut = std::string("dlopen failed: ") + (dlErr ? dlErr : "unknown");
            return false;
        }
        getApiBase = reinterpret_cast<GetApiBaseFn>(dlsym(handle_, "OrtGetApiBase"));
#endif

        if (!getApiBase) {
            errOut = "Symbol OrtGetApiBase not found in " + libPath.string();
            unload();
            return false;
        }

        const OrtApiBase *base = getApiBase();
        if (!base) {
            errOut = "OrtGetApiBase() returned null";
            unload();
            return false;
        }

        api_ = base->GetApi(ORT_API_VERSION);
        if (!api_) {
            errOut = "OrtApi version " + std::to_string(ORT_API_VERSION) + " not supported";
            unload();
            return false;
        }
        return true;
    }

    void unload() {
        api_ = nullptr;
        if (handle_) {
#ifdef _WIN32
            FreeLibrary(handle_);
#else
            dlclose(handle_);
#endif
            handle_ = nullptr;
        }
    }

    const OrtApi *api() const { return api_; }
    bool is_loaded() const { return api_ != nullptr; }

private:
#ifdef _WIN32
    HMODULE handle_ = nullptr;
#else
    void *handle_ = nullptr;
#endif
    const OrtApi *api_ = nullptr;
};

} // namespace mosaic
