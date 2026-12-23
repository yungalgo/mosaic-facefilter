// SPDX-License-Identifier: GPL-2.0-or-later
#include "capture_win.hpp"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>

namespace mosaic {

namespace {

template <typename T>
void safe_release(T **pp) {
    if (pp && *pp) {
        (*pp)->Release();
        *pp = nullptr;
    }
}

std::string wide_to_utf8(const wchar_t *ws) {
    if (!ws || !ws[0]) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

std::wstring utf8_to_wide(const std::string &s) {
    if (s.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (needed <= 1) return {};
    std::wstring out(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), needed);
    return out;
}

std::string to_lower_ascii(std::string s) {
    for (char &c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

uint64_t steady_now_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

struct ScopedComAndMf {
    bool comOwned = false;
    bool mfOwned = false;

    ScopedComAndMf() {
        const HRESULT hrCom = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        comOwned = SUCCEEDED(hrCom);
        const HRESULT hrMf = MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET);
        mfOwned = SUCCEEDED(hrMf);
    }
    ~ScopedComAndMf() {
        if (mfOwned) MFShutdown();
        if (comOwned) CoUninitialize();
    }
};

std::string get_activate_string(IMFActivate *act, const GUID &key) {
    LPWSTR raw = nullptr;
    UINT32 len = 0;
    if (SUCCEEDED(act->GetAllocatedString(key, &raw, &len)) && raw) {
        std::string s = wide_to_utf8(raw);
        CoTaskMemFree(raw);
        return s;
    }
    return {};
}

bool configure_reader_rgb32(
    IMFSourceReader *reader,
    int prefW,
    int prefH,
    int &outW,
    int &outH,
    LONG &outStride) {

    auto try_set = [&](bool withSize) -> bool {
        IMFMediaType *req = nullptr;
        if (FAILED(MFCreateMediaType(&req))) return false;
        req->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
        req->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
        if (withSize && prefW > 0 && prefH > 0) {
            MFSetAttributeSize(req, MF_MT_FRAME_SIZE, static_cast<UINT32>(prefW), static_cast<UINT32>(prefH));
        }
        const HRESULT hr = reader->SetCurrentMediaType(
            static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), nullptr, req);
        safe_release(&req);
        return SUCCEEDED(hr);
    };

    // Prefer requested native resolution first (e.g. 640x480 or 1280x720), then fall back to camera default.
    if (!try_set(true) && !try_set(false)) {
        return false;
    }

    IMFMediaType *actual = nullptr;
    if (FAILED(reader->GetCurrentMediaType(
            static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), &actual)) || !actual) {
        return false;
    }

    UINT32 w = 0, h = 0;
    const HRESULT hrSize = MFGetAttributeSize(actual, MF_MT_FRAME_SIZE, &w, &h);
    UINT32 rawStride = 0;
    LONG stride = 0;
    if (SUCCEEDED(actual->GetUINT32(MF_MT_DEFAULT_STRIDE, &rawStride))) {
        stride = static_cast<LONG>(rawStride);
    } else if (SUCCEEDED(MFGetStrideForBitmapInfoHeader(MFVideoFormat_RGB32.Data1, w, &stride))) {
        // stride populated
    } else {
        stride = static_cast<LONG>(w * 4);
    }
    safe_release(&actual);

    if (FAILED(hrSize) || w == 0 || h == 0) {
        return false;
    }
    outW = static_cast<int>(w);
    outH = static_cast<int>(h);
    outStride = stride;
    return true;
}

bool open_camera_reader(
    const std::string &targetSymLink,
    int prefW,
    int prefH,
    IMFSourceReader **outReader,
    int &outW,
    int &outH,
    LONG &outStride) {

    *outReader = nullptr;

    std::string chosenLink = targetSymLink;
    if (chosenLink.empty()) {
        const auto devs = enumerate_cameras();
        chosenLink = pick_default_camera(devs);
    }
    if (chosenLink.empty()) {
        return false;
    }

    IMFAttributes *devAttr = nullptr;
    if (FAILED(MFCreateAttributes(&devAttr, 2))) return false;
    devAttr->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
    const std::wstring wLink = utf8_to_wide(chosenLink);
    devAttr->SetString(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK, wLink.c_str());

    IMFMediaSource *source = nullptr;
    const HRESULT hrSrc = MFCreateDeviceSource(devAttr, &source);
    safe_release(&devAttr);
    if (FAILED(hrSrc) || !source) {
        return false;
    }

    IMFAttributes *readerAttr = nullptr;
    if (SUCCEEDED(MFCreateAttributes(&readerAttr, 2))) {
        readerAttr->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
        readerAttr->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE);
    }

    IMFSourceReader *reader = nullptr;
    const HRESULT hrReader = MFCreateSourceReaderFromMediaSource(source, readerAttr, &reader);
    safe_release(&readerAttr);
    safe_release(&source);
    if (FAILED(hrReader) || !reader) {
        return false;
    }

    reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS), FALSE);
    reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), TRUE);

    if (!configure_reader_rgb32(reader, prefW, prefH, outW, outH, outStride)) {
        safe_release(&reader);
        return false;
    }

    *outReader = reader;
    return true;
}

} // namespace

std::vector<CameraDeviceInfo> enumerate_cameras() {
    ScopedComAndMf mf;
    std::vector<CameraDeviceInfo> result;
    if (!mf.mfOwned) return result;

    IMFAttributes *attr = nullptr;
    if (FAILED(MFCreateAttributes(&attr, 1))) return result;
    attr->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);

    IMFActivate **devices = nullptr;
    UINT32 count = 0;
    if (SUCCEEDED(MFEnumDeviceSources(attr, &devices, &count)) && devices) {
        for (UINT32 i = 0; i < count; ++i) {
            if (!devices[i]) continue;
            CameraDeviceInfo info{};
            info.friendlyName = get_activate_string(devices[i], MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME);
            info.symbolicLink = get_activate_string(devices[i], MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK);
            if (!info.symbolicLink.empty()) {
                if (info.friendlyName.empty()) {
                    info.friendlyName = "Camera " + std::to_string(result.size() + 1);
                }
                result.push_back(std::move(info));
            }
            safe_release(&devices[i]);
        }
        CoTaskMemFree(devices);
    }
    safe_release(&attr);
    return result;
}

std::string pick_default_camera(const std::vector<CameraDeviceInfo> &devices) {
    if (devices.empty()) return {};
    for (const auto &d : devices) {
        const std::string lower = to_lower_ascii(d.friendlyName);
        const bool isVirtualOrCapture =
            lower.find("obs virtual") != std::string::npos ||
            lower.find("avermedia") != std::string::npos ||
            lower.find("gc573") != std::string::npos ||
            lower.find("capture") != std::string::npos ||
            lower.find("elgato") != std::string::npos;
        if (!isVirtualOrCapture) {
            return d.symbolicLink;
        }
    }
    return devices[0].symbolicLink;
}

void WinCameraCapture::start(
    const std::string &symbolicLink,
    int preferredWidth,
    int preferredHeight,
    FrameCallback onFrame,
    OfflineCallback onOffline) {

    stop();
    stop_flag_.store(false);
    running_.store(true);
    worker_ = std::thread(
        &WinCameraCapture::worker_loop,
        this,
        symbolicLink,
        preferredWidth,
        preferredHeight,
        std::move(onFrame),
        std::move(onOffline));
}

void WinCameraCapture::stop() {
    stop_flag_.store(true);
    if (worker_.joinable()) {
        worker_.join();
    }
    running_.store(false);
}

void WinCameraCapture::worker_loop(
    std::string symbolicLink,
    int preferredWidth,
    int preferredHeight,
    FrameCallback onFrame,
    OfflineCallback onOffline) {

    ScopedComAndMf mf;
    std::vector<uint8_t> topDownBgra;

    auto sleep_interruptible = [&](int totalMs) {
        for (int elapsed = 0; elapsed < totalMs && !stop_flag_.load(); elapsed += 50) {
            Sleep(50);
        }
    };

    while (!stop_flag_.load()) {
        IMFSourceReader *reader = nullptr;
        int w = 0, h = 0;
        LONG defaultStride = 0;

        if (!open_camera_reader(symbolicLink, preferredWidth, preferredHeight, &reader, w, h, defaultStride)) {
            if (onOffline) onOffline("camera_disconnected");
            sleep_interruptible(1500);
            continue;
        }

        topDownBgra.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4);
        int consecutiveEmpty = 0;

        while (!stop_flag_.load()) {
            DWORD streamIdx = 0;
            DWORD flags = 0;
            LONGLONG timestamp = 0;
            IMFSample *sample = nullptr;

            const HRESULT hr = reader->ReadSample(
                static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                0,
                &streamIdx,
                &flags,
                &timestamp,
                &sample);

            if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM) || (flags & MF_SOURCE_READERF_ERROR)) {
                safe_release(&sample);
                if (onOffline) onOffline("camera_disconnected");
                break;
            }

            if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
                safe_release(&sample);
                if (!configure_reader_rgb32(reader, preferredWidth, preferredHeight, w, h, defaultStride)) {
                    if (onOffline) onOffline("stream_unavailable");
                    break;
                }
                topDownBgra.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4);
                continue;
            }

            if (!sample) {
                if (++consecutiveEmpty > 60) {
                    if (onOffline) onOffline("frame_stale");
                    break;
                }
                Sleep(5);
                continue;
            }
            consecutiveEmpty = 0;

            IMFMediaBuffer *buf = nullptr;
            const HRESULT hrBuf = sample->ConvertToContiguousBuffer(&buf);
            if (SUCCEEDED(hrBuf) && buf) {
                bool copied = false;
                const size_t rowBytes = static_cast<size_t>(w) * 4;

                // Prefer IMF2DBuffer::Lock2D because it unambiguously handles both top-down
                // and bottom-up (negative pitch) Media Foundation video buffers.
                IMF2DBuffer *buf2d = nullptr;
                if (SUCCEEDED(buf->QueryInterface(IID_PPV_ARGS(&buf2d))) && buf2d) {
                    BYTE *scanline0 = nullptr;
                    LONG pitch = 0;
                    if (SUCCEEDED(buf2d->Lock2D(&scanline0, &pitch)) && scanline0 && pitch != 0) {
                        for (int y = 0; y < h; ++y) {
                            const BYTE *srcRow = scanline0 + static_cast<ptrdiff_t>(y) * static_cast<ptrdiff_t>(pitch);
                            std::memcpy(topDownBgra.data() + static_cast<size_t>(y) * rowBytes, srcRow, rowBytes);
                        }
                        buf2d->Unlock2D();
                        copied = true;
                    }
                    safe_release(&buf2d);
                }

                if (!copied) {
                    BYTE *raw = nullptr;
                    DWORD maxLen = 0, curLen = 0;
                    if (SUCCEEDED(buf->Lock(&raw, &maxLen, &curLen)) && raw) {
                        const size_t absStride = static_cast<size_t>(std::abs(defaultStride));
                        if (absStride >= rowBytes && curLen >= absStride * static_cast<size_t>(h)) {
                            const bool bottomUp = (defaultStride < 0);
                            for (int y = 0; y < h; ++y) {
                                const int srcY = bottomUp ? (h - 1 - y) : y;
                                std::memcpy(
                                    topDownBgra.data() + static_cast<size_t>(y) * rowBytes,
                                    raw + static_cast<size_t>(srcY) * absStride,
                                    rowBytes);
                            }
                            copied = true;
                        }
                        buf->Unlock();
                    }
                }

                safe_release(&buf);

                if (copied && !stop_flag_.load()) {
                    // MFVideoFormat_RGB32 often leaves the X/alpha byte zeroed; force opaque 255.
                    for (size_t i = 3; i < topDownBgra.size(); i += 4) {
                        topDownBgra[i] = 255;
                    }
                    if (onFrame) {
                        onFrame(topDownBgra.data(), w, h, steady_now_ms());
                    }
                }
            }
            safe_release(&sample);
        }

        safe_release(&reader);
        if (!stop_flag_.load()) {
            sleep_interruptible(1500);
        }
    }
    running_.store(false);
}

} // namespace mosaic

#else

namespace mosaic {

std::vector<CameraDeviceInfo> enumerate_cameras() { return {}; }
std::string pick_default_camera(const std::vector<CameraDeviceInfo> &) { return {}; }
void WinCameraCapture::start(const std::string &, int, int, FrameCallback, OfflineCallback) {}
void WinCameraCapture::stop() {}
void WinCameraCapture::worker_loop(std::string, int, int, FrameCallback, OfflineCallback) {}

} // namespace mosaic

#endif
