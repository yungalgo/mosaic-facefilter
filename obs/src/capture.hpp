// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace mosaic {

struct CameraDeviceInfo {
    std::string friendlyName;
    std::string symbolicLink;
};

// Enumerates available video capture devices (Media Foundation on Windows, AVFoundation on macOS).
std::vector<CameraDeviceInfo> enumerate_cameras();

// Picks the best default real webcam (skipping virtual cameras and HDMI capture cards when possible).
std::string pick_default_camera(const std::vector<CameraDeviceInfo> &devices);

// Background webcam reader that delivers normalized top-down BGRA32 frames
// with alpha forced to 255 and automatically reconnects if the camera unplugs.
class CameraCapture {
public:
    using FrameCallback = std::function<void(const uint8_t *bgra, int width, int height, uint64_t nowMs)>;
    using OfflineCallback = std::function<void(const std::string &reason)>;

    CameraCapture() = default;
    ~CameraCapture() { stop(); }

    CameraCapture(const CameraCapture &) = delete;
    CameraCapture &operator=(const CameraCapture &) = delete;

    void start(
        const std::string &deviceId,
        int preferredWidth,
        int preferredHeight,
        FrameCallback onFrame,
        OfflineCallback onOffline);

    void stop();
    bool is_running() const { return running_.load(); }

private:
#ifdef _WIN32
    void worker_loop(
        std::string deviceId,
        int preferredWidth,
        int preferredHeight,
        FrameCallback onFrame,
        OfflineCallback onOffline);
    std::thread worker_;
#elif defined(__APPLE__)
    struct MacImpl;
    MacImpl *impl_ = nullptr;
#endif
    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> running_{false};
};

} // namespace mosaic
