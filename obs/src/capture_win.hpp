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

// Enumerates all Windows Media Foundation video capture devices.
std::vector<CameraDeviceInfo> enumerate_cameras();

// Picks the best default real webcam (skipping virtual cameras and HDMI capture cards when possible).
std::string pick_default_camera(const std::vector<CameraDeviceInfo> &devices);

// Background Media Foundation webcam reader that delivers normalized top-down BGRA32 frames
// with alpha forced to 255 and automatically reconnects if the camera unplugs.
class WinCameraCapture {
public:
    using FrameCallback = std::function<void(const uint8_t *bgra, int width, int height, uint64_t nowMs)>;
    using OfflineCallback = std::function<void(const std::string &reason)>;

    WinCameraCapture() = default;
    ~WinCameraCapture() { stop(); }

    WinCameraCapture(const WinCameraCapture &) = delete;
    WinCameraCapture &operator=(const WinCameraCapture &) = delete;

    void start(
        const std::string &symbolicLink,
        int preferredWidth,
        int preferredHeight,
        FrameCallback onFrame,
        OfflineCallback onOffline);

    void stop();
    bool is_running() const { return running_.load(); }

private:
    void worker_loop(
        std::string symbolicLink,
        int preferredWidth,
        int preferredHeight,
        FrameCallback onFrame,
        OfflineCallback onOffline);

    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> running_{false};
    std::thread worker_;
};

} // namespace mosaic
