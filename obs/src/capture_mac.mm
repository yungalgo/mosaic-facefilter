// SPDX-License-Identifier: GPL-2.0-or-later
#include "capture.hpp"

#ifdef __APPLE__

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <mutex>

namespace {

uint64_t steady_now_ms() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

std::string to_lower_ascii(std::string s) {
    for (char &c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

NSArray<AVCaptureDevice *> *discover_video_devices() {
    NSMutableArray<AVCaptureDeviceType> *types = [NSMutableArray arrayWithObject:AVCaptureDeviceTypeBuiltInWideAngleCamera];
    if (@available(macOS 14.0, *)) {
        [types addObject:AVCaptureDeviceTypeExternal];
        [types addObject:AVCaptureDeviceTypeContinuityCamera];
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [types addObject:AVCaptureDeviceTypeExternalUnknown];
#pragma clang diagnostic pop
    }
    AVCaptureDeviceDiscoverySession *session =
        [AVCaptureDeviceDiscoverySession discoverySessionWithDeviceTypes:types
                                                               mediaType:AVMediaTypeVideo
                                                                position:AVCaptureDevicePositionUnspecified];
    return session.devices ? session.devices : @[];
}

} // namespace

@interface MosaicCaptureDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic, assign) std::atomic<bool> *stopFlag;
@property (nonatomic, assign) mosaic::CameraCapture::FrameCallback *onFrame;
@property (nonatomic, assign) mosaic::CameraCapture::OfflineCallback *onOffline;
@property (nonatomic, assign) std::vector<uint8_t> *scratchBgra;
@end

@implementation MosaicCaptureDelegate

- (void)captureOutput:(AVCaptureOutput *)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection *)connection {
    (void)output;
    (void)connection;
    if (!self.stopFlag || self.stopFlag->load()) return;

    CVImageBufferRef imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imageBuffer) return;

    if (CVPixelBufferLockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        return;
    }

    const int w = static_cast<int>(CVPixelBufferGetWidth(imageBuffer));
    const int h = static_cast<int>(CVPixelBufferGetHeight(imageBuffer));
    const size_t bytesPerRow = CVPixelBufferGetBytesPerRow(imageBuffer);
    const uint8_t *base = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(imageBuffer));

    bool ok = false;
    if (base && w > 0 && h > 0 && bytesPerRow >= static_cast<size_t>(w) * 4) {
        const size_t rowBytes = static_cast<size_t>(w) * 4;
        self.scratchBgra->resize(rowBytes * static_cast<size_t>(h));
        uint8_t *dst = self.scratchBgra->data();
        for (int y = 0; y < h; ++y) {
            std::memcpy(dst + static_cast<size_t>(y) * rowBytes,
                        base + static_cast<size_t>(y) * bytesPerRow,
                        rowBytes);
        }
        for (size_t i = 3; i < self.scratchBgra->size(); i += 4) {
            dst[i] = 255;
        }
        ok = true;
    }

    CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);

    if (ok && !self.stopFlag->load() && self.onFrame && *self.onFrame) {
        (*self.onFrame)(self.scratchBgra->data(), w, h, steady_now_ms());
    }
}

- (void)onSessionError:(NSNotification *)note {
    (void)note;
    if (self.stopFlag && self.stopFlag->load()) return;
    if (self.onOffline && *self.onOffline) {
        (*self.onOffline)("camera_disconnected");
    }
}

- (void)onDeviceDisconnected:(NSNotification *)note {
    (void)note;
    if (self.stopFlag && self.stopFlag->load()) return;
    if (self.onOffline && *self.onOffline) {
        (*self.onOffline)("camera_disconnected");
    }
}

@end

namespace mosaic {

struct CameraCapture::MacImpl {
    AVCaptureSession *session = nil;
    AVCaptureVideoDataOutput *output = nil;
    MosaicCaptureDelegate *delegate = nil;
    dispatch_queue_t queue = nullptr;
    FrameCallback onFrame;
    OfflineCallback onOffline;
    std::vector<uint8_t> scratchBgra;
    std::string deviceId;
    int prefW = 640;
    int prefH = 480;

    bool start_av_session(std::atomic<bool> *stopFlag) {
        @autoreleasepool {
            std::string targetId = deviceId;
            if (targetId.empty()) {
                targetId = pick_default_camera(enumerate_cameras());
            }
            if (targetId.empty()) {
                return false;
            }

            NSString *nsId = [NSString stringWithUTF8String:targetId.c_str()];
            AVCaptureDevice *device = [AVCaptureDevice deviceWithUniqueID:nsId];
            if (!device) {
                NSArray<AVCaptureDevice *> *all = discover_video_devices();
                if (all.count > 0) device = all[0];
            }
            if (!device) return false;

            NSError *err = nil;
            AVCaptureDeviceInput *input = [AVCaptureDeviceInput deviceInputWithDevice:device error:&err];
            if (!input || err) return false;

            AVCaptureSession *avSession = [[AVCaptureSession alloc] init];
            [avSession beginConfiguration];

            AVCaptureSessionPreset preset =
                (prefW >= 1280) ? AVCaptureSessionPreset1280x720 : AVCaptureSessionPreset640x480;
            if ([avSession canSetSessionPreset:preset]) {
                avSession.sessionPreset = preset;
            } else if ([avSession canSetSessionPreset:AVCaptureSessionPreset1280x720]) {
                avSession.sessionPreset = AVCaptureSessionPreset1280x720;
            } else if ([avSession canSetSessionPreset:AVCaptureSessionPreset640x480]) {
                avSession.sessionPreset = AVCaptureSessionPreset640x480;
            } else if ([avSession canSetSessionPreset:AVCaptureSessionPresetHigh]) {
                avSession.sessionPreset = AVCaptureSessionPresetHigh;
            }

            if (![avSession canAddInput:input]) {
                [avSession commitConfiguration];
                return false;
            }
            [avSession addInput:input];

            AVCaptureVideoDataOutput *avOutput = [[AVCaptureVideoDataOutput alloc] init];
            avOutput.alwaysDiscardsLateVideoFrames = YES;
            avOutput.videoSettings = @{
                (NSString *)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
            };

            MosaicCaptureDelegate *avDelegate = [[MosaicCaptureDelegate alloc] init];
            avDelegate.stopFlag = stopFlag;
            avDelegate.onFrame = &onFrame;
            avDelegate.onOffline = &onOffline;
            avDelegate.scratchBgra = &scratchBgra;

            [avOutput setSampleBufferDelegate:avDelegate queue:queue];
            if (![avSession canAddOutput:avOutput]) {
                [avSession commitConfiguration];
                return false;
            }
            [avSession addOutput:avOutput];
            [avSession commitConfiguration];

            NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
            [nc addObserver:avDelegate
                   selector:@selector(onSessionError:)
                       name:AVCaptureSessionRuntimeErrorNotification
                     object:avSession];
            [nc addObserver:avDelegate
                   selector:@selector(onDeviceDisconnected:)
                       name:AVCaptureDeviceWasDisconnectedNotification
                     object:device];

            session = avSession;
            output = avOutput;
            delegate = avDelegate;

            [avSession startRunning];
            return avSession.isRunning;
        }
    }
};

std::vector<CameraDeviceInfo> enumerate_cameras() {
    std::vector<CameraDeviceInfo> out;
    @autoreleasepool {
        NSArray<AVCaptureDevice *> *devices = discover_video_devices();
        for (AVCaptureDevice *dev in devices) {
            if (!dev.uniqueID) continue;
            CameraDeviceInfo info{};
            info.symbolicLink = std::string([dev.uniqueID UTF8String]);
            info.friendlyName = dev.localizedName ? std::string([dev.localizedName UTF8String])
                                                  : ("Camera " + std::to_string(out.size() + 1));
            out.push_back(std::move(info));
        }
    }
    return out;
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
            lower.find("elgato") != std::string::npos ||
            lower.find("ndi") != std::string::npos;
        if (!isVirtualOrCapture) {
            return d.symbolicLink;
        }
    }
    return devices[0].symbolicLink;
}

void CameraCapture::start(
    const std::string &deviceId,
    int preferredWidth,
    int preferredHeight,
    FrameCallback onFrame,
    OfflineCallback onOffline) {

    stop();
    stop_flag_.store(false);
    running_.store(true);

    impl_ = new MacImpl();
    impl_->deviceId = deviceId;
    impl_->prefW = preferredWidth;
    impl_->prefH = preferredHeight;
    impl_->onFrame = std::move(onFrame);
    impl_->onOffline = std::move(onOffline);
    impl_->queue = dispatch_queue_create("com.mosaic.camera.capture", DISPATCH_QUEUE_SERIAL);

    MacImpl *impl = impl_;
    std::atomic<bool> *stopFlag = &stop_flag_;

    dispatch_async(impl->queue, ^{
        if (stopFlag->load()) return;

        const AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        if (status == AVAuthorizationStatusAuthorized) {
            if (!impl->start_av_session(stopFlag) && impl->onOffline) {
                impl->onOffline("camera_disconnected");
            }
        } else if (status == AVAuthorizationStatusNotDetermined) {
            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                                     completionHandler:^(BOOL granted) {
                dispatch_async(impl->queue, ^{
                    if (stopFlag->load()) return;
                    if (granted) {
                        if (!impl->start_av_session(stopFlag) && impl->onOffline) {
                            impl->onOffline("camera_disconnected");
                        }
                    } else if (impl->onOffline) {
                        impl->onOffline("camera_permission_denied");
                    }
                });
            }];
        } else {
            if (impl->onOffline) {
                impl->onOffline("camera_permission_denied");
            }
        }
    });
}

void CameraCapture::stop() {
    stop_flag_.store(true);
    if (impl_) {
        MacImpl *impl = impl_;
        impl_ = nullptr;
        if (impl->queue) {
            dispatch_sync(impl->queue, ^{
                @autoreleasepool {
                    if (impl->delegate) {
                        [[NSNotificationCenter defaultCenter] removeObserver:impl->delegate];
                    }
                    if (impl->output) {
                        [impl->output setSampleBufferDelegate:nil queue:nullptr];
                    }
                    if (impl->session) {
                        [impl->session stopRunning];
                    }
                    impl->session = nil;
                    impl->output = nil;
                    impl->delegate = nil;
                }
            });
            impl->queue = nullptr;
        }
        delete impl;
    }
    running_.store(false);
}

} // namespace mosaic

#endif
