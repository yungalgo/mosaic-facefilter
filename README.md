# mosaic-facefilter

Real-time stylized 3D face pixelation for streaming and recording. Keeps your identity anonymous while tracking facial motion, with fail-closed privacy protection.

![demo](assets/demo.png)

## Two ways to run

| Option | Platform | How it works in OBS |
|---|---|---|
| **Native OBS Plugin (`Mosaic Camera`)** | Windows & macOS (Apple Silicon) OBS Studio 30+ | Direct OBS Input Source (`+` -> `Mosaic Camera`). Raw webcam never exists as a source in OBS. Zero Electron window or Window Capture needed. |
| **Desktop App (Electron)** | macOS & Windows | Standalone preview window with local bundled MediaPipe models (zero CDN fetches). |

## Native OBS Studio Plugin (Windows & macOS)

The native `Mosaic Camera` source reads your webcam directly via Windows Media Foundation or macOS AVFoundation, runs MediaPipe face detection, 468-point face mesh tracking, and side-turn head segmentation locally via bundled ONNX Runtime CPU (`~2.3 ms/frame`), and renders the opaque 2-pass GPU mosaic straight inside OBS Studio.

Default framing is **Streamer Corner (`5:4`) at `32%` of your OBS canvas height** (`432x346` on 1080p, `576x460` on 1440p, `448x358` on 1728x1117), automatically landing flush in the top-left corner at `(0, 0)` with zero manual resizing. You can switch to `Standard (4:3)`, `Square (1:1)`, `Portrait (4:5)`, `Full Camera`, pick an explicit height (`360p` / `480p` / `720p` / `Native`), or adjust `Zoom (%)` directly in OBS Source Properties.

### Safety design (fail-closed)
- **Zero raw frames on startup or reconnect:** Output stays opaque black until camera frames arrive, models load, and 3 consecutive frames confirm every detected face is covered.
- **Strictly opaque tiles:** Both the 2-pass canonical face mosaic and fallback patches enforce `alpha = 1.0` with blending disabled, so underlying raw video can never bleed through.
- **Smooth side-turn handling:** When you turn 70 to 90 degrees to the side and 468-point tracking drops, `selfie_segmenter` places a rounded opaque mosaic strictly over your head silhouette so the room background stays crisp. Any extra detected background face is locally covered, and empty rooms or multiple unmasked heads fail safe to a chunky full-frame mosaic.
- **Isolated ONNX Runtime:** Loads its own private `data\bin\onnxruntime.dll` at runtime so it never conflicts with other OBS plugins.

### Install (Windows)

1. Download `mosaic-camera-obs-win64.zip` from GitHub Actions / Releases and extract it.
2. Run `.\install-windows.ps1` (installs to `C:\ProgramData\obs-studio\plugins\mosaic-camera\`, no edits to `Program Files`).
3. Restart OBS Studio, click **+** under **Sources**, and choose **Mosaic Camera**.

### Install (macOS Apple Silicon)

1. Download `mosaic-camera-obs-macos-arm64.zip` from GitHub Actions / Releases and unzip it.
2. Copy `mosaic-camera.plugin` into `~/Library/Application Support/obs-studio/plugins/`.
3. Restart OBS Studio, click **+** under **Sources**, and choose **Mosaic Camera**.

Or build and install directly from source (requires Xcode Command Line Tools and CMake):

```bash
./obs/build-macos-plugin.sh
```

### Build from source (Windows)

Requires Visual Studio Build Tools (C++ x64) and CMake:

```powershell
.\obs\build-obs-dll.ps1
```

To build without installing locally (or without OBS installed in `C:\Program Files\obs-studio`):

```powershell
.\obs\build-obs-dll.ps1 -NoInstall -DownloadObsDll
```

## Desktop App (macOS & Windows)

Requires Node.js v18+ (or Bun for running tests).

```bash
git clone https://github.com/yungalgo/mosaic-facefilter.git
cd mosaic-facefilter
npm install
npm start
```

Optional startup flags:
```bash
npm start -- --show-bg --camera "C920" --auto-hide-ui
```

## Architecture & Models

- **Models (`assets/models/` and `obs/data/models/`):** Bundled stock Google MediaPipe models (`face_detector`, `face_landmarks_detector` 468-pt mesh, and `selfie_segmenter`), exported to verified ONNX via `obs/scripts/export_models.py` for the native OBS plugin.
- **GPU mosaic pipeline (`src/renderer/shaders.js` and `obs/data/mosaic.effect`):** Unwraps camera pixels to 512x512 canonical UV space, runs a 4x4 full-tile box downsample to a configurable grid (default `12x14`), point-upsamples with opaque solid fallback, and rewraps onto the depth-tested 3D face mesh (`FACE_SCALE_Y_DOWN = 1.1`).
- **Velocity-adaptive smoothing:** Freezes micro-jitter when sitting still while tracking fast head turns with near-zero lag.

## Testing

```bash
# JS safety gate & shader tests
bun test

# C++ core + live ONNX inference tests (macOS/Linux)
cmake -S obs -B obs/build -DCMAKE_BUILD_TYPE=Release -DBUILD_OBS_PLUGIN=OFF -DBUILD_TESTS=ON
cmake --build obs/build
./obs/build/mosaic_core_tests --data-dir obs/data --ort-lib /path/to/libonnxruntime.{dylib,so}
```

## License

- Desktop Electron app & CLI (`src/`, `bin/`): MIT License
- Native OBS Studio plugin (`obs/`): GPL-2.0-or-later (matching `libobs`; see [obs/LICENSE](obs/LICENSE))
- Bundled MediaPipe models: Apache-2.0; ONNX Runtime: MIT

## Credits

Thanks to [@lschmelzeisen](https://github.com/lschmelzeisen) for [understanding-mediapipe-facemesh-output](https://github.com/lschmelzeisen/understanding-mediapipe-facemesh-output).
