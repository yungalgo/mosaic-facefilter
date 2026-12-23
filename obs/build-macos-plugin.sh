#!/usr/bin/env bash
# Build (and optionally install) the native macOS arm64 OBS Studio plugin mosaic-camera.plugin.
# Usage:
#   ./obs/build-macos-plugin.sh
#   ./obs/build-macos-plugin.sh --no-install --download-obs
set -euo pipefail

OBS_DIR="$(cd "$(dirname "$0")" && pwd)"
CACHE_DIR="$OBS_DIR/.build-cache"
BUILD_DIR="$OBS_DIR/build-mac"
OBS_APP="/Applications/OBS.app"
ORT_VERSION="1.32.0"
OBS_VERSION="31.0.4"
NO_INSTALL=0
DOWNLOAD_OBS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-install) NO_INSTALL=1; shift ;;
    --download-obs) DOWNLOAD_OBS=1; shift ;;
    --obs-version) OBS_VERSION="$2"; shift 2 ;;
    --obs-app) OBS_APP="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$CACHE_DIR"

# Detect local OBS.app version if installed
if [[ -f "$OBS_APP/Contents/Info.plist" ]]; then
  OBS_VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$OBS_APP/Contents/Info.plist")"
fi

# 1. Obtain official libobs headers matching OBS_VERSION
SRC_DIR="$CACHE_DIR/obs-studio-$OBS_VERSION"
LIBOBS_INC="$SRC_DIR/libobs"
if [[ ! -f "$LIBOBS_INC/obs-module.h" ]]; then
  TAR_PATH="$CACHE_DIR/OBS-Studio-$OBS_VERSION-Sources.tar.gz"
  URL="https://github.com/obsproject/obs-studio/releases/download/$OBS_VERSION/OBS-Studio-$OBS_VERSION-Sources.tar.gz"
  echo "Downloading OBS Studio $OBS_VERSION headers <- $URL"
  curl -fsSL "$URL" -o "$TAR_PATH"
  mkdir -p "$SRC_DIR"
  tar -xzf "$TAR_PATH" -C "$SRC_DIR" --strip-components=1 "*/libobs" 2>/dev/null || \
    tar -xzf "$TAR_PATH" -C "$SRC_DIR" "libobs"
fi
if [[ ! -f "$LIBOBS_INC/obs-module.h" ]]; then
  echo "Failed to extract libobs headers into $LIBOBS_INC" >&2
  exit 1
fi

CFG_DIR="$CACHE_DIR/obsconfig"
mkdir -p "$CFG_DIR"
IFS='.' read -r VER_MAJ VER_MIN VER_PAT <<< "$OBS_VERSION"
cat > "$CFG_DIR/obsconfig.h" <<EOF
#pragma once
#define OBS_VERSION "$OBS_VERSION"
#define OBS_DATA_PATH ""
#define OBS_INSTALL_PREFIX ""
#define OBS_PLUGIN_DESTINATION ""
#define OBS_RELATIVE_PREFIX ""
#define OBS_RELEASE_CANDIDATE 0
#define OBS_BETA 0
#define LIBOBS_API_MAJOR_VER ${VER_MAJ:-31}
#define LIBOBS_API_MINOR_VER ${VER_MIN:-0}
#define LIBOBS_API_PATCH_VER ${VER_PAT:-0}
#define HAVE_DBUS 0
#define HAVE_PULSEAUDIO 0
#define USE_XDG 0
EOF

# 2. Locate libobs.framework (installed OBS.app or downloaded macOS arm64 DMG)
FW_DIR="$OBS_APP/Contents/Frameworks"
if [[ ! -d "$FW_DIR/libobs.framework" ]]; then
  if [[ "$DOWNLOAD_OBS" -ne 1 ]]; then
    echo "libobs.framework not found in $FW_DIR. Install OBS Studio or pass --download-obs." >&2
    exit 1
  fi
  FW_DIR="$CACHE_DIR/obs-fw-$OBS_VERSION"
  if [[ ! -d "$FW_DIR/libobs.framework" ]]; then
    DMG_PATH="$CACHE_DIR/OBS-Studio-$OBS_VERSION-macOS-Apple.dmg"
    DMG_URL="https://github.com/obsproject/obs-studio/releases/download/$OBS_VERSION/OBS-Studio-$OBS_VERSION-macOS-Apple.dmg"
    echo "Downloading OBS Studio $OBS_VERSION macOS Apple Silicon DMG <- $DMG_URL"
    curl -fsSL "$DMG_URL" -o "$DMG_PATH"
    MNT_DIR="$(mktemp -d)"
    hdiutil attach "$DMG_PATH" -nobrowse -readonly -mountpoint "$MNT_DIR" >/dev/null
    mkdir -p "$FW_DIR"
    cp -R "$MNT_DIR/OBS.app/Contents/Frameworks/libobs.framework" "$FW_DIR/"
    hdiutil detach "$MNT_DIR" >/dev/null || true
    rmdir "$MNT_DIR" || true
  fi
fi

# 3. Download official ONNX Runtime macOS arm64 binary (isolated inside Contents/Resources/bin/)
ORT_DIR="$CACHE_DIR/onnxruntime-osx-arm64-$ORT_VERSION"
ORT_DYLIB="$ORT_DIR/lib/libonnxruntime.$ORT_VERSION.dylib"
if [[ ! -f "$ORT_DYLIB" ]]; then
  ORT_TGZ="$CACHE_DIR/onnxruntime-osx-arm64-$ORT_VERSION.tgz"
  ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/onnxruntime-osx-arm64-$ORT_VERSION.tgz"
  echo "Downloading ONNX Runtime $ORT_VERSION macOS arm64 <- $ORT_URL"
  curl -fsSL "$ORT_URL" -o "$ORT_TGZ"
  tar -xzf "$ORT_TGZ" -C "$CACHE_DIR"
fi
if [[ ! -f "$ORT_DYLIB" ]]; then
  echo "Missing $ORT_DYLIB after extraction" >&2
  exit 1
fi

# 4. Build mosaic-camera + mosaic_core_tests via CMake
rm -rf "$BUILD_DIR"
cmake -S "$OBS_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_OBS_PLUGIN=ON \
  -DBUILD_TESTS=ON \
  "-DLIBOBS_INCLUDE_DIR=$LIBOBS_INC" \
  "-DLIBOBS_CONFIG_DIR=$CFG_DIR" \
  "-DLIBOBS_FRAMEWORK_DIR=$FW_DIR"

cmake --build "$BUILD_DIR" --parallel

# 5. Run C++ safety + real ONNX tests
echo "Running mosaic_core_tests against real ONNX models..."
"$BUILD_DIR/mosaic_core_tests" --data-dir "$OBS_DIR/data" --ort-lib "$ORT_DYLIB"

# 6. Assemble macOS .plugin CFBundle
BUNDLE="$BUILD_DIR/stage/mosaic-camera.plugin"
rm -rf "$BUNDLE"
mkdir -p "$BUNDLE/Contents/MacOS" "$BUNDLE/Contents/Resources/bin" "$BUNDLE/Contents/Resources/models"

cp "$BUILD_DIR/mosaic-camera" "$BUNDLE/Contents/MacOS/mosaic-camera"
cp "$OBS_DIR/data/mosaic.effect" "$BUNDLE/Contents/Resources/"
cp "$OBS_DIR/data/canonical_468_uv.json" "$BUNDLE/Contents/Resources/"
cp "$OBS_DIR/data/triangulation_468.json" "$BUNDLE/Contents/Resources/"
cp "$OBS_DIR/data/models/"* "$BUNDLE/Contents/Resources/models/"
cp "$ORT_DYLIB" "$BUNDLE/Contents/Resources/bin/libonnxruntime.dylib"
cp "$OBS_DIR/LICENSE" "$BUNDLE/Contents/Resources/LICENSE.txt"

# Ensure libonnxruntime.dylib has a clean relative install_name
install_name_tool -id "@loader_path/libonnxruntime.dylib" "$BUNDLE/Contents/Resources/bin/libonnxruntime.dylib"

cat > "$BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleDisplayName</key>
	<string>Mosaic Camera</string>
	<key>CFBundleExecutable</key>
	<string>mosaic-camera</string>
	<key>CFBundleIdentifier</key>
	<string>com.yungalgo.mosaic-camera</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>mosaic-camera</string>
	<key>CFBundlePackageType</key>
	<string>BNDL</string>
	<key>CFBundleShortVersionString</key>
	<string>1.0.0</string>
	<key>CFBundleVersion</key>
	<string>1</string>
	<key>CSResourcesFileMapped</key>
	<true/>
	<key>LSMinimumSystemVersion</key>
	<string>13.0</string>
</dict>
</plist>
EOF

# Ad-hoc sign the dylib and plugin bundle so Apple Silicon macOS loads them cleanly
codesign --force --sign - "$BUNDLE/Contents/Resources/bin/libonnxruntime.dylib"
codesign --force --deep --sign - "$BUNDLE"

echo "Staged macOS OBS plugin bundle at $BUNDLE"

if [[ "$NO_INSTALL" -ne 1 ]]; then
  TARGET_DIR="$HOME/Library/Application Support/obs-studio/plugins"
  mkdir -p "$TARGET_DIR"
  rm -rf "$TARGET_DIR/mosaic-camera.plugin"
  cp -R "$BUNDLE" "$TARGET_DIR/mosaic-camera.plugin"
  echo "Installed Mosaic Camera plugin -> $TARGET_DIR/mosaic-camera.plugin"
  echo "Open OBS Studio, click '+' under Sources, and add 'Mosaic Camera'."
fi
