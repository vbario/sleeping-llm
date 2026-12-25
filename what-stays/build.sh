#!/bin/zsh
# Builds "What Stays.app" in this folder. Needs only Apple's Command Line Tools.
#   ./build.sh          build the app
#   ./build.sh --data   first re-read the project's result files into Resources/results.json
#   ./build.sh --zip    also pack it as What-Stays-mac.zip, for a release
set -e
cd "${0:A:h}"
[[ "$1" == "--data" ]] && python3 -I tools/build_data.py --root "${PWD:h}"
swift build -c release
A="What Stays.app"; T=$(mktemp -d); N="$T/$A"
mkdir -p "$N/Contents/MacOS" "$N/Contents/Resources"
cp .build/release/WhatStays "$N/Contents/MacOS/What Stays"
cp -R Resources/ "$N/Contents/Resources/"
cp -R LICENSES "$N/Contents/Resources/"
swift tools/icon.swift "$T/icon.iconset"; iconutil -c icns "$T/icon.iconset" -o "$N/Contents/Resources/AppIcon.icns"
cat > "$N/Contents/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>What Stays</string>
<key>CFBundleDisplayName</key><string>What Stays</string>
<key>CFBundleIdentifier</key><string>io.github.vbario.what-stays</string>
<key>CFBundleExecutable</key><string>What Stays</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>15.0</string>
<key>LSApplicationCategoryType</key><string>public.app-category.education</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSSupportsAutomaticGraphicsSwitching</key><false/>
</dict></plist>
P
codesign --force --sign - "$N"
rm -rf "$A"; mv "$N" "$A"; rm -rf "$T"
echo "Built: $PWD/$A"
if [[ "$1" == "--zip" ]]; then rm -f What-Stays-mac.zip; ditto -c -k --keepParent "$A" What-Stays-mac.zip; echo "Packed: $PWD/What-Stays-mac.zip"; shasum -a 256 What-Stays-mac.zip; fi
