#!/bin/sh
# xcframework.sh module header version out.xcframework build/slice/<sdk>/lib.a...: a static framework for each library,
# with the header as the module's interface and what it links of the system, so that an app only imports it.
# (xcodebuild -create-xcframework makes the same from frameworks, but refuses to write over an older one.)
set -e
module=$1 header=$2 version=$3 out=$4
shift 4
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
entries=
for lib; do
    sdk=$(basename "$(dirname "$lib")")
    case $sdk in
        macosx) id=macos-arm64 platform=macos variant= name=MacOSX minimum="<key>LSMinimumSystemVersion</key><string>26.0</string>" ;;
        iphoneos) id=ios-arm64 platform=ios variant= name=iPhoneOS minimum="<key>MinimumOSVersion</key><string>26.0</string>" ;;
        iphonesimulator) id=ios-arm64-simulator platform=ios variant=simulator name=iPhoneSimulator minimum="<key>MinimumOSVersion</key><string>26.0</string>" ;;
        *) echo "xcframework.sh: no platform for $lib" >&2; exit 1 ;;
    esac
    framework=$out/$id/$module.framework
    if [ $platform = macos ]; then # versioned, as macOS wants its frameworks
        in=$framework/Versions/A info=$framework/Versions/A/Resources binary=$module.framework/Versions/A/$module
        mkdir -p "$in/Headers" "$in/Modules" "$info"
        ln -sfn A "$framework/Versions/Current"
        for part in "$module" Headers Modules Resources; do ln -sfn "Versions/Current/$part" "$framework/$part"; done
    else
        in=$framework info=$framework binary=$module.framework/$module
        mkdir -p "$in/Headers" "$in/Modules"
    fi
    cp "$lib" "$in/$module"
    cp "$header" "$in/Headers/"
    cat > "$in/Modules/module.modulemap" <<END
framework module $module {
    header "$(basename "$header")"
    export *
    link "compression"
    link framework "CoreGraphics"
    link framework "Foundation"
    link framework "ImageIO"
    link framework "Metal"
}
END
    cat > "$info/Info.plist" <<END
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleExecutable</key><string>$module</string>
	<key>CFBundleIdentifier</key><string>eng.agnostic.$module</string>
	<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
	<key>CFBundleName</key><string>$module</string>
	<key>CFBundlePackageType</key><string>FMWK</string>
	<key>CFBundleShortVersionString</key><string>$version</string>
	<key>CFBundleVersion</key><string>1</string>
	<key>CFBundleSupportedPlatforms</key><array><string>$name</string></array>
	$minimum
</dict>
</plist>
END
    entries="$entries
		<dict>
			<key>BinaryPath</key><string>$binary</string>
			<key>LibraryIdentifier</key><string>$id</string>
			<key>LibraryPath</key><string>$module.framework</string>
			<key>SupportedArchitectures</key><array><string>arm64</string></array>
			<key>SupportedPlatform</key><string>$platform</string>${variant:+
			<key>SupportedPlatformVariant</key><string>$variant</string>}
		</dict>"
done
cp "$root/LICENSE" "$root/NOTICE" "$out/"
cat > "$out/Info.plist" <<END
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>AvailableLibraries</key>
	<array>$entries
	</array>
	<key>CFBundlePackageType</key><string>XFWK</string>
	<key>XCFrameworkFormatVersion</key><string>1.0</string>
</dict>
</plist>
END
