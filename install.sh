#!/bin/sh
# Installs the lisa command of the latest release: curl -fsSL https://raw.githubusercontent.com/agnosticeng/lisa-c/main/install.sh | sh
# LISA_BIN: where (default ~/.local/bin). Nothing runs as root; run it again to update.
set -eu
main() {
    url=${LISA_URL:-https://github.com/agnosticeng/lisa-c/releases/latest/download}
    bin=${LISA_BIN:-$HOME/.local/bin}
    case "$(uname -s) $(uname -m)" in
        "Linux x86_64") kind=linux-x86_64-gfx1201 ;;
        "Darwin arm64") kind=macos-arm64 ;;
        *) stop "lisa runs on Linux x86-64 with a Radeon RX 9070 or 9070 XT, and on Apple Silicon Macs" ;;
    esac
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    curl -fsSL "$url/SHA256SUMS" -o "$tmp/sums" || stop "no release at $url"
    line=$(grep -- "$kind.tar.gz\$" "$tmp/sums") || stop "the latest release has no archive for $kind"
    file=${line##* }
    echo "Downloading $file"
    curl -fsSL "$url/$file" -o "$tmp/$file" || stop "$file could not be downloaded"
    if command -v sha256sum > /dev/null; then sum=$(sha256sum "$tmp/$file"); else sum=$(shasum -a 256 "$tmp/$file"); fi
    [ "${sum%% *}" = "${line%% *}" ] || stop "$file is not the file the release lists: its checksum differs"
    tar -xzf "$tmp/$file" -C "$tmp"
    mkdir -p "$bin"
    cp "$tmp/${file%.tar.gz}/lisa" "$bin/.lisa.new"
    chmod 755 "$bin/.lisa.new"
    mv "$bin/.lisa.new" "$bin/lisa"
    echo "Installed $bin/lisa"
    if [ "$kind" != macos-arm64 ]; then
        if ldd "$bin/lisa" 2>&1 | grep -q 'libhsa-runtime64.*not found'; then
            echo "It needs AMD's HSA runtime. On Ubuntu and Debian: sudo apt install libhsa-runtime64-1"
        elif ldd "$bin/lisa" 2>&1 | grep -q 'GLIBC_.*not found'; then
            echo "It needs a newer system (glibc 2.38 or later), or build it from the sources"
        fi
        [ -w /dev/kfd ] || echo "Your user cannot open the card (/dev/kfd). Often: sudo usermod -aG render,video \$USER, then log in again"
    fi
    case ":$PATH:" in *":$bin:"*) ;; *) echo "Add $bin to your PATH" ;; esac
}
stop() { echo "install: $1" >&2; exit 1; }
main
