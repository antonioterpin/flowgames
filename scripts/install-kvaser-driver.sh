#!/usr/bin/env bash
# Install Kvaser's linuxcan driver (DKMS) + CANlib SDK -- the system half
# that the Python `canlib` package (already in pyproject.toml) binds to.
# Wraps the exact steps documented in docs/hw_diagnostics/myactuator.md
# ("Driver setup" -> Linux, DKMS install) as one command:
#
#   sudo scripts/install-kvaser-driver.sh                 # download + install
#   sudo scripts/install-kvaser-driver.sh linuxcan.tar.gz # use a local tarball
#
# Safety class: system-software install (apt packages, DKMS kernel
# module, /usr/lib libraries) plus a USB driver rebind of any present
# Kvaser adapter (via fix-kvaser-driver.sh --persist). It never opens a
# CAN channel and never commands a motor.
set -euo pipefail

# Kvaser's stable download endpoint: the EAN identifies the "Kvaser
# LINUX Driver and SDK" product and utm_status=latest always serves the
# current linuxcan.tar.gz (the same link pycanlib's docs install from).
LINUXCAN_URL="https://www.kvaser.com/download/?utm_source=software&utm_ean=7330130980754&utm_status=latest"

[ "$(id -u)" -eq 0 ] || {
    echo "error: run as root:  sudo $0 [linuxcan.tar.gz]" >&2
    exit 1
}

workdir=$(mktemp -d /tmp/flowgames-linuxcan.XXXXXX)
trap 'rm -rf "$workdir"' EXIT

# 1. The tarball: use the given one, or fetch Kvaser's current release.
tarball="${1:-}"
if [ -z "$tarball" ]; then
    echo "downloading linuxcan from $LINUXCAN_URL ..."
    tarball="$workdir/linuxcan.tar.gz"
    curl -fL --retry 3 -o "$tarball" "$LINUXCAN_URL" || {
        echo "error: download failed. Fetch the 'Linux drivers and SDK'" >&2
        echo "tarball from https://kvaser.com/linux-drivers-and-sdk/ and" >&2
        echo "re-run:  sudo $0 <path/to/linuxcan.tar.gz>" >&2
        exit 1
    }
fi
[ -f "$tarball" ] || {
    echo "error: no such file: $tarball" >&2
    exit 1
}

# 2. Build prerequisites; dkms so the module survives kernel upgrades.
if command -v apt-get >/dev/null; then
    apt-get install -y dkms build-essential "linux-headers-$(uname -r)" \
        pkg-config
else
    echo "warning: apt-get not found; make sure dkms, a compiler, kernel" >&2
    echo "headers for $(uname -r), and pkg-config are installed." >&2
fi

# 3. Kernel modules via DKMS (auto-rebuilds after every kernel upgrade).
tar xzf "$tarball" -C "$workdir"
srcdir=$(find "$workdir" -maxdepth 1 -type d -name "linuxcan*" | head -1)
[ -n "$srcdir" ] || {
    echo "error: no linuxcan/ directory inside $tarball" >&2
    exit 1
}
make -C "$srcdir" dkms
make -C "$srcdir" dkms_install
modprobe mhydra

# 4. CANlib userspace SDK (libcanlib.so + listChannels).
make -C "$srcdir/canlib"
make -C "$srcdir/canlib" install
ldconfig

# 5. Hand any present adapter to linuxcan and blacklist the in-kernel
#    kvaser_usb driver. Both stacks claim Kvaser USB adapters and
#    whichever loads first wins, but canlib only talks to linuxcan --
#    without this, the first scan after a reboot or replug predictably
#    reports zero channels. With no adapter plugged in yet, the
#    blacklist still lands and covers the first plug-in.
"$(dirname "$0")/fix-kvaser-driver.sh" --persist

echo
echo "linuxcan installed (dkms status: $(dkms status | grep -c linuxcan) entry/entries)."
echo "canlib should now see the channel(s) -- verify with the CAN checks"
echo "in section 1.4 of docs/guides/manual-testing.md."
