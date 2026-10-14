#!/usr/bin/env bash
# Install Kvaser's linuxcan driver (DKMS) + CANlib SDK -- the system half
# that the Python `canlib` package (already in pyproject.toml) binds to.
# Wraps the exact steps documented in docs/hw_diagnostics/myactuator.md
# ("Driver setup" -> Linux, DKMS install) as one command:
#
#   sudo scripts/install-kvaser-driver.sh                 # download + install
#   sudo scripts/install-kvaser-driver.sh linuxcan.tar.gz # use a local tarball
#
# Stop CAN applications before running: installation unloads the Kvaser stack.
# Existing modules for the running kernel are backed up outside /lib/modules
# before installing, including stale .ko files beside compressed DKMS modules.
# Safety class: system-software install (apt packages, DKMS kernel
# modules, /usr/lib libraries) plus a USB driver rebind of any present
# Kvaser adapter (via fix-kvaser-driver.sh --persist). It never opens a
# CAN channel and never commands a motor.
set -euo pipefail

# Kvaser's stable download endpoint: the EAN identifies the "Kvaser
# LINUX Driver and SDK" product and utm_status=latest always serves the
# current linuxcan.tar.gz (the same link pycanlib's docs install from).
LINUXCAN_URL="https://www.kvaser.com/downloads-kvaser/?utm_source=software&utm_ean=7330130980754&utm_status=latest"

[ "$#" -le 1 ] || {
    echo "usage: sudo $0 [linuxcan.tar.gz]" >&2
    exit 2
}

[ "$(id -u)" -eq 0 ] || {
    echo "error: run as root:  sudo $0 [linuxcan.tar.gz]" >&2
    exit 1
}

workdir=$(mktemp -d /tmp/flowgames-linuxcan.XXXXXX)
backup_dir=""
cleanup() {
    status=$?
    rm -rf "$workdir"
    if [ "$status" -ne 0 ] && [ -n "$backup_dir" ]; then
        echo "Installation incomplete. Previous modules are retained in:" >&2
        echo "  $backup_dir" >&2
        echo "Resolve the error above and rerun this installer." >&2
    fi
    exit "$status"
}
trap cleanup EXIT

# Dependents precede kvcommon so an old common module cannot remain loaded
# while newer physical drivers are installed. Only these vendor modules are
# touched; SocketCAN, unrelated DKMS modules, and other kernels are excluded.
modules=(kvpcicanII kvpcican kvpciefd kvvirtualcan leaf mhydra usbcanII kvcommon)
kernel=$(uname -r)

module_loaded() {
    local loaded_modules
    loaded_modules=$(lsmod) || {
        echo "error: cannot inspect loaded modules; refusing to replace drivers" >&2
        exit 1
    }
    grep -q "^$1 " <<< "$loaded_modules"
}

find_module_files() {
    find "$module_root" \( -type f -o -type l \) \( \
        -name "$1.ko" -o -name "$1.ko.gz" -o \
        -name "$1.ko.xz" -o -name "$1.ko.zst" \) -print0
}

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

# Validate extraction before changing the host. Kvaser requires a source
# directory without spaces, which is why the archive is unpacked under /tmp.
tar xzf "$tarball" -C "$workdir"
find "$workdir" -mindepth 1 -maxdepth 1 -type d -name 'linuxcan*' \
    -print0 > "$workdir/source-dirs"
mapfile -d '' -t source_dirs < "$workdir/source-dirs"
if [ "${#source_dirs[@]}" -ne 1 ]; then
    echo "error: expected one linuxcan/ source directory in $tarball" >&2
    exit 1
fi
srcdir="${source_dirs[0]}"
if [ ! -f "$srcdir/Makefile" ] || [ ! -f "$srcdir/dkms.conf" ]; then
    echo "error: archive lacks the linuxcan Makefile or dkms.conf" >&2
    exit 1
fi

# 2. Build prerequisites; dkms so the module survives kernel upgrades.
if command -v apt-get >/dev/null; then
    apt-get install -y dkms build-essential "linux-headers-$kernel" \
        pkg-config
else
    echo "warning: apt-get not found; make sure dkms, a compiler, kernel" >&2
    echo "headers for $(uname -r), and pkg-config are installed." >&2
fi

# 3. Kernel modules via DKMS (auto-rebuilds after every kernel upgrade).
make -C "$srcdir" dkms

# DKMS can leave an unmanaged .ko from a previous manual install beside its
# new .ko.zst. modprobe may select the old file even when DKMS says "installed".
# Clear all vendor copies for this kernel before the vendor installer loads
# anything. Backups retain relative paths and survive both success and failure.
module_root=$(readlink -f "/lib/modules/$kernel")
for module in "${modules[@]}"; do
    if module_loaded "$module"; then
        modprobe -r "$module" || {
            echo "error: cannot unload $module; stop CAN applications and retry." >&2
            exit 1
        }
    fi
done
for module in "${modules[@]}"; do
    if module_loaded "$module"; then
        echo "error: $module is still loaded; no module files were changed." >&2
        exit 1
    fi
done

manifest="$workdir/installed-modules"
: > "$manifest"
for module in "${modules[@]}"; do
    find_module_files "$module" >> "$manifest"
done
if [ -s "$manifest" ]; then
    backup_dir=$(mktemp -d /var/backups/flowgames-linuxcan.XXXXXX)
    echo "Backing up installed Kvaser modules to $backup_dir"
    while IFS= read -r -d '' module_file; do
        relative_path="${module_file#"$module_root/"}"
        mkdir -p "$backup_dir/$(dirname "$relative_path")"
        mv "$module_file" "$backup_dir/$relative_path"
    done < "$manifest"
    depmod -a "$kernel"
fi

make -C "$srcdir" dkms_install
depmod -a "$kernel"

# Verify the complete stack, rather than trusting DKMS status or a count of
# CANlib channels (which includes virtual devices).
installed_version=$(modinfo -F version kvcommon)
[ -n "$installed_version" ] || {
    echo "error: installed kvcommon has no version metadata" >&2
    exit 1
}
for module in "${modules[@]}"; do
    find_module_files "$module" > "$manifest"
    mapfile -d '' -t installed_files < "$manifest"
    if [ "${#installed_files[@]}" -ne 1 ]; then
        echo "error: expected one installed file for $module; found ${#installed_files[@]}" >&2
        exit 1
    fi
    selected=$(modinfo -F filename "$module")
    if [ "$(readlink -f "$selected")" != "$(readlink -f "${installed_files[0]}")" ] ||
       [ "$(modinfo -F version "$module")" != "$installed_version" ]; then
        echo "error: $module does not resolve to the installed $installed_version stack" >&2
        exit 1
    fi
done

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

# A module already loaded from the old build makes modprobe a no-op. Compare
# build identities after binding so this cannot be reported as a successful
# upgrade. srcversion identifies the build, unlike the release number alone.
for module in "${modules[@]}"; do
    if module_loaded "$module"; then
        expected=$(modinfo -F srcversion "$module")
        loaded=$(cat "/sys/module/$module/srcversion")
        if [ -z "$expected" ] || [ "$loaded" != "$expected" ]; then
            echo "error: loaded $module differs from the installed build; reboot and rerun." >&2
            exit 1
        fi
    fi
done
for module in kvcommon mhydra; do
    module_loaded "$module" || {
        echo "error: required physical CAN driver $module is not loaded" >&2
        exit 1
    }
done

echo
echo "Verified linuxcan module version $installed_version for $kernel."
dkms status
echo "Verify physical channels: uv run --no-sync flowgames-myactuator channels"
echo "With an idle bus, scan the physical channel reported by that command."
