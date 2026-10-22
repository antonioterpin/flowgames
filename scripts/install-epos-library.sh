#!/usr/bin/env bash
# Install Maxon's EPOS Command Library -- the proprietary shared library
# the Maxon EPOS2 actuator loads via ctypes. It is not on PyPI; download
# EPOS-Linux-Library-En.zip from https://www.maxongroup.com (Downloads ->
# search "EPOS Command Library"; accepting Maxon's EULA is why this
# script cannot download it for you), then run the exact steps documented
# in docs/hw_diagnostics/maxon-actuation.md ("Driver setup") as one
# command:
#
#   sudo scripts/install-epos-library.sh EPOS-Linux-Library-En.zip
#
# Safety class: system-software install only (files under /opt, /usr/lib
# symlinks, FTDI udev rules, dialout group membership). It never opens a
# serial port and never commands the motor.
set -euo pipefail

[ "$(id -u)" -eq 0 ] || {
    echo "error: run as root:  sudo $0 <EPOS-Linux-Library-En.zip>" >&2
    exit 1
}
zipfile="${1:-}"
[ -n "$zipfile" ] && [ -f "$zipfile" ] || {
    echo "usage: sudo $0 <EPOS-Linux-Library-En.zip>" >&2
    echo "Download it from https://www.maxongroup.com (Downloads -> search" >&2
    echo "\"EPOS Command Library\"); the EULA step is manual by design." >&2
    exit 1
}

workdir=$(mktemp -d /tmp/flowgames-epos.XXXXXX)
trap 'rm -rf "$workdir"' EXIT

# 1. Extract (python3 fallback for hosts without unzip).
if command -v unzip >/dev/null; then
    unzip -q "$zipfile" -d "$workdir"
else
    python3 -c "import sys, zipfile; \
        zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
        "$zipfile" "$workdir"
fi

# 2. Run Maxon's installer FROM ITS OWN DIRECTORY: it uses relative
#    paths, so running it from anywhere else silently skips the file
#    copies while still creating dangling /usr/lib symlinks.
installer=$(find "$workdir" -name install.sh | head -1)
[ -n "$installer" ] || {
    echo "error: no install.sh inside $zipfile -- is this the EPOS Linux" >&2
    echo "Library archive?" >&2
    exit 1
}
(cd "$(dirname "$installer")" && bash install.sh)

# 3. The FTDI serial device needs dialout membership (re-login to apply).
if [ -n "${SUDO_USER:-}" ]; then
    usermod -aG dialout "$SUDO_USER"
    echo "added $SUDO_USER to dialout (log out and back in to apply)."
fi

# 4. Verify the library landed and print the local.yaml value.
lib=$(find /opt -path "/opt/EposCmdLib_*/lib/x86_64/libEposCmd.so.*" \
    2>/dev/null | sort | tail -1)
[ -n "$lib" ] || {
    echo "error: installer ran but no libEposCmd.so under /opt -- see the" >&2
    echo "manual steps in docs/hw_diagnostics/maxon-actuation.md." >&2
    exit 1
}
echo
echo "EPOS Command Library installed. Point local.yaml at it:"
echo "  maxon:"
echo "    epos_library_path: $lib"
