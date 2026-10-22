#!/usr/bin/env bash
# Hand every Kvaser CAN adapter to Kvaser's linuxcan driver (mhydra) so canlib
# can use it.
#
# WHY: two driver stacks exist for Kvaser USB adapters and they conflict:
#   * kvaser_usb  -- in-kernel socketcan driver (ships with Linux)
#   * mhydra      -- Kvaser linuxcan driver (DKMS), the one canlib talks to
# Whichever loads first claims the adapter; after a reboot or replug the
# in-kernel one usually wins. canlib then reports ZERO channels even though
# the adapter is right there, and everything MyActuator (dashboard, CLI,
# experiments) sees an unreachable CAN bus. The flowgames myactuator driver
# detects this and points here.
#
#   sudo scripts/fix-kvaser-driver.sh            rebind now (one-shot)
#   sudo scripts/fix-kvaser-driver.sh --persist  rebind now AND blacklist
#                                                kvaser_usb so the fix
#                                                survives reboots/replugs
#
# With --persist the blacklist is written even when no adapter is plugged
# in (exit 0): a machine provisioned before the hardware arrives is
# covered from the very first plug-in. install-kvaser-driver.sh runs this
# with --persist as its final step.
set -euo pipefail

PERSIST=false
[ "${1:-}" = "--persist" ] && PERSIST=true

[ "$(id -u)" -eq 0 ] || {
  echo "Run as root:  sudo $0 [--persist]" >&2
  exit 1
}

# The linuxcan module must be loadable before we can bind anything to it.
modprobe mhydra 2>/dev/null || {
  echo "Cannot load the 'mhydra' kernel module -- is Kvaser linuxcan (DKMS)" >&2
  echo "installed for this kernel? (dkms status | grep linuxcan)" >&2
  exit 1
}

# Write the blacklist first: it must land even when no adapter is
# plugged in right now (e.g. a machine provisioned before the hardware
# arrives), so linuxcan wins from the very first plug-in.
if $PERSIST; then
  conf=/etc/modprobe.d/flowgames-kvaser.conf
  cat > "$conf" <<'CONF'
# Installed by flowgames scripts/fix-kvaser-driver.sh --persist
# Keep the in-kernel socketcan driver away from Kvaser USB adapters so
# Kvaser's linuxcan driver (mhydra, used by canlib) always claims them.
blacklist kvaser_usb
CONF
  echo "Wrote $conf (kvaser_usb blacklisted; mhydra wins from now on)."
fi

found=0
rebound=0
for dev in /sys/bus/usb/devices/*; do
  [ -f "$dev/idVendor" ] || continue
  [ "$(cat "$dev/idVendor")" = "0bfd" ] || continue
  for iface in "$dev"/*:*; do
    [ -d "$iface" ] || continue
    found=$((found + 1))
    name="$(basename "$iface")"
    driver=""
    [ -e "$iface/driver" ] && driver="$(basename "$(readlink -f "$iface/driver")")"
    case "$driver" in
      mhydra|leaf|usbcanII)
        echo "$name: already on linuxcan driver '$driver' -- nothing to do."
        ;;
      "")
        echo "$name: no driver bound; binding to mhydra..."
        echo "$name" > /sys/bus/usb/drivers/mhydra/bind
        rebound=$((rebound + 1))
        ;;
      *)
        echo "$name: bound to '$driver'; moving to mhydra..."
        echo "$name" > "/sys/bus/usb/drivers/$driver/unbind"
        echo "$name" > /sys/bus/usb/drivers/mhydra/bind
        rebound=$((rebound + 1))
        ;;
    esac
  done
done

if [ "$found" -eq 0 ]; then
  if $PERSIST; then
    echo "No Kvaser USB adapter present right now (vendor 0bfd); the"
    echo "blacklist applies from the next plug-in or reboot."
    exit 0
  fi
  echo "No Kvaser USB adapter found (vendor 0bfd) -- is it plugged in?" >&2
  exit 1
fi

echo "Done: $found adapter interface(s) checked, $rebound rebound."
echo "canlib should now see the channel(s); re-run your scan/dashboard."
