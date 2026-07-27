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
  echo "No Kvaser USB adapter found (vendor 0bfd) -- is it plugged in?" >&2
  exit 1
fi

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

echo "Done: $found adapter interface(s) checked, $rebound rebound."
echo "canlib should now see the channel(s); re-run your scan/dashboard."
