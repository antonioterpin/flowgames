#!/usr/bin/env bash
# install-afc-dashboard.sh
#
# Provision an unprivileged user (default: afc) with a SELF-CONTAINED, READ-ONLY
# copy of THIS FlowGames checkout plus a launcher that runs the hardware
# dashboard on port 4321 -- so a guest can RUN the rig while only the repo owner
# can MODIFY anything.
#
# WHAT IT SETS UP
#   /home/<user>/flowgames          copy of this repo (NO .git -> no repo/remote
#                                   access), owned by the repo owner; the guest
#                                   gets read+execute only (cannot modify)
#   /home/<user>/flowgames/.venv    bundled Python 3.11 + all deps, built with
#     + .uv-python                  --link-mode=copy so it is fully self-contained
#                                   and survives reboots and uv-cache cleaning
#   /home/<user>/run-dashboard.sh   immutable launcher (chattr +i), default
#                                   port 4321
#   groups dialout, plugdev         serial access (torque / maxon / apisqueen /
#                                   laser)
#
# The dashboard uses the repo's own config (every node enabled): it is DYNAMIC,
# so hardware that is not detected at startup is simply hidden in the web UI.
#
# PREREQUISITES (do these ONCE, as an admin, BEFORE running this script)
#   1. Create the guest user -- example for 'afc' with a throwaway password:
#          sudo useradd -m -s /bin/bash afc
#          echo 'afc:afc' | sudo chpasswd
#      Use a stronger password on any networked machine. The user's home must be
#      its own (the script keeps it 0700; it only grants temporary search access
#      during the build).
#   2. The repo OWNER (whose checkout this is) must have `uv` at ~/.local/bin/uv
#      and ideally a working .venv for this repo already -- the build runs as the
#      owner and reuses the owner's uv cache, so it does not re-download ~2 GB of
#      wheels (incl. the flow-gym-suite git dependency).
#   3. Run THIS script from inside the repo, as root, optionally naming the user:
#          sudo bash scripts/afc-dashboard/install-afc-dashboard.sh [username]
#      username defaults to 'afc'; OWNER defaults to $SUDO_USER (override with
#      OWNER=<login> in the environment).
#
# RE-RUN to update: each run OVERRIDES any existing installation. The guest's
# .venv/.uv-python are always removed and rebuilt from scratch, so a re-run
# yields a clean, fully-overridden install (no stale deps or Python survive).
#
# NOTES
#   * The dashboard binds 0.0.0.0 and is reached over Tailscale:
#       http://<host-tailscale-ip>:4321
#     The launcher supplies a per-run token guarding the motor-command
#     routes (the served page embeds it, so the browser UI just works).
#   * myactuator uses Kvaser CAN. dialout/plugdev may not cover the CAN device
#     node -- verify on the first hardware run and add a udev rule if needed.
set -euo pipefail

AFC="${1:-afc}"
OWNER="${OWNER:-${SUDO_USER:-$(logname 2>/dev/null || echo root)}}"
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
SRC="$(cd "$SCRIPT_DIR/../.." && pwd)"     # repo root = this checkout
STAGE="$SCRIPT_DIR"                         # companion files live beside this script
DST="/home/$AFC/flowgames"
UV="/home/$OWNER/.local/bin/uv"

[ "$(id -u)" -eq 0 ] || { echo "Run as root:  sudo bash $0 [username]" >&2; exit 1; }
id "$AFC"   >/dev/null 2>&1 || { echo "user '$AFC' does not exist -- see PREREQUISITES in this script" >&2; exit 1; }
id "$OWNER" >/dev/null 2>&1 || { echo "owner '$OWNER' does not exist (set OWNER=<login>)" >&2; exit 1; }
[ -x "$UV" ] || { echo "uv not found at $UV (owner=$OWNER)" >&2; exit 1; }
[ -f "$STAGE/run-dashboard.sh" ] || {
  echo "companion files missing in $STAGE" >&2; exit 1; }

echo "[1/6] Copy repo -> $DST  (excluding .git, venvs, caches, outputs; guest venv rebuilt clean at step 3)..."
mkdir -p "$DST"
rsync -a --delete \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude '.uv-python/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '.mypy_cache/' \
  --exclude 'htmlcov/' \
  --exclude '.coverage' \
  --exclude 'uvtmp/' \
  --exclude 'node_modules/' \
  --exclude '.claude/' \
  --exclude 'results/' \
  --exclude 'wandb/' \
  --exclude '*.log' \
  "$SRC"/ "$DST"/

echo "[2/6] Own the copy as $OWNER (writable now, locked down at step 4)..."
# Override any existing installation: drop the guest's venv + bundled Python
# BEFORE the chown. rsync excludes these dirs (above), so a re-run's stale
# copies survive here; removing them first means the recursive chown does not
# walk ~GB of doomed files that step 3 rebuilds from scratch. Safe to run as
# root regardless of the current ownership of those dirs.
echo "  removing existing $DST/.venv and $DST/.uv-python (clean override)"
rm -rf "$DST/.venv" "$DST/.uv-python"
chown -R "$OWNER:$OWNER" "$DST"

echo "[3/6] Override + rebuild self-contained Python 3.11 + venv (clean, copy mode)..."
# The guest home is 0700, so $OWNER cannot traverse into it to build inside the
# copy. Grant temporary SEARCH only (o+x -> traverse, not list) and restore on
# exit -- even if the build fails. The guest keeps full control of its own home;
# contents stay unreadable to others (no o+r).
AFC_HOME="/home/$AFC"
AFC_HOME_MODE="$(stat -c '%a' "$AFC_HOME")"
restore_afc_home() { chmod "$AFC_HOME_MODE" "$AFC_HOME"; }
trap restore_afc_home EXIT
chmod o+x "$AFC_HOME"
mkdir -p "/home/$OWNER/uvtmp"
runuser -u "$OWNER" -- env \
    HOME="/home/$OWNER" \
    XDG_CACHE_HOME="/home/$OWNER/.cache" \
    UV_PYTHON_INSTALL_DIR="$DST/.uv-python" \
    TMPDIR="/home/$OWNER/uvtmp" \
    bash -c '
      set -e
      UV="'"$UV"'"; DST="'"$DST"'"
      "$UV" python install 3.11
      PYBIN="$(ls -d "$DST"/.uv-python/cpython-3.11*/bin/python3.11 | head -n1)"
      cd "$DST"
      "$UV" venv --python "$PYBIN" --link-mode=copy
      "$UV" sync --extra dev --frozen --link-mode=copy
    '

echo "[4/6] Lock down: owner read/write, guest (everyone else) read+execute only..."
chmod -R u+rwX,go=rX "$DST"

echo "[5/6] Install immutable launcher in the guest home..."
chattr -i "/home/$AFC/run-dashboard.sh" 2>/dev/null || true
install -o root -g root -m 0755 "$STAGE/run-dashboard.sh" "/home/$AFC/run-dashboard.sh"
chattr +i "/home/$AFC/run-dashboard.sh" 2>/dev/null \
  || echo "  (note: chattr +i unsupported on this fs; launcher is not immutable)"

echo "[6/6] Grant hardware-access groups (serial USB: torque/maxon/apisqueen/laser)..."
usermod -aG dialout,plugdev "$AFC"

HOST_IP="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
[ -n "$HOST_IP" ] || HOST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -n "$HOST_IP" ] || HOST_IP="localhost"

cat <<EOF

DONE.
  * Copy:     $DST            (read-only to $AFC, owned by $OWNER)
  * Launcher: /home/$AFC/run-dashboard.sh   (immutable)
  * Python:   $DST/.uv-python  +  $DST/.venv   (self-contained, persists reboots)

Next:
  1) $AFC must log out and back in once (so the dialout/plugdev groups apply).
  2) As $AFC:   ~/run-dashboard.sh      then open http://$HOST_IP:4321
EOF
