#!/usr/bin/env bash
# Copy the selected DIS and ROI ART checkpoints for read access by all users.
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
art_session="$repo_root/results/pinball_specialization/art_training/session_20261025T2358Z"

for art_case in dis roi; do
  art_src=$(python3 -c \
    'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint"])' \
    "$art_session/$art_case/validation_results.json")
  test -d "$art_src"
  art_dst="/shared/art-of-piv/$art_case/checkpoints/${art_src##*/}"
  sudo install -d -m 0755 "$art_dst"
  sudo cp -a "$art_src/." "$art_dst/"
  sudo chmod -R a+rX "$art_dst"
  printf 'Copied %s checkpoint to %s\n' "$art_case" "$art_dst"
done

sudo chmod a+rx /shared /shared/art-of-piv \
  /shared/art-of-piv/{dis,roi} /shared/art-of-piv/{dis,roi}/checkpoints
