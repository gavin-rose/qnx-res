#!/usr/bin/env bash
# Download one GRABMyo participant's recordings (3 days x 17 gestures x 7 trials, WFDB) from PhysioNet.
#   scripts/fetch_grabmyo.sh 14 [dest]          default dest: datasets/grabmyo
# GRABMyo: Jiang et al., PhysioNet v1.1.0, CC BY 4.0 - https://physionet.org/content/grabmyo/1.1.0/
set -euo pipefail
P="${1:?participant number}"
DEST="${2:-datasets/grabmyo}"
URL="https://physionet.org/files/grabmyo/1.1.0"
n=0
for s in 1 2 3; do
  dir="$DEST/Session$s/session${s}_participant$P"
  mkdir -p "$dir"
  for g in $(seq 1 17); do
    for t in $(seq 1 7); do
      for ext in hea dat; do
        f="session${s}_participant${P}_gesture${g}_trial${t}.$ext"
        [ -s "$dir/$f" ] || curl -sfL --retry 3 -o "$dir/$f" "$URL/Session$s/session${s}_participant$P/$f"
        n=$((n + 1))
      done
    done
  done
  echo "day $s done"
done
echo "$n files in $DEST (participant $P)"
