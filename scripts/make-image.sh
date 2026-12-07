#!/usr/bin/env bash
# Cross-build the Grip Lab image (resvd + resv-grip) for QEMU. Runs in the container:
#   scripts/qnx.sh bash scripts/make-image.sh
set -euo pipefail
ARCH="${ARCH:-x86_64}"
WORK="${WORK:-/work}"
TARGET_DIR="$WORK/targets/$ARCH"
BUILD="$WORK/build/qnx-$ARCH"

make -C "$WORK" qnx QNX_ARCH="$ARCH"

STAGE="$TARGET_DIR/local/stage"
rm -rf "$STAGE"
mkdir -p "$STAGE/bin" "$STAGE/web" "$STAGE/datasets" "$STAGE/models"
# Grip Lab only: the runtime, the demo client, the operator tool and the engine self-test.
# (Other demos, benchmarks and datasets stay in the repo and are not shipped.)
for b in resvd resv-grip resvctl; do cp "$BUILD/bin/$b" "$STAGE/bin/"; done
cp "$BUILD/test_engine" "$STAGE/bin/"
cp -R "$WORK/web/." "$STAGE/web/"
# the participant pack (raw EMG, GRABMyo, CC BY 4.0) and its trained model (see image/models/README)
cp "$WORK"/datasets/emg-grip-*.bin "$STAGE/datasets/"
if ls "$WORK"/image/models/*.model >/dev/null 2>&1; then cp "$WORK"/image/models/*.model "$STAGE/models/"; fi
tar -C "$STAGE" -czf "$TARGET_DIR/local/resv.tgz" .

mkdir -p "$TARGET_DIR/local/snippets"
cp "$WORK"/image/snippets/*.custom "$TARGET_DIR/local/snippets/"

cd "$TARGET_DIR"
mkqnximage --type=qemu --arch="$ARCH" --hostname=reslab --users=qnxuser/qnx \
  --ssh-ident=none --ip=dhcp --ram="${RAM:-1024}" --data-size=${DATA_MB:-1024} \
  --force --noprompt --build
echo "Image built in: $TARGET_DIR/output"
