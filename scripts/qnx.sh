#!/usr/bin/env bash
# Run a command inside the QNX SDP 8.0 toolchain container with the SDP env loaded.
#   scripts/qnx.sh make qnx
set -euo pipefail
cd "$(dirname "$0")/.."
docker info >/dev/null 2>&1 || { echo "Docker is not running (open -a Docker)" >&2; exit 1; }
exec docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work \
  -e ARCH="${ARCH:-x86_64}" "${QNX_IMAGE:-elixir-qnx-toolchain}" \
  bash -c 'source /opt/qnx800/qnxsdp-env.sh >/dev/null && "$@"' _ "$@"
