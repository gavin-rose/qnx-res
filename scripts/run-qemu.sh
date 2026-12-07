#!/usr/bin/env bash
# Boot the Grip Lab image on the macOS host. Dashboard: http://localhost:8080
# ssh: ssh -p 2223 qnxuser@localhost (password qnx).
# Quit: Ctrl-A then X in this window (release Ctrl before X), or scripts/stop-qemu.sh from any terminal.
set -euo pipefail
cd "$(dirname "$0")/../targets/${ARCH:-x86_64}"
[ -f output/ifs.bin ] || { echo "no image; run scripts/qnx.sh bash scripts/make-image.sh" >&2; exit 1; }
echo "QNX booting. Dashboard: http://localhost:${HTTP_PORT:-8080}   Quit: Ctrl-A, release, then X  (or scripts/stop-qemu.sh)"
exec qemu-system-x86_64 \
  -smp "${CPUS:-4}" -cpu max -m "${RAM:-1024}" \
  -drive file=output/disk-qemu.vmdk,if=ide,id=drv0 \
  -kernel output/ifs.bin \
  -netdev user,id=net0,hostfwd=tcp:127.0.0.1:"${SSH_PORT:-2223}"-:22,hostfwd=tcp:127.0.0.1:"${HTTP_PORT:-8080}"-:8080 \
  -device virtio-net-pci,netdev=net0 \
  -object rng-random,filename=/dev/urandom,id=rng0 -device virtio-rng-pci,rng=rng0 \
  -pidfile qemu.pid -monitor unix:qemu-monitor.sock,server,nowait \
  -nographic -serial mon:stdio
