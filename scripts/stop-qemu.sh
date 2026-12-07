#!/usr/bin/env bash
# Stop the QEMU started by scripts/run-qemu.sh: asks QEMU to quit through its monitor socket,
# then falls back to the pid file, then to any qemu-system-x86_64 process.
set -uo pipefail
cd "$(dirname "$0")/../targets/${ARCH:-x86_64}" 2>/dev/null || true
running() { pgrep -f qemu-system-x86_64 >/dev/null; }
running || { echo "QEMU is not running"; rm -f qemu.pid qemu-monitor.sock; exit 0; }
[ -S qemu-monitor.sock ] && echo quit | nc -U qemu-monitor.sock >/dev/null 2>&1
for _ in 1 2 3 4 5; do running || break; sleep 1; done
if running; then
  pid=$(cat qemu.pid 2>/dev/null || true)
  if [ -n "$pid" ]; then kill "$pid" 2>/dev/null; else pkill -f qemu-system-x86_64; fi
  for _ in 1 2 3 4 5; do running || break; sleep 1; done
fi
running && pkill -9 -f qemu-system-x86_64
sleep 0.5
rm -f qemu.pid qemu-monitor.sock
running && { echo "QEMU is still running" >&2; exit 1; } || echo "QEMU stopped"
