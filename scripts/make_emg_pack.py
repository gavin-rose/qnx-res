#!/usr/bin/env python3
"""
Pack one GRABMyo participant's raw forearm EMG for the Grip Lab demo.

    scripts/fetch_grabmyo.sh 14                       # downloads the participant's recordings
    uvx --with numpy --with scipy python scripts/make_emg_pack.py 14 [--root datasets/grabmyo]

GRABMyo: Jiang et al., PhysioNet v1.1.0, CC BY 4.0 (https://physionet.org/content/grabmyo/1.1.0/).

Writes datasets/emg-grip-p<N>.bin (little-endian):
  char magic[8] = "EMGPACK1"; int32 fs, nch, ndays, ngest, ntrials, nsamp, participant; float32 uv_per_lsb
  float64 sos[4][6] (20-450 Hz band-pass), float64 notch_b[3], notch_a[3]  (designed here, applied causally on device)
  char names[17][32]
  int16 data[ndays][ngest][ntrials][nsamp][nch]    raw (unfiltered) forearm channels F1-F16, in units of uv_per_lsb
"""
import argparse
import os
import struct

import numpy as np
from scipy import signal

FS, NS, NG, NT, NDAYS = 2048, 10240, 17, 7, 3
NAMES = ["Lateral prehension", "Thumb adduction", "Thumb-little opposition", "Thumb-index opposition", "Thumb-index extension",
         "Thumb-little extension", "Index-middle extension", "Little finger extension", "Index extension", "Thumb extension",
         "Wrist extension", "Wrist flexion", "Forearm supination", "Forearm pronation", "Hand open", "Hand close", "Rest"]


def read_trial(root, s, p, g, t):
    """one WFDB record (format 16) -> forearm channels F1..F16 in mV"""
    base = f"{root}/Session{s}/session{s}_participant{p}/session{s}_participant{p}_gesture{g}_trial{t}"
    hdr = open(base + ".hea").read().split("\n")
    n_sig, n_samp = int(hdr[0].split()[1]), int(hdr[0].split()[3])
    gains, bases, names = [], [], []
    for line in hdr[1:1 + n_sig]:
        f = line.split()
        gs = f[2]                                   # gain(baseline)/units
        gains.append(float(gs.split("(")[0]))
        bases.append(int(gs.split("(")[1].split(")")[0]) if "(" in gs else 0)
        names.append(f[-1])
    raw = np.fromfile(base + ".dat", dtype="<i2").reshape(n_samp, n_sig)
    idx = [names.index(f"F{k}") for k in range(1, 17)]
    return ((raw[:, idx].astype(np.float64) - np.array(bases)[idx]) / np.array(gains)[idx])[:NS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("participant", type=int)
    ap.add_argument("--root", default="datasets/grabmyo")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p = a.participant
    raw = np.zeros((NDAYS, NG, NT, NS, 16))
    for d in range(NDAYS):
        for g in range(NG):
            for t in range(NT):
                raw[d, g, t] = read_trial(a.root, d + 1, p, g + 1, t + 1)
    uv = 0.5
    while np.abs(raw).max() * 1000 / uv > 32000:
        uv *= 2
    q = np.round(raw * 1000 / uv)
    sos = signal.butter(4, [20, 450], btype="band", fs=FS, output="sos")
    nb, na = signal.iirnotch(60, 30, fs=FS)
    out = a.out or f"datasets/emg-grip-p{p}.bin"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.write(b"EMGPACK1")
        f.write(struct.pack("<7if", FS, 16, NDAYS, NG, NT, NS, p, uv))
        f.write(np.asarray(sos, "<f8").tobytes())
        f.write(np.asarray(nb, "<f8").tobytes())
        f.write(np.asarray(na, "<f8").tobytes())
        for n in NAMES:
            f.write(n.encode().ljust(32, b"\0")[:32])
        f.write(q.astype("<i2").tobytes())
    err = np.abs(q * uv / 1000 - raw).max() * 1000
    print(f"{out}: participant {p}, {uv} uV per step, max quantization error {err:.2f} uV")


if __name__ == "__main__":
    main()
