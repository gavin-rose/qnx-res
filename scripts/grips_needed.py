#!/usr/bin/env python3
"""
How many grips does a demo viewer need to play before the reservoir's lead is reliable?

    build/host/bin/resv-grip --bench --trials=build/grip-trials.csv
    python3 scripts/grips_needed.py build/grip-trials.csv

Simulates the dashboard's "Play 10 random grips" after Calibrate: each grip is drawn uniformly
from the 17, and each grip cycles through its held-out repetitions 2-7, as resv-grip --demo does.
For each number of grips it reports how often the reservoir's running accuracy is ahead of LDA's.
"""
import csv
import random
import sys
from collections import defaultdict

SIMS = 20000
GRIPS = [10, 20, 30, 40, 50, 60, 80, 100]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "build/grip-trials.csv"
    rows = list(csv.DictReader(open(path)))
    rng = random.Random(1)
    print(f"{path}: {len(rows)} held-out repetitions, {SIMS} simulated viewers per row\n")
    for cal in ("cal", "uncal"):
        print("after Calibrate" if cal == "cal" else "without calibration")
        print("  day  grips   reservoir ahead   ahead by >= 2 pts   median lead")
        for day in sorted({r["day"] for r in rows}):
            reps = defaultdict(dict)
            for r in rows:
                if r["day"] == day:
                    reps[int(r["grip"])][int(r["rep"])] = (int(r[f"lda_{cal}"]), int(r[f"esn_{cal}"]), int(r["decisions"]))
            grips = sorted(reps)
            for k in GRIPS:
                ahead = ahead2 = 0
                leads = []
                for _ in range(SIMS):
                    nxt = {g: 2 for g in grips}
                    l = e = n = 0
                    for _ in range(k):
                        g = rng.choice(grips)
                        a, b, d = reps[g][nxt[g]]
                        nxt[g] = nxt[g] + 1 if nxt[g] < 7 else 2
                        l += a; e += b; n += d
                    lead = 100.0 * (e - l) / n
                    leads.append(lead)
                    ahead += lead > 0
                    ahead2 += lead >= 2
                leads.sort()
                print(f"  {day:>3}  {k:>5}   {100 * ahead / SIMS:14.1f}%   {100 * ahead2 / SIMS:16.1f}%   {leads[SIMS // 2]:+9.1f} pts")
        print()


if __name__ == "__main__":
    main()
