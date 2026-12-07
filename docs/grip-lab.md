# Grip Lab demo (QNX)

A prosthetic-control demo on QNX 8.0. Recorded forearm EMG from GRABMyo participant 14
(CC BY 4.0) is decoded live by two decoders side by side:

- **LDA** on time-domain features, the clinical standard. It runs in the client.
- **A 1000-unit reservoir** hosted in resvd.

The settings are the locked GRABMyo choices. For the study results, see
`docs/emg-summary.md`.

## Run it

1. `scripts/qnx.sh bash scripts/make-image.sh`, then `scripts/run-qemu.sh`.
2. Open http://localhost:8080.

The demo starts at boot and is ready about 20 s after resvd. If the trained
model is missing from `image/models/`, the first boot trains instead, which
takes about 5 minutes.

## What you can do

For the intended order of steps, and why to play at least 20 grips after
Calibrate, see "Try it" in the README.


- **Fire a grip.** This plays a held-out recording of that grip (repetitions
  2–7 of the chosen day) through both decoders in real time, one decision
  every 49 ms.
- **Random sequence.** Grips play back to back without resetting the
  reservoir, so switching lag counts.
- **Day 2 / Day 3.** The day-1 models meet a later day's recordings, and
  accuracy drops because the electrodes have shifted.
- **Calibrate.** One repetition of each grip, replayed at 8×, recalibrates
  both decoders.
  - The reservoir does a pooled closed-form refit inside resvd: about 2 s on
    QEMU's emulated CPU, about 0.13 s on the Mac.
  - LDA does a pooled refit.
- **Revert.** Goes back to the day-1 models.

## Checked numbers

Day 2, 100 random held-out repetitions (9,800 decisions):

| | LDA | Reservoir |
|---|---|---|
| Not recalibrated | 67.4% | 64.2% |
| Recalibrated | 79.3–81.5% | 83.5–85.8% |

`resv-grip --bench` on the Mac reproduces the offline Python result for this
participant: reservoir 81.5% and LDA 77.7% recalibrated, averaged over
days 2 and 3.

## Teach & reject

A second pair of decoders (model `grip-p14-open`, resvd instance "grip reservoir (open
set)") is trained on day 1 without three grips: Thumb extension, Wrist extension and
Forearm pronation. The page switches between the two pairs. Settings follow the Hyser and
GRABMyo studies (`explore/README.md`); nothing was tuned for the demo.

- **Calibrate** uses one repetition of each known grip. Each collected reservoir row
  carries the pooled-recalibration weight.
- **Teach** collects the first 4 s (77 decisions) of the grip's repetition 1 on that day.
  The reservoir state is reset first: in the Hyser study, carry-over from the previous
  movement cost about 10 points with short holds. The taught rows are weighted so the grip
  counts as much as a known grip (its day-1 rows plus its calibration rows). Then comes a
  pooled closed-form refit in resvd. LDA adds the same rows with the same weight.
- **Holding still.** Each decision gets the distance to the nearest and second-nearest
  known grip.
  - Reservoir: Mahalanobis distance in readout-output space, with class means and the
    pooled output covariance computed by resvd from its running sums (`OUTSTATS`).
  - LDA: its own shrunk covariance.
  - The decoder holds still when the ratio d1 / d2 exceeds the cut-off fixed in the threshold
    study (reservoir 0.746, LDA 0.962).

**Participant 14** (`resv-grip --bench-open`; movement decisions of repetitions 2–7):

| | Day 2: LDA | Day 2: Reservoir | Day 3: LDA | Day 3: Reservoir |
|---|---|---|---|---|
| Known grips, recalibrated | 77.6% | 82.6% | 76.0% | 77.4% |
| Untaught vs known, AUROC | 0.768 | 0.940 | 0.730 | 0.862 |
| Fires on untaught grips (fixed cut-off) | 51.4% | 48.5% | 45.2% | 31.1% |
| Known decisions accepted (fixed cut-off) | 80.6% | 87.8% | 75.3% | 85.5% |
| Taught grips, after teaching all three | 87.2% | 87.5% | 77.2% | 89.4% |
| Refit per taught grip (Mac / QEMU) | 4 ms / 0.26 s | 0.1 s / 1.7 s | | |

**Choosing the untaught grips.** The first draw, fixed in advance (numpy
`default_rng(2026)`: Lateral prehension, Thumb-little opposition, Wrist flexion), turned out
to be unrepresentative for this participant. On day 2 the reservoir's AUROC was 0.643 against
LDA's 0.766, and taught grips reached 54.7% vs 46.6%. Thirty seeded draws (`default_rng(1..30)`)
were then run with `--bench-open --untaught=...`. The demo uses the draw closest to the median
of the 30. The criterion was the reservoir-minus-LDA differences in AUROC and taught-grip
accuracy on days 2 and 3, each scaled by its spread across draws, and it was fixed before
looking. That draw was seed 7. Across the 30 draws:

| | Day 2: LDA | Day 2: Reservoir | Day 3: LDA | Day 3: Reservoir |
|---|---|---|---|---|
| Untaught vs known, AUROC | 0.658 | 0.835 (better in 25/30) | 0.660 | 0.818 (30/30) |
| Fires on untaught grips | 63.4% | 59.4% | 60.2% | 55.4% |
| Taught grips | 75.8% | 79.1% (23/30) | 65.0% | 71.6% (22/30) |
| Known grips, recalibrated | 80.3% | 85.0% (30/30) | 79.4% | 81.8% (30/30) |

The AUROC gap is large, but at the fixed cut-offs both decoders still fire on most untaught
movement. As in the study, this is a separability result, not yet a safe reject option.

## Pieces

**`grip/resv_grip.c`.** Pack loading, causal filtering, frame and TD
features, LDA, streaming, and the `--bench`, `--bench-open`, `--demo` and `--retrain` modes.
`--untaught=a,b,c` picks other untaught grips (it retrains the open-set model). `--script=cmd;cmd;quit` queues
dashboard commands at start, so the demo can be tested on the Mac without resvd.

**resvd additions:**

- `RESV_PERS_KEEP_BASE` and `RESV_PERS_POOL`: training statistics and the
  pooled refit.
- The `RESV_MSG_INBOX` command queue, with `POST /api/inbox`.
- `RESV_MSG_SAVE` / `RESV_MSG_LOAD`: a model store (`resvd -s dir`; models are
  checked against the instance configuration when loaded).
- `RESV_PERS_LEARN_ON` with a value: the weight of each collected sample.
- `RESV_MSG_OUTSTATS`: class output means and pooled output covariance of the installed
  readout, from the running sums (checked against a direct recomputation on the day-1 rows:
  `RESV_CHECK=1 resv-grip --bench-open`, max difference about 1e-15).

**Data and models:**

- `scripts/fetch_grabmyo.sh 14` downloads the recordings and `scripts/make_emg_pack.py` builds `datasets/emg-grip-p14.bin` (raw int16 at
  0.5 µV, with the filter coefficients).
- `image/models/grip-p14.model` and `grip-p14-open.model` were trained on the QNX target.

**Dashboard.** A single page in `web/` (`index.html`, `app.js`, `style.css`).

- A status bar shows the current state: training, ready, playing (grip and
  repetition), calibrating (step N of 17) or refitting, plus the number of
  queued commands.
- The two decoder panels and the muscle trace sit beside the controls.

**Image contents.** The image ships only `resvd`, `resv-grip`, `resvctl`,
`test_engine`, the participant pack and its two models.

**Commands while busy.** Commands that arrive while the demo is busy queue in
order. Stop interrupts what is playing and clears the queue.

**A note on latency.** The screen shows about 9 ms per reservoir decision (two
messages plus five state updates on an emulated CPU) and about 20 µs for the
LDA classifier step. Both are well inside the 49 ms decision period.
