# Grip Lab

Prosthetic grip decoding on QNX 8.0: the clinical-standard decoder and a reservoir
computer, side by side, on recorded forearm muscle signals.

Pattern-recognition prosthetic hands get worse from one day to the next, because the
electrodes never sit in exactly the same place twice. Users recalibrate, and the hand
still makes mistakes. Grip Lab replays real recordings of a person's forearm EMG
(muscle) signals through two decoders:

- **LDA on time-domain features**: linear discriminant analysis, the standard method
  in clinical pattern-recognition control.
- **A 1000-unit reservoir**: an echo state network hosted by a QNX service. Only its
  linear readout is trained, so recalibrating on the device is a single closed-form
  solve.

You can fire any of 17 grips, move to a later recording day, recalibrate both decoders
with one repetition of each grip, and watch both decide every 49 ms. In the second mode,
three grips are left out: both decoders should hold still when they see them, and you can
teach each one from a single 4 s hold.

```
 browser ──HTTP / server-sent events──▶ resvd ◀──MsgSend── resv-grip (demo client: features, LDA, streaming)
                                          │
                                          └── libresv (reservoir engine), model store
```

**Video:** https://youtu.be/iuR0B5oHzgQ

> Research software, not a medical device. It is not validated for clinical use.

## Results

The settings were fixed before the test data was scored. Details are in
[docs/emg-summary.md](docs/emg-summary.md).

| Dataset | Who | Reservoir | LDA (clinical standard) |
|---|---|---|---|
| GRABMyo, new day after recalibration | 33 held-out able-bodied people | **81.3%** | 78.3% (reservoir better for 25 of 33, p = 7·10⁻⁵) |
| Ninapro DB3, with the "hand stays still at rest" setting | 11 transradial amputees | **42.4%** of movements | 25.6% (better for 11 of 11) |
| DELTA, 4 months of daily use, re-referenced electrodes | 7 people, one with a limb difference | **1.3% errors** | 2.3% errors (better for 7 of 7) |
| TMR, across nerve-transfer surgery | 6 transradial amputees | tie | tie |

**Holding still for movements it wasn't trained on.** A hand that fires a grip on
everyday movement is dangerous. Both decoders were scored on telling trained gestures
apart from untrained ones (AUROC: 0.5 is chance, 1.0 is perfect):

| Dataset | Who | Reservoir | LDA |
|---|---|---|---|
| GRABMyo, untrained gestures on a new day | 33 held-out people | **0.789** | 0.652 (reservoir better for 33 of 33, p = 2·10⁻¹⁰) |
| Hyser, free finger movement, 16 electrodes | 14 people | **0.946** | 0.858 (better for 14 of 14) |
| TMR, untrained movements | 6 amputees | **0.842** | 0.748 (better for 6 of 6) |
| Ninapro DB3, untrained movements | 11 amputees | 0.562 | 0.515 (about even) |

Neither decoder is a safe "do nothing" detector yet: at practical cut-offs, both still
fire on a large share of untrained movements. The full study, including the controls
that tie the gains to the reservoir's dynamics, is in the preprint: *When does
reservoir computing help myoelectric control? Sparse-electrode, cross-day gesture decoding
and rejection of untrained movement* (Zenodo, [doi:10.5281/zenodo.24958043](https://doi.org/10.5281/zenodo.24958043)).

## Run it (QEMU)

**Requirements:**

- QNX SDP 8.0. It is free for non-commercial use through
  [QNX Everywhere](https://qnx.software/en/developers/get-started/qnx-everywhere).
- Docker. The build runs the SDP inside a container; see `scripts/qnx.sh`.
- `qemu-system-x86_64`.
- Python 3 with numpy and scipy, to build the data pack.

**Steps:**

```sh
scripts/fetch_grabmyo.sh 14                     # participant 14 from PhysioNet (about 120 MB)
python3 scripts/make_emg_pack.py 14             # datasets/emg-grip-p14.bin
scripts/qnx.sh bash scripts/make-image.sh       # cross-build with qcc and make the QEMU image (mkqnximage)
scripts/run-qemu.sh                             # boot QNX 8.0 (x86_64) in QEMU
```

Then open http://localhost:8080. The demo starts at boot and is ready about 20 s after
resvd. If `image/models/grip-p14.model` is missing, the first boot trains the reservoir
instead, which takes about 5 minutes under emulation, and saves the model in resvd's
store.

You can build on the host without QNX: `make` builds the engine, `resv-grip` (with an
in-process backend) and the self-test. Then run
`build/host/bin/resv-grip --bench` from the repository root to reproduce the accuracy figures for
participant 14. The host build loads the trained models from `image/models` (set `RESV_STORE`
to use another folder). `--retrain` trains from scratch and overwrites them.

## Try it

The order matters. The reservoir's advantage is in recalibrating on a new day, so on
day 1 models it is not expected to win.

1. **Wait for "Ready"** in the status bar.
2. **Press Day 2.** Both decoders now meet recordings from a later day, after the
   electrodes have shifted.
3. **Optional: fire a few grips.** Both decoders make errors, and LDA is usually a
   little ahead (day 2: LDA 64.7%, reservoir 60.2%).
4. **Press Calibrate.** One repetition of each grip plays at 8× speed, and then both
   decoders refit. The scores reset at this point.
5. **Play at least 20 grips**, for example by pressing *Play 10 random grips* twice.
   That takes about 2 minutes. Every grip played is a held-out repetition that neither
   decoder was trained or calibrated on. The page counts the grips toward 20.
6. **Compare.** Over all held-out repetitions, the recalibrated reservoir scores 84.2%
   and LDA 79.6% on day 2. On day 3 it is 78.8% vs 75.8%.
7. **Optional:** press **Day 3** and repeat from step 4. **Revert to day-1 models**
   undoes the recalibration.

**Why 20 grips.** A single grip can favor either decoder, so a short run is mostly
noise. `scripts/grips_needed.py` simulates viewers playing random grips after
Calibrate, the same way the demo picks them. After 20 grips the reservoir is ahead in
98.7% of simulated runs on day 2 and 96.5% on day 3. After 10 grips it is 92–94%.

To reproduce:

```sh
build/host/bin/resv-grip --bench --trials=build/grip-trials.csv
python3 scripts/grips_needed.py build/grip-trials.csv
```

These numbers are for the demo participant (14) only. The result across all 33 people
is in the table above.

### Teach & reject

Switch **Decoders know** to **Teach & reject**. A second pair of decoders was trained on day 1
without three grips (Thumb extension, Wrist extension, Forearm pronation; dashed on the page).
Both decoders now hold still when the nearest known grip is not clearly nearer than the second
nearest, using a cut-off fixed in an earlier study.

1. Pick **Day 2** and press **Calibrate**. Only the known grips are played.
2. **Fire an untaught grip.** A decoder that picks some known grip is wrong; holding still is
   right. Each decoder card counts how often it fired on untaught grips.
3. **Teach it.** One 4 s hold of that grip from the day's calibration repetition, with the
   reservoir started from a fresh state, then a closed-form refit (about 2 s under QEMU).
4. **Fire it again.** It is now a known grip and counts toward the scores.

For participant 14 (`build/host/bin/resv-grip --bench-open`), the reservoir separates untaught
grips from known ones much better than LDA (AUROC 0.940 vs 0.768 on day 2, 0.862 vs 0.730 on day 3).
At the fixed cut-offs, it fires on untaught grips in 49% of decisions on day 2 (LDA 51%) and 31% on
day 3 (LDA 45%). Taught grips are then recognized in 87.5% vs 87.2% of decisions on day 2 and
89.4% vs 77.2% on day 3. Neither decoder is a safe "do nothing" detector yet: both still fire on
untaught grips much of the time.

**How the three grips were chosen.** A first draw fixed in advance turned out to be unrepresentative
for this participant. So 30 seeded draws of three grips were run, and the demo uses the draw closest
to the median of all 30 (reservoir minus LDA, in rejection AUROC and taught-grip accuracy, days 2
and 3). That draw was picked by this rule, not by its result. Over the 30 draws, the reservoir's
AUROC was 0.835 vs 0.658 on day 2 (better in 25 of 30) and 0.818 vs 0.660 on day 3 (30 of 30). Taught
grips were recognized in 79.1% vs 75.8% (day 2) and 71.6% vs 65.0% (day 3) of decisions. Details are
in [docs/grip-lab.md](docs/grip-lab.md).

## Where QNX is used

| File | What it does |
|---|---|
| `runtime/src/resvd.c` | `name_attach("resv")` service; a `MsgReceive` loop serving typed messages (create, train, run, personalise, save, load, inbox). QNX runs each request at the sender's priority; the RUN handler records the priority it actually ran at (`srv_prio`) next to the sender's (`cli_prio`, from `_msg_info`), and the page shows it. |
| `runtime/src/client_qnx.c` | Client library over `name_open` / `MsgSendv` with iovecs. |
| `runtime/src/instance.c` | Hosted instances: pooled recalibration with per-sample weights (used to teach grips), output statistics for the rejection score (`OUTSTATS`), model store, command inbox, latency statistics. |
| `runtime/src/http.c` | Dashboard and server-sent events served from the target. |
| `grip/resv_grip.c` | The demo client: causal filtering, features, LDA, real-time streaming through resvd. `set_realtime()` puts the decoding loop at `SCHED_FIFO` priority 30 (`--prio`), above the dashboard threads (priority 8). |
| `scripts/make-image.sh`, `image/snippets/` | Image build with `mkqnximage`, and the boot sequence (self-test, resvd, demo). |
| `docs/protocol.md` | The resvd message protocol. |

## Layout

`engine/` (reservoir engine), `runtime/` (resvd, client library, resvctl), `grip/`
(demo client), `web/` (page), `signals/` and `tests/` (engine self-test), `image/` (QNX
image config and trained model), `scripts/` (build, run and data), `docs/`.

## Data

GRABMyo: N. Jiang et al., *Large-Sample and Multiday Surface Electromyogram Recordings
of Hand Gestures*, PhysioNet v1.1.0, licensed CC BY 4.0. Only participant 14's
recordings are used in the demo. The comparison datasets (Ninapro DB3, TMR, DELTA)
are cited in the results and are not redistributed.

## License

Apache-2.0, see [LICENSE](LICENSE). The GRABMyo data used by the demo is CC BY 4.0 (see Data above).

## AI assistance
Claude (Anthropic) helped write the documentation for this project.
