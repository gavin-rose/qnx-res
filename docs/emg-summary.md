# EMG gesture decoding: reservoir vs the clinical standard

Plots were made from the study logs. The full protocols and logs are kept in the local research archive.

## GRABMyo: win
![GRABMyo](img/emg-grabmyo.png)

- 33 able-bodied people; the decoder is tested on a new day after an 85 s
  recalibration.
- Reservoir 81.3% vs LDA-TD 78.3%: +2.9 points, better for 25 of 33,
  p = 7e-5.
- It also leads on the same day (+3.3) and without recalibration (+1.8).
- Without the reservoir, the same inputs reach about 53%.

## Ninapro DB3: win
![DB3](img/emg-db3.png)

- 11 transradial amputees, 41 classes.
- At a usable rest setting (false movement capped at 10%), the reservoir
  decodes 42.4% of movement moments correctly against 25.6% for LDA-TD:
  +16.8 points, better for all 11, p = 0.001.
- It survived a shuffle test, a rest breakdown and a matched comparison.
- Accuracy over 41 classes is low for every model.

## TMR: within a session, win; across surgery, tie
![TMR](img/emg-tmr.png)

- 6 transradial amputees.
- Within one session the reservoir is +5.1 points for all 6.
- Recalibrating a pre-surgery model on post-surgery data with one
  repetition per gesture is a tie (+1.2, 4 of 6). After the surgery, every
  model is essentially relearning.
- With 1, 2 or 3 post-surgery calibration repetitions
  (`img/emg-tmr-calib.png`), the reservoir's edge grows from −1.2 to +1.3 to
  +1.9 points. That is still under the +2 bar and not significant with 6
  people.

## DELTA: the reservoir is better for all 7 once the electrodes are re-referenced
![DELTA](img/emg-delta.png)

- 7 people over about 4 months, 64 dry electrodes, updated daily.
- With common-average referencing for every model:
  - reservoir errors 1.29% vs 2.28% for the best LDA, 43% fewer;
  - better for all 7 participants against every model (p = 0.016);
  - P07 (limb difference) 96.6 vs 93.7.
- The pre-set +2 point bar is not met (+0.98), because everything is near
  the ceiling.
- Without re-referencing the reservoir only tied (`img/emg-delta-original.png`).
