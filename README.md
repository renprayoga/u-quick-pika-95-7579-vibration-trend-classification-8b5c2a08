# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/renprayoga/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/renprayoga/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): classify an irregularly sampled vibration series (`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`) and estimate the onset of any change.

`main.py` (Python 3.13, standard library only) reads one JSON line per case from `MAKEFUN_INPUT_DIR` and writes `{"label": ..., "onset_time": ...}` to `MAKEFUN_OUTPUT_DIR`. It works in log space: it splits off low inactive floor readings, removes isolated glitches, applies the brief's insufficiency rules A/B/C, finds the change point with an O(n) step search plus a quadratic-hinge rise fit, and walks the onset back to the start of ramps and steps across gaps. Deterministic, no dependencies, ~0.35 s for 30,000 readings.

## How it works

- **Floor split:** the largest log-gap whose lower value is still floor-sized (< 0.22) separates inactive floor readings from active ones, so a genuine small step is never mistaken for floor.
- **Glitch removal:** a reading is dropped only when it deviates strongly from the medians on both sides, so the first reading of a real step is kept.
- **Change point:** prefix-sum step search (z-test + amplitude) plus a hinge fit; shape from segment levels and the post-segment slope (spike = peak then recovery, rise = level keeps climbing, step = stable plateau).
- **Onset:** quadratic hinge for rises (covers linear, accelerating, two-stage and slowing rises); walk-back to half the step for steps and spikes; midpoint of the bracketing gap for rule-C tails.
- **Rules A/B/C:** fewer than 15 active readings, active span under 14 days, or a 2–5 reading elevated tail observed under 7 days all yield `insufficient_data`.
