# Zigard predict demo (F17 + F18 + F19) Implementation Plan

**Spec:** docs/superpowers/specs/2026-12-02-zigard-predict-demo-design.md

Single task, `src/zigard/predict.py` + `scripts/calibrate.py` + `scripts/predict.py`, tests in `tests/test_predict.py`:
- `split_windows(wav, sr=16000, seconds=4.0, min_seconds=1.0) -> list[Window]` (start_s, end_s, samples[64000])
- `calibrate(real_scores) -> dict` (`cloned_threshold` = q99, `unsure_threshold` = q90, `n_real`)
- `verdict(score, cal) -> "likely cloned" | "unsure" | "likely real"`
- `Predictor(detector, calibration)`, `Predictor.from_run(run_dir)`, `__call__(path) -> Prediction`
  (`score`, `percent`, `verdict`, `windows: list[(start_s, end_s, score)]`); `zigard.predict(path, run_dir=...)`.
- `scripts/calibrate.py --run <dir>`: val reals from `<dir>/scores.csv` -> `<dir>/calibration.json`.
Tests first: window cut/tile/drop, quantiles, band edges, predictor max-over-windows with a tiny encoder.
