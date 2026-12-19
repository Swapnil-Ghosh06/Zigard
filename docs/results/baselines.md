# Trained-in-Domain Baselines & Score Fusion (`F30`–`F32`)

**Runs:** [LFCC-LCNN (`F30`)](../../runs/2026-12-17-lfcc-lcnn-v4) · [LFCC-LCNN bootstrap CIs](../../runs/2026-12-17-bootstrap-ci-lcnn) · [Full LOTO (`F30`)](../../runs/2026-12-17-v2-v4-loto-all/loto.csv) · [Fine-tuned AASIST (`F31`)](../../runs/2026-12-18-aasist-ft-v4) ([`val`](../../runs/2026-12-18-aasist-ft-v4-val)) · [Baselines bootstrap CIs](../../runs/2026-12-18-bootstrap-ci-baselines) · [Fusion equal (`F32`)](../../runs/2026-12-18-fusion-v2-aasist-equal) · [Fusion val (`F32`)](../../runs/2026-12-18-fusion-v2-aasist-val) · [Fusion bootstrap CIs](../../runs/2026-12-18-bootstrap-ci-fusion)  
**Related reports:** [f21-results.md](f21-results.md) · [benchmark-external.md](benchmark-external.md) · **Model card:** [model-card.md](../model-card.md)

---

## Summary

- **Dataset & scope (`data/manifests/hindi_v4.csv`):** All models train on the exact same clips, onset/random 4 s crops, and three presets (`clean`, `g711_mulaw`, `opus_nb`). **All `test_unseen` numbers below exclude `mlaad/OmniVoice`** (`6,395` real clips across `676` speakers; `4,125` fake clips across `288` speaker/text groups). Paired 95% confidence intervals use `1,000` speaker-cluster bootstrap resamples (`seed = 0`).
- **Both trained-in-domain baselines trail Zigard 2 and Zigard 2 Open on unseen tools:** On `test_unseen` (`clean / g711_mulaw / opus_nb`), **LFCC-LCNN** scores **`16.70% / 21.53% / 24.55%` EER** (`+13.31 / +17.89 / +19.92 pp` worse than **Zigard 2**; all paired CIs above `+11 pp`) and **fine-tuned AASIST (`aasist-ft`)** scores **`12.32% / 15.61% / 17.48%` EER** (`+8.93 / +11.97 / +12.85 pp` worse than **Zigard 2**; all paired CIs above `+7 pp`). Even **Zigard 2 Open** (`6.01% / 6.74% / 8.68%` EER, trained without `IndicSynth` or `MLAAD`) outperforms both baselines on unseen cloning architectures.
- **Score fusion with fine-tuned AASIST is a negative result (`F32`):** Combining **Zigard 2** and **fine-tuned AASIST** via z-normalised weighted score averaging worsens `test_unseen` EER under both fixed equal weighting (**`4.30% / 5.19% / 6.40%`**, `+0.90 / +1.55 / +1.77 pp` vs. **Zigard 2**, all 95% CIs above `0`) and validation-tuned weighting (`w = 0.6` on **Zigard 2**: **`3.85% / 4.24% / 5.41%`**, `+0.46 / +0.60 / +0.78 pp`, with `g711_mulaw` and `opus_nb` CIs above `0`). **Decision:** do not ship fusion.

---

## 1. Trained-in-Domain Baselines vs. Zigard (`F30` + `F31`)

### Setup

- **Zigard 2 (`v2`, `runs/2026-12-03-v2-v4-on-v4`):** Frozen `facebook/wav2vec2-xls-r-300m` + `LayerWeightedHead` (`524,826` trainable weights) trained on `hindi_v4.csv`.
- **Zigard 2 Open (`v2c`, `runs/2026-12-03-v2c-v4-on-v4`):** Same architecture trained with `--commercial-only` (excludes `IndicSynth` and `MLAAD`).
- **LFCC-LCNN (`lfcc-lcnn`, `runs/2026-12-17-lfcc-lcnn-v4`):** ASVspoof 2021-style LCNN + residual 2-layer BLSTM (`270,241` parameters) on 60-dim LFCC (`20` static + `Δ` + `ΔΔ`, `20 ms` window / `10 ms` hop / `512`-pt FFT), trained for `10` epochs (`lr = 0.0003`, `batch_size = 64`, `seed = 0`); best checkpoint at epoch `9` (mean `val` EER `4.30%`: `3.39% / 4.49% / 5.01%`).
- **Fine-tuned AASIST (`aasist-ft`, `runs/2026-12-18-aasist-ft-v4`):** Published `clovaai/aasist` ASVspoof 2019 LA weights fine-tuned end-to-end on Kaggle (`2 × Tesla T4`, weighted Cross-Entropy, Adam `lr = 1e-4`, `weight_decay = 1e-4`, `batch_size = 32`, `seed = 0`) for `30` epochs (`25,188 s` total); best checkpoint at epoch `19` (mean `val` EER `2.16%`: `1.51% / 1.88% / 3.10%`; standalone `runs/2026-12-18-aasist-ft-v4-val` evaluates `val` at `1.51% / 1.79% / 2.98%`). Kaggle used Linux `ffmpeg 6.1.1-3ubuntu5` for `g711_mulaw` and `opus_nb` (same preset quality, not sample-identical to local macOS `ffmpeg`).

### Overall Comparison (`runs/2026-12-18-bootstrap-ci-baselines/table.md` & `runs/2026-12-17-bootstrap-ci-lcnn/table.md`)

`test` has `6,395` real / `1,531` fake clips (`676` real / `283` fake speakers); `test_unseen` (excl. `mlaad/OmniVoice`) has `6,395` real / `4,125` fake clips (`676` real / `288` fake speakers).

| Split | Preset | Model | EER % `[95% CI]` | Δ vs. Zigard 2 (pp) `[95% CI]` | `FPR@5%FNR` (%) |
|---|---|---|---|---|---|
| `test` *(seen)* | `clean` | **Zigard 2 (`v2`)** | **0.07 `[0.00, 0.21]`** | — | **0.00** |
| `test` *(seen)* | `clean` | **Zigard 2 Open (`v2c`)** | 6.27 `[0.17, 11.65]` | +6.20 `[+0.08, +11.62]` | 10.96 |
| `test` *(seen)* | `clean` | **Fine-tuned AASIST (`aasist-ft`)** | 2.94 `[2.16, 3.95]` | +2.87 `[+2.06, +3.83]` | 1.50 |
| `test` *(seen)* | `clean` | **LFCC-LCNN (`lfcc-lcnn`)** | 3.33 `[2.61, 4.18]` | +3.26 `[+2.55, +4.07]` | 2.60 |
| `test` *(seen)* | `g711_mulaw` | **Zigard 2 (`v2`)** | **0.14 `[0.02, 0.31]`** | — | **0.00** |
| `test` *(seen)* | `g711_mulaw` | **Zigard 2 Open (`v2c`)** | 7.25 `[0.27, 14.50]` | +7.12 `[+0.12, +14.41]` | 22.81 |
| `test` *(seen)* | `g711_mulaw` | **Fine-tuned AASIST (`aasist-ft`)** | 4.11 `[2.92, 5.38]` | +3.98 `[+2.77, +5.24]` | 3.27 |
| `test` *(seen)* | `g711_mulaw` | **LFCC-LCNN (`lfcc-lcnn`)** | 5.42 `[4.23, 6.59]` | +5.29 `[+4.05, +6.46]` | 5.72 |
| `test` *(seen)* | `opus_nb` | **Zigard 2 (`v2`)** | **0.39 `[0.17, 0.64]`** | — | **0.00** |
| `test` *(seen)* | `opus_nb` | **Zigard 2 Open (`v2c`)** | 7.25 `[0.48, 13.76]` | +6.86 `[+0.13, +13.32]` | 22.89 |
| `test` *(seen)* | `opus_nb` | **Fine-tuned AASIST (`aasist-ft`)** | 5.10 `[3.85, 6.54]` | +4.71 `[+3.53, +6.13]` | 5.24 |
| `test` *(seen)* | `opus_nb` | **LFCC-LCNN (`lfcc-lcnn`)** | 6.78 `[5.47, 8.22]` | +6.39 `[+5.12, +7.79]` | 8.85 |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **Zigard 2 (`v2`)** | **3.39 `[2.80, 4.15]`** | — | **2.00** |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **Zigard 2 Open (`v2c`)** | 6.01 `[4.89, 7.05]` | +2.61 `[+1.63, +3.51]` | 8.44 |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **Fine-tuned AASIST (`aasist-ft`)** | 12.32 `[10.79, 14.15]` | +8.93 `[+7.45, +10.65]` | 31.65 |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **LFCC-LCNN (`lfcc-lcnn`)** | 16.70 `[14.34, 19.33]` | +13.31 `[+11.00, +15.83]` | 46.58 |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **Zigard 2 (`v2`)** | **3.64 `[3.06, 4.37]`** | — | **2.33** |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **Zigard 2 Open (`v2c`)** | 6.74 `[5.53, 7.81]` | +3.10 `[+2.15, +3.88]` | 10.57 |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **Fine-tuned AASIST (`aasist-ft`)** | 15.61 `[13.78, 17.83]` | +11.97 `[+10.12, +14.22]` | 44.71 |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **LFCC-LCNN (`lfcc-lcnn`)** | 21.53 `[18.56, 24.91]` | +17.89 `[+14.92, +21.33]` | 61.64 |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **Zigard 2 (`v2`)** | **4.63 `[3.85, 5.47]`** | — | **4.22** |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **Zigard 2 Open (`v2c`)** | 8.68 `[7.11, 10.15]` | +4.05 `[+2.83, +5.09]` | 18.50 |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **Fine-tuned AASIST (`aasist-ft`)** | 17.48 `[15.49, 19.95]` | +12.85 `[+10.92, +15.23]` | 51.63 |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **LFCC-LCNN (`lfcc-lcnn`)** | 24.55 `[22.10, 27.33]` | +19.92 `[+17.35, +22.78]` | 67.90 |

*(Note: `runs/2026-12-17-lfcc-lcnn-v4/metrics.csv` includes `mlaad/OmniVoice` and reports `15.26% / 19.79% / 22.51%` overall `test_unseen` EER; the fair comparison table above excludes `mlaad/OmniVoice` to match `v2` and `v2c`.)*

---

## 2. Score Fusion of Zigard 2 + Fine-Tuned AASIST (`F32`, Negative Result)

### Setup (`scripts/fuse_scores.py`)

- Each detector's raw scores are z-normalised using its own validation statistics over the shared `val` presets (`clean` and `g711_mulaw`: `v2` mean `-3.033`, std `21.102`; `aasist-ft` mean `-1.298`, std `8.978`).
- Two fused combinations (`score = w * z_v2 + (1 - w) * z_aasist`) are evaluated without touching test labels:
  1. **`fused-equal`** (`runs/2026-12-18-fusion-v2-aasist-equal`): fixed `w = 0.5` (`val` mean EER `0.102%`).
  2. **`fused-val`** (`runs/2026-12-18-fusion-v2-aasist-val`): best weight on the validation grid `0.00..1.00`, which selects `w = 0.6` (`val` mean EER `0.084%` vs. `0.245%` for `w = 1.0`, `v2` alone).

### Comparison (`runs/2026-12-18-bootstrap-ci-fusion/table.md`)

| Split | Preset | Model | EER % `[95% CI]` | Δ vs. Zigard 2 (pp) `[95% CI]` | `FPR@5%FNR` (%) |
|---|---|---|---|---|---|
| `test` *(seen)* | `clean` | **Zigard 2 (`v2`)** | **0.07 `[0.00, 0.21]`** | — | **0.00** |
| `test` *(seen)* | `clean` | `fused-equal` (`w=0.5`) | 0.20 `[0.02, 0.36]` | +0.13 `[-0.03, +0.30]` | 0.00 |
| `test` *(seen)* | `clean` | `fused-val` (`w=0.6`) | 0.08 `[0.00, 0.21]` | +0.01 `[-0.13, +0.18]` | 0.00 |
| `test` *(seen)* | `g711_mulaw` | **Zigard 2 (`v2`)** | **0.14 `[0.02, 0.31]`** | — | **0.00** |
| `test` *(seen)* | `g711_mulaw` | `fused-equal` (`w=0.5`) | 0.26 `[0.11, 0.43]` | +0.13 `[-0.08, +0.32]` | 0.00 |
| `test` *(seen)* | `g711_mulaw` | `fused-val` (`w=0.6`) | 0.20 `[0.06, 0.31]` | +0.06 `[-0.14, +0.21]` | 0.00 |
| `test` *(seen)* | `opus_nb` | **Zigard 2 (`v2`)** | 0.39 `[0.17, 0.64]` | — | 0.00 |
| `test` *(seen)* | `opus_nb` | `fused-equal` (`w=0.5`) | 0.46 `[0.26, 0.81]` | +0.06 `[-0.15, +0.36]` | 0.00 |
| `test` *(seen)* | `opus_nb` | `fused-val` (`w=0.6`) | **0.33 `[0.14, 0.65]`** | -0.06 `[-0.25, +0.21]` | 0.00 |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **Zigard 2 (`v2`)** | **3.39 `[2.80, 4.15]`** | — | **2.00** |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `fused-equal` (`w=0.5`) | 4.30 `[3.58, 5.27]` | +0.90 `[+0.33, +1.64]` | 3.63 |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `fused-val` (`w=0.6`) | 3.85 `[3.17, 4.64]` | +0.46 `[-0.03, +0.97]` | 2.27 |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **Zigard 2 (`v2`)** | **3.64 `[3.06, 4.37]`** | — | **2.33** |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `fused-equal` (`w=0.5`) | 5.19 `[4.43, 6.18]` | +1.55 `[+0.87, +2.35]` | 5.49 |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `fused-val` (`w=0.6`) | 4.24 `[3.57, 5.09]` | +0.60 `[+0.07, +1.15]` | 3.41 |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **Zigard 2 (`v2`)** | **4.63 `[3.85, 5.47]`** | — | **4.22** |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `fused-equal` (`w=0.5`) | 6.40 `[5.47, 7.65]` | +1.77 `[+1.03, +2.78]` | 8.79 |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `fused-val` (`w=0.6`) | 5.41 `[4.59, 6.46]` | +0.78 `[+0.13, +1.57]` | 6.08 |

- **Why fusion fails:** `val` contains only seen cloning tools, where both **Zigard 2** (`0.20% / 0.29%` EER) and **fine-tuned AASIST** (`1.51% / 1.79%`) separate reals from fakes cleanly. Because validation sees no generalisation gap, `w = 0.6` looks marginally better on `val` (`0.084%` vs. `0.245%`), yet blending in a detector that is `3–4×` weaker on unseen tools degrades `test_unseen` EER across all three presets.

---

## 3. Per-Unseen-System EER (`test_unseen`, excl. `mlaad/OmniVoice`)

Computed directly from each run's `scores.csv` (`clean / g711_mulaw / opus_nb` EER %, paired against all `6,395` `test_unseen` reals):

| Held-Out System (`n_fake`) | Zigard 2 (`v2`) | Zigard 2 Open (`v2c`) | Fine-tuned AASIST (`aasist-ft`) | LFCC-LCNN (`lfcc-lcnn`) | `fused-equal` | `fused-val` (`w=0.6`) |
|---|---:|---:|---:|---:|---:|---:|
| `freevc24` (`928`) | **0.54 / 0.43 / 0.64** | 0.46 / 0.64 / 0.76 | 12.61 / 15.21 / 14.78 | 24.68 / 33.64 / 33.73 | 1.50 / 1.61 / 2.16 | 0.86 / 0.87 / 1.30 |
| `indicf5_own` (`440`) | **8.20 / 7.94 / 8.63** | 9.80 / 9.77 / 11.18 | 32.50 / 36.59 / 42.95 | 32.95 / 39.05 / 41.14 | 12.73 / 13.87 / 17.25 | 10.70 / 11.59 / 14.32 |
| `mlaad/IndicF5` (`927`) | **0.76 / 1.07 / 1.39** | 1.30 / 1.83 / 2.27 | 9.41 / 14.78 / 16.72 | 9.82 / 14.78 / 19.09 | 1.51 / 2.26 / 3.35 | 1.08 / 1.51 / 2.16 |
| `mlaad/VoxCPM2` (`939`) | 2.44 / 3.18 / 4.14 | 8.73 / 8.84 / 10.65 | 3.62 / 5.33 / 5.41 | 8.93 / 10.66 / 14.81 | 1.62 / 2.02 / 2.45 | **1.39 / 1.90 / 2.44** |
| `mlaad/bark` (`891`) | 4.04 / **4.83** / 6.85 | 8.52 / 10.43 / 14.26 | 10.89 / 13.27 / 17.39 | 10.10 / 12.90 / 18.86 | 4.12 / 5.48 / 7.08 | **3.70 / 4.83 / 6.18** |

---

## 4. Full Leave-One-Tool-Out (LOTO) Table (`F30`, `runs/2026-12-17-v2-v4-loto-all/loto.csv`)

Each of the `8` training tool families is held out in turn from `train` and `val` (`Zigard 2`, binary BCE `LayerWeightedHead`) and evaluated on its `test` split fakes against all `6,395` `test` reals (`clean / g711_mulaw / opus_nb` %):

| Held-Out Family (`n_fake`) | EER (%) | `FPR@5%FNR` (%) |
|---|---:|---:|
| `chatterbox_mtl` (`64`) | 3.13 / 4.69 / 4.69 | 1.91 / 2.03 / 3.64 |
| `indic_parler` (`118`) | 0.09 / 0.07 / 0.16 | 0.03 / 0.06 / 0.14 |
| `mlaad/Indri-TTS-0.1` (`167`) | 0.01 / 0.02 / 0.49 | 0.00 / 0.00 / 0.00 |
| `openvoice_v2` (`294`) | 1.36 / 1.67 / 2.72 | 0.06 / 0.14 / 0.53 |
| `mlaad/Ringg Squirrel TTS v1.0` (`157`) | 0.57 / 0.64 / 0.64 | 0.00 / 0.00 / 0.03 |
| `mlaad/Veena` (`166`) | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| `xtts_v2` (`383`) | 0.49 / 0.78 / 1.30 | 0.00 / 0.05 / 0.09 |
| `mlaad/Voxtral` (`182`) | 26.38 / 37.36 / 38.93 | 59.09 / 82.46 / 84.83 |
| **8-family mean** | 4.00 / 5.65 / 6.12 | 7.64 / 10.59 / 11.16 |

- `7` of `8` held-out families stay at or below **`4.69%`** EER across all three presets; **`mlaad/Voxtral`** is the failure case (`26–39%` EER). See [one-class.md](one-class.md) for the `OC-softmax` LOTO comparison (`F33`).
