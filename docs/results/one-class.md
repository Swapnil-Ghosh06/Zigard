# One-Class Loss (`OC-Softmax`) Experiments (`F33`–`F39`)

**Runs:** [OC Zigard 2 (`F33`)](../../runs/2026-12-18-xlsr-head-oc-v4) · [OC LOTO](../../runs/2026-12-18-oc-v4-loto-all/loto.csv) · [OC Voxtral LOTO `seed=1`](../../runs/2026-12-18-oc-v4-loto-voxtral-s1/loto.csv) · [OC bootstrap CIs](../../runs/2026-12-18-bootstrap-ci-oc) · [BCE `v2c` 3-seed avg (`F34`)](../../runs/2026-12-18-v2c-ens3) · [OC `v2c` 3-seed avg (`F34`)](../../runs/2026-12-18-v2c-oc-ens3) · [`v2c` OC bootstrap CIs](../../runs/2026-12-18-bootstrap-ci-v2c-oc) · [Single-seed comparison CSV](../../runs/2026-12-18-v2c-oc-compare.csv) · [Zigard 2.1 Open (`F35`)](../../runs/2026-12-18-xlsr-head-v2c1-oc-ens3) · [`v2c1` bootstrap CIs](../../runs/2026-12-18-bootstrap-ci-v2c1) · [`v2c1` pseudo-calls](../../runs/2026-12-18-v2c1-pseudo-calls/verdicts.csv) · [`v2c1` on Kaggle audio (`F36`)](../../runs/2026-12-19-v2c1-kaggle) · [`F36` 3-seed avg](../../runs/2026-12-20-xlsr-ft-avg3) · [`F36` bootstrap CIs](../../runs/2026-12-20-bootstrap-ci-ft-avg3/table.md) · [`F37` Kokoro 3-seed avg](../../runs/2026-12-20-v2c-oc-v5kokoro-ens3) · [`F37` Kokoro bootstrap CIs](../../runs/2026-12-20-bootstrap-ci-kokoro) · [Zigard 2.2 Open (`F38`)](../../runs/2026-12-20-xlsr-head-v2c2-oc-ens3) · [`v2c2` bootstrap CIs](../../runs/2026-12-20-bootstrap-ci-v2c2) · [`v2c2` pseudo-calls](../../runs/2026-12-20-v2c2-pseudo-calls) · [`F39` Veena 3-seed avg](../../runs/2026-12-20-v2c-oc-v6veena-ens3) · [`F39` Veena bootstrap CIs](../../runs/2026-12-20-bootstrap-ci-veena)  
**Related reports:** [f21-results.md](f21-results.md) · [baselines.md](baselines.md) · [benchmark-external.md](benchmark-external.md) · **Model card:** [model-card.md](../model-card.md)

---

## Summary

- **Dataset & scope (`data/manifests/hindi_v4.csv`):** All models use the same frozen `facebook/wav2vec2-xls-r-300m` features (`4 s` crops, `clean`, `g711_mulaw`, `opus_nb` for train/test; `clean` and `g711_mulaw` for validation). **All `test_unseen` aggregate numbers below exclude `mlaad/OmniVoice`** (`6,395` real clips across `676` speakers; `4,125` fake clips across `288` speaker/text groups). Paired 95% confidence intervals use `1,000` speaker-cluster bootstrap resamples (`seed = 0`).
- **One-class Zigard 2 (`F33`, mixed result):** Replacing BCE with `OC-softmax` (`OCHead`) sharply improves leave-one-tool-out (LOTO) generalisation across the 8 training families: mean LOTO EER drops from **`4.00% / 5.65% / 6.12%`** (BCE `v2`) to **`2.20% / 3.04% / 3.56%`**, led by held-out `mlaad/Voxtral` dropping from **`26.38% / 37.36% / 38.93%`** to **`11.09% / 17.69% / 17.58%`** (`seed = 1`: **`6.05% / 11.48% / 10.33%`**). On `test_unseen` (excl. `mlaad/OmniVoice`), however, the single-seed OC model is worse than BCE `v2`: **`4.30% / 5.24% / 5.04%`** vs. **`3.39% / 3.64% / 4.63%`** EER (`+0.90 / +1.60 / +0.41 pp`, with `clean` and `g711_mulaw` 95% CIs above `0`). **Decision:** not shipped.
- **One-class Zigard 2 Open, 3-seed average (`F34`, positive result; candidate "Zigard 2.1 Open"):** Averaging `3` seeds (`0, 1, 2`) via per-run z-scored score averaging (`scripts/average_runs.py`) beats the `3`-seed BCE `Zigard 2 Open` average on every `test_unseen` preset (**`4.56% / 4.51% / 5.67%`** vs. **`5.92% / 6.27% / 8.02%`** EER; paired `Δ = -1.36 / -1.76 / -2.36 pp`, all 95% CIs below `0`) and nearly halves error on `mlaad/Voxtral` (**`15.39% / 21.89% / 20.88%`** vs. **`27.37% / 33.41% / 31.87%`**, never seen by `--commercial-only`).
- **Single OC seeds are unstable:** Across `v2c-oc` seeds `0–2`, `seed = 1` degrades to **`7.61% / 6.45% / 8.02%`** `test_unseen` EER and **`29.73% / 40.66% / 39.66%`** on `mlaad/Voxtral` (worse than BCE) despite achieving the lowest validation EER (**`0.21%`** vs. `0.32%` for `seed = 0` and `seed = 2`). Validation cannot spot bad OC seeds, so the `3`-seed ensemble is required. **Shipping status:** shipped in `F35` as **Zigard 2.1 Open** (`v2c1`, `runs/2026-12-18-xlsr-head-v2c1-oc-ens3`, GitHub pre-release `v0.2.0`; see Section 3).

---

## 1. One-Class Zigard 2 (`F33`, Mixed Result)

### Setup (`scripts/train_head.py --loss ocsoftmax`)

- **Architecture & loss (`OCHead` + `OCSoftmaxLoss`):** Same `25`-layer softmax pooling, hidden size `256`, and dropout `0.2` as `LayerWeightedHead`, projecting to a `128`-dim embedding and scoring as negative cosine similarity (`score = -cos(emb, center)`) against a learned real-speech centre. Trained with `OCSoftmaxLoss(m_real = 0.9, m_fake = 0.2, alpha = 20.0)` using AdamW (`lr = 0.001`, `weight_decay = 0.0001`, `batch_size = 64`, `patience = 5`, `seed = 0`).
- **Baseline & OC runs:**
  - **Zigard 2 (`v2`):** `runs/2026-12-03-xlsr-head-v2-v4` (scored in `runs/2026-12-03-v2-v4-on-v4`, BCE loss, best `val_loss = 0.010050` at epoch `4`, `val_eer = 0.25%`).
  - **One-class Zigard 2 (`oc`):** `runs/2026-12-18-xlsr-head-oc-v4` (OC-softmax loss, best `val_loss = 0.105287` at epoch `1`, `val_eer = 0.10%`).

### Seen `test` & `test_unseen` Comparison (`runs/2026-12-18-bootstrap-ci-oc/bootstrap_ci.csv` & `table.md`)

`test` has `6,395` real / `1,531` fake clips (`676` real / `283` fake speakers); `test_unseen` (excl. `mlaad/OmniVoice`) has `6,395` real / `4,125` fake clips (`676` real / `288` fake speakers). `FPR@5%FNR` is computed directly from each run's `scores.csv`.

| Split | Preset | Model | EER % `[95% CI]` | `Δ` vs. `v2` (pp) `[95% CI]` | `FPR@5%FNR` (%) |
|---|---|---|---|---|---|
| `test` *(seen)* | `clean` | **Zigard 2 (`v2`)** | **0.07 `[0.00, 0.21]`** | — | **0.00** |
| `test` *(seen)* | `clean` | `oc` (`F33`) | 0.08 `[0.01, 0.23]` | +0.01 `[-0.12, +0.18]` | 0.00 |
| `test` *(seen)* | `g711_mulaw` | **Zigard 2 (`v2`)** | **0.14 `[0.02, 0.31]`** | — | **0.00** |
| `test` *(seen)* | `g711_mulaw` | `oc` (`F33`) | 0.20 `[0.05, 0.38]` | +0.06 `[-0.11, +0.20]` | 0.02 |
| `test` *(seen)* | `opus_nb` | Zigard 2 (`v2`) | 0.39 `[0.17, 0.64]` | — | **0.00** |
| `test` *(seen)* | `opus_nb` | **`oc` (`F33`)** | **0.33 `[0.14, 0.53]`** | -0.06 `[-0.27, +0.17]` | 0.03 |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **Zigard 2 (`v2`)** | **3.39 `[2.80, 4.15]`** | — | **2.00** |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `oc` (`F33`) | 4.30 `[3.51, 5.18]` | +0.90 `[+0.31, +1.53]` | 3.60 |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **Zigard 2 (`v2`)** | **3.64 `[3.06, 4.37]`** | — | **2.33** |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `oc` (`F33`) | 5.24 `[4.29, 6.15]` | +1.60 `[+0.78, +2.23]` | 5.41 |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **Zigard 2 (`v2`)** | **4.63 `[3.85, 5.47]`** | — | **4.22** |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `oc` (`F33`) | 5.04 `[4.17, 5.96]` | +0.41 `[-0.15, +0.99]` | 5.05 |

### Per-Unseen-System EER (`test_unseen`, `runs/2026-12-18-xlsr-head-oc-v4/metrics_by_system.csv` vs. `v2` `scores.csv`)

Each system's EER (`clean / g711_mulaw / opus_nb` %) paired against all `6,395` `test_unseen` reals (`mlaad/OmniVoice` is shown separately as excluded from aggregate `test_unseen` metrics):

| Held-Out System (`n_fake`) | Zigard 2 (`v2`) EER (%) | `oc` (`F33`) EER (%) |
|---|---:|---:|
| `freevc24` (`928`) | 0.54 / 0.43 / 0.64 | **0.21 / 0.19 / 0.24** |
| `indicf5_own` (`440`) | 8.20 / 7.94 / 8.63 | **7.69 / 6.82 / 7.23** |
| `mlaad/IndicF5` (`927`) | **0.76 / 1.07 / 1.39** | 0.96 / 1.94 / 2.05 |
| `mlaad/VoxCPM2` (`939`) | **2.44 / 3.18 / 4.14** | 4.47 / 6.82 / 5.32 |
| `mlaad/bark` (`891`) | **4.04 / 4.83 / 6.85** | 5.93 / 6.40 / 8.19 |
| *`mlaad/OmniVoice` (`802`, excluded from aggregates)* | *0.47 / 0.63* / 1.12 | 0.50 / 0.76 / *0.77* |

While `oc` improves on `freevc24` and `indicf5_own`, higher error on `mlaad/VoxCPM2` (`+2.03 / +3.63 / +1.18 pp`) and `mlaad/bark` (`+1.89 / +1.57 / +1.35 pp`) drives the overall `test_unseen` regression.

### Leave-One-Tool-Out (LOTO) Comparison (`runs/2026-12-18-oc-v4-loto-all/loto.csv` vs. `runs/2026-12-17-v2-v4-loto-all/loto.csv`)

Each of the `8` training tool families is held out in turn from `train` and `val` and evaluated on its `test` split fakes against all `6,395` `test` reals (`clean / g711_mulaw / opus_nb` %):

| Held-Out Family (`n_fake`) | `v2` LOTO EER (%) | `oc` LOTO EER (%) | `v2` `FPR@5%FNR` (%) | `oc` `FPR@5%FNR` (%) |
|---|---:|---:|---:|---:|
| `chatterbox_mtl` (`64`) | **3.13 / 4.69 / 4.69** | 4.87 / **4.69** / 6.25 | **1.91 / 2.03 / 3.64** | 5.05 / 4.16 / 6.69 |
| `indic_parler` (`118`) | **0.09 / 0.07 / 0.16** | 0.85 / 0.85 / 1.52 | **0.03 / 0.06 / 0.14** | 0.23 / 0.31 / 0.63 |
| `mlaad/Indri-TTS-0.1` (`167`) | **0.01 / 0.02 / 0.49** | 0.10 / 0.13 / 0.60 | **0.00 / 0.00 / 0.00** | **0.00 / 0.00** / 0.02 |
| `openvoice_v2` (`294`) | 1.36 / 1.67 / 2.72 | **0.34 / 0.37 / 1.36** | 0.06 / 0.14 / 0.53 | **0.02 / 0.02 / 0.25** |
| `mlaad/Ringg Squirrel TTS v1.0` (`157`) | 0.57 / 0.64 / 0.64 | **0.05 / 0.08 / 0.15** | **0.00 / 0.00** / 0.03 | **0.00 / 0.00 / 0.00** |
| `mlaad/Veena` (`166`) | **0.00 / 0.00 / 0.00** | **0.00** / 0.01 / 0.04 | **0.00 / 0.00 / 0.00** | **0.00 / 0.00 / 0.00** |
| `xtts_v2` (`383`) | 0.49 / 0.78 / 1.30 | **0.26 / 0.55 / 1.02** | **0.00** / 0.05 / **0.09** | **0.00 / 0.02** / 0.13 |
| `mlaad/Voxtral` (`182`) | 26.38 / 37.36 / 38.93 | **11.09 / 17.69 / 17.58** | 59.09 / 82.46 / 84.83 | **17.48 / 38.22 / 35.15** |
| **8-family mean** | 4.00 / 5.65 / 6.12 | **2.20 / 3.04 / 3.56** | 7.64 / 10.59 / 11.16 | **2.85 / 5.34 / 5.36** |

- **Extra `mlaad/Voxtral` LOTO seed (`seed = 1`, `runs/2026-12-18-oc-v4-loto-voxtral-s1/loto.csv`):** EER drops further to **`6.05% / 11.48% / 10.33%`** (`FPR@5%FNR` **`7.10% / 17.94% / 14.96%`**), confirming both the strong LOTO gain on `Voxtral` and substantial seed-to-seed variance under `OC-softmax`.

---

## 2. One-Class Zigard 2 Open, 3-Seed Average (`F34`, Candidate "Zigard 2.1 Open")

### Setup (`scripts/average_runs.py`)

- **Commercial-only training (`--commercial-only`):** Masks `9,734` `train`+`val` rows from `IndicSynth` and `MLAAD`, leaving only commercially licensable training data.
- **3-seed score averaging:** For both BCE (`v2c`) and OC-softmax (`v2c-oc`), `3` seeds (`0, 1, 2`) are trained identically and combined via `scripts/average_runs.py`, which z-scores each run's scores across all its scored rows (`(score - mean) / std`, without using labels) and averages the z-scores:
  - **`v2c-ens3` (`runs/2026-12-18-v2c-ens3`):** `runs/2026-12-03-xlsr-head-v2c-v4` (`seed = 0`), `runs/2026-12-17-xlsr-head-v2c-v4-seed1`, `runs/2026-12-17-xlsr-head-v2c-v4-seed2`.
  - **`v2c-oc-ens3` (`runs/2026-12-18-v2c-oc-ens3`):** `runs/2026-12-18-xlsr-head-v2c-oc-v4-seed0`, `seed1`, `seed2`.

### 3-Seed Ensemble Comparison (`runs/2026-12-18-bootstrap-ci-v2c-oc/bootstrap_ci.csv` & `table.md`)

`FPR@5%FNR` and `mlaad/Voxtral` (`test` split, `182` fakes, never seen in `--commercial-only` training) are computed directly from each ensemble's `scores.csv`:

| Split | Preset | Model | EER % `[95% CI]` | `Δ` vs. `v2c-ens3` (pp) `[95% CI]` | `FPR@5%FNR` (%) |
|---|---|---|---|---|---|
| `test` *(seen)* | `clean` | `v2c-ens3` (BCE) | 6.01 `[0.16, 11.73]` | — | 11.32 |
| `test` *(seen)* | `clean` | **`v2c-oc-ens3` (`F34`)** | **4.90 `[0.21, 7.92]`** | -1.10 `[-3.91, +0.09]` | **4.77** |
| `test` *(seen)* | `g711_mulaw` | `v2c-ens3` (BCE) | 6.93 `[0.25, 13.79]` | — | 21.02 |
| `test` *(seen)* | `g711_mulaw` | **`v2c-oc-ens3` (`F34`)** | **5.68 `[0.27, 10.63]`** | -1.25 `[-3.54, +0.10]` | **8.51** |
| `test` *(seen)* | `opus_nb` | `v2c-ens3` (BCE) | 6.66 `[0.38, 14.00]` | — | 20.36 |
| `test` *(seen)* | `opus_nb` | **`v2c-oc-ens3` (`F34`)** | **5.68 `[0.48, 10.63]`** | -0.98 `[-3.77, +0.21]` | **7.68** |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `v2c-ens3` (BCE) | 5.92 `[4.78, 7.10]` | — | 7.94 |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **`v2c-oc-ens3` (`F34`)** | **4.56 `[3.50, 5.61]`** | **-1.36 `[-2.01, -0.77]`** | **4.16** |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `v2c-ens3` (BCE) | 6.27 `[5.09, 7.28]` | — | 8.32 |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **`v2c-oc-ens3` (`F34`)** | **4.51 `[3.62, 5.52]`** | **-1.76 `[-2.33, -1.07]`** | **4.07** |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `v2c-ens3` (BCE) | 8.02 `[6.52, 9.38]` | — | 16.18 |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **`v2c-oc-ens3` (`F34`)** | **5.67 `[4.46, 6.79]`** | **-2.36 `[-3.31, -1.48]`** | **6.55** |
| `test` `mlaad/Voxtral` *(never seen by `v2c`)* | `clean` | `v2c-ens3` (BCE) | 27.37 | — | 58.73 |
| `test` `mlaad/Voxtral` *(never seen by `v2c`)* | `clean` | **`v2c-oc-ens3` (`F34`)** | **15.39** | `-11.99` | **28.38** |
| `test` `mlaad/Voxtral` *(never seen by `v2c`)* | `g711_mulaw` | `v2c-ens3` (BCE) | 33.41 | — | 71.38 |
| `test` `mlaad/Voxtral` *(never seen by `v2c`)* | `g711_mulaw` | **`v2c-oc-ens3` (`F34`)** | **21.89** | `-11.52` | **48.37** |
| `test` `mlaad/Voxtral` *(never seen by `v2c`)* | `opus_nb` | `v2c-ens3` (BCE) | 31.87 | — | 66.99 |
| `test` `mlaad/Voxtral` *(never seen by `v2c`)* | `opus_nb` | **`v2c-oc-ens3` (`F34`)** | **20.88** | `-10.99` | **49.02** |

### Per-Unseen-System EER (`test_unseen`, `v2c-ens3` vs. `v2c-oc-ens3` `scores.csv`)

EER % (`clean / g711_mulaw / opus_nb`) paired against all `6,395` `test_unseen` reals:

| Held-Out System (`n_fake`) | `v2c-ens3` (BCE) EER (%) | `v2c-oc-ens3` (`F34`) EER (%) |
|---|---:|---:|
| `freevc24` (`928`) | **0.54 / 0.64 / 0.74** | 0.62 / 0.86 / 0.86 |
| `indicf5_own` (`440`) | 8.18 / 7.73 / 9.54 | **6.82 / 5.49 / 6.59** |
| `mlaad/IndicF5` (`927`) | **1.30 / 1.83** / 2.26 | **0.86** / 1.94 / 2.27 |
| `mlaad/VoxCPM2` (`939`) | 9.46 / 9.16 / 12.04 | **7.77 / 7.76 / 9.90** |
| `mlaad/bark` (`891`) | 7.30 / 8.76 / 12.12 | **3.57 / 4.60 / 5.52** |
| *`mlaad/OmniVoice` (`802`, excluded from aggregates)* | *1.25 / 1.98 / 2.90* | 1.97 / 2.86 / 3.61 |

### Single-Seed Instability (`runs/2026-12-18-v2c-oc-compare.csv` & `history.csv`)

Single-seed EER % (`clean / g711_mulaw / opus_nb`), `unseen` (`test_unseen` excl. `mlaad/OmniVoice`), `seen_test` (`test`), `voxtral` (`mlaad/Voxtral` in `test`), alongside best-checkpoint validation metrics from each run's `history.csv`:

| Run (`seed`) | Best Epoch `val_loss` (`val_eer` %) | `unseen` EER (%) | `seen_test` EER (%) | `voxtral` EER (%) |
|---|---:|---:|---:|---:|
| `v2c` `seed = 0` (`runs/2026-12-03-xlsr-head-v2c-v4`) | ep `2`: `0.027260` (`0.32%`) | 6.01 / 6.74 / 8.68 | 6.27 / 7.25 / 7.25 | 25.82 / 34.60 / 33.04 |
| `v2c` `seed = 1` (`runs/2026-12-17-xlsr-head-v2c-v4-seed1`) | ep `5`: `0.013400` (`0.32%`) | 7.44 / 8.12 / 9.77 | 5.82 / 6.73 / 6.60 | 26.29 / 32.00 / 29.57 |
| `v2c` `seed = 2` (`runs/2026-12-17-xlsr-head-v2c-v4-seed2`) | ep `1`: `0.019068` (`0.32%`) | 6.64 / 6.30 / 8.83 | 6.73 / 7.32 / 7.32 | 29.67 / 34.02 / 34.62 |
| `v2c` **3-seed arithmetic mean** *(std)* | — | 6.70 *(0.72)* / 7.05 *(0.95)* / 9.09 *(0.59)* | 6.27 *(0.46)* / 7.10 *(0.32)* / 7.06 *(0.40)* | 27.26 *(2.10)* / 33.54 *(1.37)* / 32.41 *(2.58)* |
| `v2c-oc` `seed = 0` (`runs/2026-12-18-xlsr-head-v2c-oc-v4-seed0`) | ep `6`: `0.128062` (`0.32%`) | **4.17** / 4.61 / 5.85 | 4.11 / 5.43 / 5.10 | 12.09 / 20.40 / **17.52** |
| `v2c-oc` `seed = 1` (`runs/2026-12-18-xlsr-head-v2c-oc-v4-seed1`) | ep `6`: `0.132091` (**`0.21%`**) | 7.61 / 6.45 / 8.02 | 7.32 / 8.10 / 7.97 | 29.73 / 40.66 / 39.66 |
| `v2c-oc` `seed = 2` (`runs/2026-12-18-xlsr-head-v2c-oc-v4-seed2`) | ep `6`: `0.136211` (`0.32%`) | 4.29 / **4.55** / **5.67** | **3.92 / 4.77 / 5.04** | **11.45 / 15.52** / 17.58 |
| `v2c-oc` **3-seed arithmetic mean** *(std)* | — | 5.36 *(1.95)* / 5.21 *(1.08)* / 6.51 *(1.31)* | 5.11 *(1.91)* / 6.10 *(1.76)* / 6.04 *(1.68)* | 17.76 *(10.37)* / 25.53 *(13.33)* / 24.92 *(12.77)* |

- **Why validation cannot spot bad OC seeds:** On `val` (which has only seen commercial cloning tools), `v2c-oc` `seed = 1` achieves the **lowest** validation EER (`0.21%`) and a mid-pack validation loss (`0.132091`), yet it fails on both unseen tools (`7.61% / 6.45% / 8.02%`) and `mlaad/Voxtral` (`29.73% / 40.66% / 39.66%`, with `FPR@5%FNR` `79.97% / 89.87% / 95.22%`).
- **Ensemble stabilises and beats single-seed averages:** Comparing `v2c-oc-ens3` (`4.56% / 4.51% / 5.67%` `test_unseen` EER, `15.39% / 21.89% / 20.88%` `Voxtral` EER) against the arithmetic mean of the three single `v2c-oc` runs (`5.36% / 5.21% / 6.51%` and `17.76% / 25.53% / 24.92%`), z-scored score averaging cuts `test_unseen` EER by `0.80 / 0.69 / 0.85 pp` beyond the single-seed average and matches or beats every individual seed on `g711_mulaw` and `opus_nb`.

### Shipping Checklist (Completed in `F35`)

`F34` was shipped in `F35` (Section 3) after adding `EnsembleHead` support to `zigard.models.head` / `zigard.predict` / `zigard.service`, fixing z-score scaling on commercially licensed `val` features (`3,840` rows), recalibrating on `val` reals (`g711_mulaw`), and running the `90`-call check (`runs/2026-12-18-v2c1-pseudo-calls/verdicts.csv`).

---

## 3. F35: Shipped as Zigard 2.1 Open (`v2c1`, Release `v0.2.0`)

### Packed Model & Calibration (`runs/2026-12-18-xlsr-head-v2c1-oc-ens3`)

- **Packed 3-seed ensemble (`scripts/build_ensemble.py`):** Packs `F34`'s `3` commercial-only `OC-softmax` heads (`seed0`, `seed1`, `seed2`) into one `EnsembleHead` trained on the exact same commercially usable data as `Zigard 2 Open` (`--commercial-only`, `9,734` non-commercial `IndicSynth`/`MLAAD` rows excluded).
- **Validation-fixed score scaling:** Per-seed z-score `score_mean` (`[-0.5301, -0.5427, -0.5395]`) and `score_std` (`[0.8316, 0.8106, 0.8180]`) are fixed strictly from commercially licensed validation features (`val` `clean` and `g711_mulaw`, `3,840` rows) rather than across all test rows. Because scaling comes from validation instead of `scores.csv` overall stats, numbers below differ slightly from `F34`'s `v2c-oc-ens3` (`4.56% / 4.51% / 5.67%`).
- **Calibration (`calibration.json`) & release:** Fitted via the live path on `1,453` real `val` clips (`g711_mulaw`): `window_cloned_threshold = -0.5436`, `window_unsure_threshold = -0.5600`. Shipped on 2026-12-18 as GitHub pre-release `v0.2.0` (`API id`: `v2c1`).

### Comparison vs. Released `Zigard 2 Open` (`runs/2026-12-18-bootstrap-ci-v2c1/bootstrap_ci.csv` & `table.md`)

`FPR@5%FNR` and `test` `mlaad/Voxtral` (`182` fakes, never seen in commercial training) are computed from each model's `scores.csv` (`runs/2026-12-03-xlsr-head-v2c-v4` vs. `runs/2026-12-18-xlsr-head-v2c1-oc-ens3`):

| Split | Preset | Model | EER % `[95% CI]` | `Δ` vs. `v2c-released` (pp) `[95% CI]` | `FPR@5%FNR` (%) |
|---|---|---|---|---|---|
| `test` *(seen)* | `clean` | `v2c-released` | 6.27 `[0.17, 11.65]` | — | 10.96 |
| `test` *(seen)* | `clean` | **`v2c1` (Zigard 2.1 Open)** | **4.83 `[0.21, 7.90]`** | -1.44 `[-3.95, +0.10]` | **4.71** |
| `test` *(seen)* | `g711_mulaw` | `v2c-released` | 7.25 `[0.27, 14.50]` | — | 22.81 |
| `test` *(seen)* | `g711_mulaw` | **`v2c1` (Zigard 2.1 Open)** | **5.68 `[0.27, 10.53]`** | -1.57 `[-4.23, +0.07]` | **8.48** |
| `test` *(seen)* | `opus_nb` | `v2c-released` | 7.25 `[0.48, 13.76]` | — | 22.89 |
| `test` *(seen)* | `opus_nb` | **`v2c1` (Zigard 2.1 Open)** | **5.62 `[0.48, 10.57]`** | -1.63 `[-3.38, +0.11]` | **7.62** |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `v2c-released` | 6.01 `[4.89, 7.05]` | — | 8.44 |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **`v2c1` (Zigard 2.1 Open)** | **4.53 `[3.48, 5.61]`** | **-1.47 `[-2.25, -0.66]`** | **4.07** |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `v2c-released` | 6.74 `[5.53, 7.81]` | — | 10.57 |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **`v2c1` (Zigard 2.1 Open)** | **4.53 `[3.61, 5.52]`** | **-2.21 `[-3.02, -1.38]`** | **4.02** |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `v2c-released` | 8.68 `[7.11, 10.15]` | — | 18.50 |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **`v2c1` (Zigard 2.1 Open)** | **5.63 `[4.46, 6.77]`** | **-3.05 `[-4.39, -1.83]`** | **6.43** |
| `test` `mlaad/Voxtral` *(never seen)* | `clean` | `v2c-released` | 25.82 | — | 56.61 |
| `test` `mlaad/Voxtral` *(never seen)* | `clean` | **`v2c1` (Zigard 2.1 Open)** | **15.39** | — | **27.85** |
| `test` `mlaad/Voxtral` *(never seen)* | `g711_mulaw` | `v2c-released` | 34.60 | — | 70.99 |
| `test` `mlaad/Voxtral` *(never seen)* | `g711_mulaw` | **`v2c1` (Zigard 2.1 Open)** | **21.44** | — | **47.63** |
| `test` `mlaad/Voxtral` *(never seen)* | `opus_nb` | `v2c-released` | 33.04 | — | 68.99 |
| `test` `mlaad/Voxtral` *(never seen)* | `opus_nb` | **`v2c1` (Zigard 2.1 Open)** | **20.88** | — | **48.35** |

### Fake Phone-Call Check (`runs/2026-12-18-v2c1-pseudo-calls/verdicts.csv`)

On `90` simulated `~60 s` `g711_mulaw` phone calls (`20` real across `kathbath` and `lahaja`; `70` fake across `7` tools):

| Model | Real Calls (`20` total) `cloned / unsure / real` | Real Breakdown (`kathbath` / `lahaja`) | Fake Calls (`70` total) `cloned / unsure / real` | `mlaad/Voxtral` (`10`) + Other `6` Tools (`60`) |
|---|---|---|---|---|
| `v2c` (`Zigard 2 Open`) | `0 / 0 / 20` | `kathbath`: `0/0/10` · `lahaja`: `0/0/10` | `65 / 3 / 2` | `Voxtral`: `5` cloned, `3` unsure, `2` real · other `6` tools: `60/60` |
| **`v2c1` (`Zigard 2.1 Open`)** | `0 / 2 / 18` | `kathbath`: `0/1/9` · `lahaja`: `0/1/9` | **`68 / 0 / 2`** | **`Voxtral`: `8` cloned, `0` unsure, `2` real** · other `6` tools: `60/60` |

- Neither model flags any real `~60 s` call as `likely cloned` (`0/20`). `v2c1` returns `2/20` `unsure` (`10%`, matching the 90th-percentile validation `unsure` threshold) while raising `mlaad/Voxtral` call catches from `5/10` to `8/10`.

---

## 4. F36: End-to-End XLS-R Fine-Tune on Kaggle (**Done, Not Shipped**)

> **Status: done 2026-12-20, not shipped. Zigard 2.1 Open stays the final release.** No more training is planned; any F36 retry is parked.

- **Setup (`scripts/kaggle/xlsr_finetune.py`, `scripts/kaggle/build_xlsr_ft_bundle.py`):** Unfreezes the `facebook/wav2vec2-xls-r-300m` transformer and trains it end to end with the one-class (`OC-softmax`) head on licence-clean (commercial) `train`/`val` data on a free Kaggle T4 × 2. Warm start: `runs/2026-12-18-xlsr-head-v2c-oc-v4-seed0`.
- **Pre-set ship gate:** Ship as `Zigard 2.2 Open` only if `test_unseen` paired Δ 95% CI vs. `v2c1` is strictly below `0` on all three presets (`clean`, `g711_mulaw`, `opus_nb`) AND seen-tools `test` is not worse (CI includes or is below `0`).
- **Final 3-seed comparison (`runs/2026-12-20-bootstrap-ci-ft-avg3/table.md`):** For a fair comparison, all models are scored on the same Kaggle audio (`v2c1` re-scored in `runs/2026-12-19-v2c1-kaggle`; `test_unseen` excludes `mlaad/OmniVoice`):

| Split | Preset | `v2c1-kaggle` (Zigard 2.1 Open) EER % `[95% CI]` | `ft-avg3` (3-seed avg) EER % `[95% CI]` | Δ vs. `v2c1-kaggle` (pp) `[95% CI]` |
|---|---|---|---|---|
| `test` *(seen)* | `clean` | 4.83 `[0.21, 8.00]` | 2.74 `[0.14, 4.41]` | -2.09 `[-4.11, +0.05]` |
| `test` *(seen)* | `g711_mulaw` | 5.75 `[0.25, 10.51]` | 4.70 `[0.19, 7.28]` | -1.05 `[-3.44, +0.04]` |
| `test` *(seen)* | `opus_nb` | 5.68 `[0.52, 10.05]` | 4.83 `[0.48, 7.49]` | -0.85 `[-2.83, +0.12]` |
| `test_unseen` *(excl. OmniVoice)* | `clean` | 4.53 `[3.53, 5.62]` | 3.37 `[2.68, 4.28]` | -1.17 `[-2.14, -0.16]` |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | 4.43 `[3.54, 5.42]` | 3.97 `[3.19, 4.87]` | -0.46 `[-1.18, +0.38]` |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | 5.72 `[4.56, 6.78]` | 4.34 `[3.61, 5.33]` | -1.38 `[-2.23, -0.30]` |

- **Per-seed disagreement on `test_unseen` (excl. OmniVoice, `clean / g711_mulaw / opus_nb` %):**
  - `ft-s0`: `3.37 / 3.95 / 4.44` (`Δ -1.17 [-2.15, -0.09] / -0.48 [-1.18, +0.34] / -1.28 [-2.17, -0.18]`)
  - `ft-s1`: `5.19 / 5.96 / 5.53` (`Δ +0.66 [-0.28, +1.67] / +1.53 [+0.64, +2.37] / -0.19 [-1.06, +0.79]`)
  - `ft-s2`: `4.90 / 7.61 / 6.71` (`Δ +0.36 [-0.43, +1.18] / +3.18 [+1.72, +4.44] / +0.99 [+0.12, +1.92]`)
  - Both `s1` and `s2` are **significantly worse** than `v2c1-kaggle` on `g711_mulaw`. (Note: the val-loss selection rule kept `s1`'s warm start once — selection bias — and was fixed before the final `s1` run.)
- **Seen-tools `test` improves for every seed:** `ft-avg3` `2.74 / 4.70 / 4.83%` vs. `v2c1-kaggle` `4.83 / 5.75 / 5.68%` (`ft-s0` `3.08 / 5.10 / 5.22`, `ft-s1` `2.21 / 3.58 / 3.99`, `ft-s2` `2.48 / 4.11 / 4.06`).
- **Verdict — NOT shipped; Zigard 2.1 Open stays:** Although the 3-seed average (`runs/2026-12-20-xlsr-ft-avg3`) lowers point-estimate EER on all three `test_unseen` presets (`3.37 / 3.97 / 4.34%` vs. `4.53 / 4.43 / 5.72%`), the `g711_mulaw` 95% CI crosses `0` (`[-1.18, +0.38]`) and **2 of 3 seeds are worse on `g711_mulaw`**. End-to-end fine-tuning fits the training tools better without reliably generalising to new ones, and validation (seen tools, saturated near `0%`) cannot tell the good seed from the bad ones. **Source:** `runs/2026-12-20-bootstrap-ci-ft-avg3`.

---

## 5. F37 / F38: Kokoro-82M Added — Shipped as Zigard 2.2 Open (`v2c2`, Release `v0.3.0`)

> **Status: done 2026-12-20, positive; shipped as GitHub pre-release `v0.3.0`.** Research preview only; numbers below are copied from `docs/TASKS.md` rows `F37` and `F38` (test sets include non-commercial `MLAAD` and `IndicSynth` clones, so these are research results, not a commercial claim).

### F37: Kokoro-82M as a 4th Licence-Clean Training Tool

- **Tool & data:** `hexgrad/Kokoro-82M` (**Apache-2.0**, 4 Hindi voices; `scripts/gen/kokoro/`, `plan_jobs.py --tool kokoro`). `hindi_v5` = `hindi_v4` + **679** Kokoro clips (`test_unseen` unchanged); feature cache `data/features/xlsr300m_v5` (reused `v4`, encoded only new clips).
- **Result vs. Zigard 2.1 Open's 3-seed average on identical clips (`clean / g711_mulaw / opus_nb`):**
  - `test_unseen` (OmniVoice out): `4.56 / 4.51 / 5.67` → **`3.54 / 3.91 / 5.05 %`** (`Δ −1.03 [−1.58, −0.52] / −0.61 [−1.06, −0.09] / −0.62 [−1.36, +0.14] pp`).
  - Seen-tools `test`: `4.90 / 5.68 / 5.68` → `3.59 / 5.36 / 4.96` (not worse).
  - **Seeds became stable:** `4.0-4.3 / 4.3-4.4 / 5.2-5.6 %` (vs. Zigard 2.1 Open's bad `seed 1`: `7.61 / 6.45 / 8.02`).
  - Opus CI touches `0`, so the strict F36 gate (all three CIs below `0`) is not met; no preset is worse.
- **Runs:** `runs/2026-12-20-xlsr-head-v2c-oc-v5kokoro-seed{0,1,2}`, `runs/2026-12-20-v2c-oc-v5kokoro-ens3`, `runs/2026-12-20-bootstrap-ci-kokoro`.

### F38: Packaged & Released as Zigard 2.2 Open (`v2c2`, `v0.3.0`)

- **Model & calibration:** `runs/2026-12-20-xlsr-head-v2c2-oc-ens3`, built with `scripts/build_ensemble.py` on `hindi_v5` / `xlsr300m_v5` (z-stats from commercial val), calibrated via the live path on `1,453` val reals (`G.711`; `runs/2026-12-20-v2c2-on-v5-val`). Added to service (`v2c2`), `README`, and `LICENSE`. Published 2026-12-20 as GitHub pre-release [`v0.3.0`](https://github.com/Swapnil-Ghosh06/Zigard/releases/tag/v0.3.0) (`build/release/zigard-2.2-open-v0.3.0.zip`, `build/release/RELEASE_NOTES_v0.3.0.md`). Old cache `data/features/xlsr300m_v4` deleted (`v5` contains it; scripts now default to `v5`).
- **Comparison vs. released `v2c1` on identical clips (`runs/2026-12-20-bootstrap-ci-v2c2`):**
  - Author approved shipping under the "no metric gets worse" rule (the stricter F36 gate misses on Opus, `CI −1.36 to +0.12`).
  - `test_unseen` (OmniVoice out): `4.53 / 4.53 / 5.63` → **`3.54 / 3.91 / 5.05 %`** (`Δ −1.00 / −0.63 / −0.58 pp`).
  - Seen `test`: `4.83 / 5.68 / 5.62` → `3.59 / 5.36 / 4.96`.
- **90 G.711 pseudo calls (`runs/2026-12-20-v2c2-pseudo-calls`):**
  - Fakes caught: **`69/70`** vs. `68/70` (`Voxtral`: `9/10` vs. `8/10`).
  - Real calls: **`20/20` likely real** vs. `18 + 2 unsure`.

---

## 6. F39: Veena as a 5th Licence-Clean Tool (**Negative, Not Shipped**)

> **Status: done 2026-12-20, negative, not shipped. Zigard 2.2 Open stays.** Veena is **not** in any released licence-clean model.

- **Tool & data:** `maya-research/Veena` (**Apache-2.0**, 3.8B Llama + SNAC codec, 4 Hindi voices; `scripts/gen/veena/`, `plan_jobs.py --tool veena`). `1000` clips generated on Kaggle (private kernel `zigard-veena-gen`, T4 × 2, `~3.5 h`, `0` failed), **703** kept `>= 4 s`. `hindi_v6` = `hindi_v5` + Veena (`test_unseen` unchanged).
- **Result vs. Kokoro's 3-seed average and shipped `v2c2` on identical clips (`clean / g711_mulaw / opus_nb`):**
  - `test_unseen` (OmniVoice out): `3.54 / 3.91 / 5.05` → **`4.19 / 4.66 / 5.67 %`** (`Δ +0.66 [−0.01, +1.20] / +0.75 [+0.12, +1.31] / +0.63 [−0.06, +1.38] pp`).
  - Seen `test`: `3.38 / 5.02 / 4.84` → `4.84 / 6.17 / 6.31`.
  - **Seeds unstable again:** `3.76-6.74 / 4.27-7.66 / 4.82-8.05 %`.
- **Note:** Veena is already a family in the full (non-commercial) data via **MLAAD** (`790` clips), which licence-clean training excludes, so this tested our own licence-clean Veena clips. Not every licence-clean tool helps; cause not investigated (only 2 training voices; Veena clips score far from the boundary).
- **Cleanup & runs:** Feature cache `v6` deleted (rebuild: `cache_features.py --reuse xlsr300m_v5`, `~4 min`); clips kept in `data/gen/veena`. Runs: `runs/2026-12-20-xlsr-head-v2c-oc-v6veena-seed{0,1,2}`, `runs/2026-12-20-v2c-oc-v6veena-ens3`, `runs/2026-12-20-bootstrap-ci-veena`.
