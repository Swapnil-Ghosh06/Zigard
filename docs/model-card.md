# Zigard Model Card

> **Status:** **Zigard 2** (`v2`, default run `runs/2026-12-03-xlsr-head-v2-v4`), trained on `data/manifests/hindi_v4.csv` across `clean`, `g711_mulaw`, and `opus_nb` (`PREPROCESS_VERSION = 2`) and calibrated on validation real Hindi calls (`g711_mulaw`). Research preview only; **non-commercial licence limits apply** to `v2` (`IndicSynth` and `MLAAD` are `CC BY-NC 4.0`). **Zigard 2.2 Open** (`v2c2`, `runs/2026-12-20-xlsr-head-v2c2-oc-ens3`, GitHub pre-release `v0.3.0`) is the **current licence-clean public model**, replacing **Zigard 2.1 Open** (`v2c1`, `runs/2026-12-18-xlsr-head-v2c1-oc-ens3`, pre-release `v0.2.0`) and **Zigard 2 Open** (`v2c`, `runs/2026-12-03-xlsr-head-v2c`, pre-release `v0.1.0`). All Open models train only on commercially usable sources (`v2c2` adds `hexgrad/Kokoro-82M` Hindi voices on `hindi_v5`).
>
> **Product naming:** Display names use versioned tiers while keeping internal API IDs (`v1`, `v2`, `v2c`, `v2c1`, `v2c2`) and run folders unchanged — **Zigard 1** (`v1`), **Zigard 2 Preview** (`v2` F13), **Zigard 2** (`v2` current internal default, F21), **Zigard 2 Open** (`v2c`, earlier commercial-data tier), **Zigard 2.1 Open** (`v2c1`, F35, pre-release `v0.2.0`), and **Zigard 2.2 Open** (`v2c2`, current licence-clean public release, F37/F38, pre-release `v0.3.0`).
>
> **Developed by:** Swapnil Ghosh ([@Swapnil-Ghosh06](https://github.com/Swapnil-Ghosh06)). Data curation, pipeline, calibration, evaluation, and several training runs (including the released `Zigard 2.2 Open` heads) were run on the author's own machine; some voice generation and research/baseline experiments (such as `F31`, `F36`, `F39`, and `F40`–`F42`, none of which are part of the released model) ran on private Kaggle notebooks. The `facebook/wav2vec2-xls-r-300m` backbone (Apache-2.0) is used frozen.

---

## Model Details

- **Default & public models:** **Zigard 2** (`v2`: `runs/2026-12-03-xlsr-head-v2-v4`, internal default in code, frozen `facebook/wav2vec2-xls-r-300m` + `LayerWeightedHead`). Also served via `GET /models`: **Zigard 2.2 Open** (`v2c2`: `runs/2026-12-20-xlsr-head-v2c2-oc-ens3`, **current licence-clean public model**), **Zigard 2.1 Open** (`v2c1`: `runs/2026-12-18-xlsr-head-v2c1-oc-ens3`, earlier public model), **Zigard 2 Open** (`v2c`: `runs/2026-12-03-xlsr-head-v2c`, earlier public model), and **Zigard 1** (`v1`: `runs/2026-12-02-xlsr-head-v1`).
- **Task:** Binary voice anti-spoofing / deepfake detection for Indian phone-call audio (`1` = cloned/synthetic, `0` = real `bonafide`; higher score = more likely cloned).
- **Architecture:**
  - **Encoder (frozen):** `facebook/wav2vec2-xls-r-300m` (~300M parameters, Apache-2.0), keeping all **25** hidden states (CNN output + 24 Transformer layers), pooled over time as `mean || std` (`2048-D` per layer).
  - **Trainable head (`LayerWeightedHead` / `EnsembleHead`):** For `v2` / `v2c`, `524,826` trainable parameters — softmax layer weights (`25`), `Linear(2048, 256)` + `ReLU` + `Dropout(0.2)` + `Linear(256, 1)`, plus training-set per-`(layer, dim)` standardization buffers (`102,400` values). **Zigard 2.1 Open** (`v2c1`) and **Zigard 2.2 Open** (`v2c2`) pack `3` one-class (`OC-softmax`, `128`-D cosine `OCHead`) seeds into one `EnsembleHead` whose per-seed z-score scaling is fixed on commercial validation features (`v2c1`: `3,840` rows on `hindi_v4`; `v2c2`: `hindi_v5` / `xlsr300m_v5` commercial val).
- **Input preprocessing (`zigard.data.audio.load_clip`):** Mono `16 kHz` `float32`, quantised to 16-bit (`quantize_16bit`, `PREPROCESS_VERSION = 2`) before resampling, leading/trailing silence trimmed (`40 dB`), Kaiser band-limited (~`6.7 kHz`), peak-normalised to `0.95`. Training crops onset-aligned or random-offset **4 s** windows across `clean`, `g711_mulaw`, and `opus_nb` (`clips < 4.0 s` post-trim dropped from manifests).
- **Inference & calibration (`zigard.predict`):** Whole calls (`>= 1 s` speech after trimming, up to 10 min in the HTTP service / 60 min in `zigard.predict`) are scored on non-overlapping 4 s speech windows using the maximum window logit. Thresholds in `calibration.json` are fit on validation real Hindi calls (`1,453` clips under `g711_mulaw`, 90th/99th percentiles) to produce three plain-language verdicts: `likely real`, `unsure`, or `likely cloned` (`zigard.service` exposes verdicts, explanations, and suspicious `m:ss-m:ss` ranges without raw scores).

---

## Intended Use & Out-of-Scope Uses

### Intended Use
- Research preview only: benchmarking, telephony testing (`clean`, `g711_mulaw`, `g711_alaw`, `opus_nb`, `g722`, `g711_mulaw_noisy`), and human-reviewed fraud triage prototypes on **Hindi** calls, including evaluation on **unseen cloning architectures**.
- **Public & commercial-data path:** **Zigard 2.2 Open** (`v2c2`, current licence-clean public model), **Zigard 2.1 Open** (`v2c1`), and **Zigard 2 Open** (`v2c`), all of which exclude `CC BY-NC 4.0` datasets from training.

### Out-of-Scope / Prohibited Uses
- **Commercial deployment of Zigard 2 (`v2`), Zigard 2 Preview (`v2` F13), or Zigard 1 (`v1`):** Prohibited under the `CC BY-NC 4.0` licences of **IndicSynth** and **MLAAD**. Only **Zigard 2.2 Open** (`v2c2`), **Zigard 2.1 Open** (`v2c1`), and **Zigard 2 Open** (`v2c`) train solely on commercial-permitted data (`docs/licences.md`).
- **Automated decision-making about people:** Do **not** use Zigard as the sole basis to block accounts, freeze funds, deny banking access, or accuse callers. Always require human verification or secondary verification (e.g., hanging up and calling back on a known number).
- **Non-Hindi speech or unseen PSTN codecs without calibration:** Trained on Hindi only; Indian English yields ~18.2% `"can't tell"` on clean uploads. Mobile AMR-NB/AMR-WB codecs are not tested (`opencore-amr` unavailable in `ffmpeg`).

---

## Training & Evaluation Data (`data/manifests/hindi_v4.csv`)

`hindi_v4.csv` contains `36,232` rows across `3,748` speakers (`14,531` train: `8,605` real / `5,926` fake; `2,453` val: `1,453 / 1,000`; `7,926` test: `6,395 / 1,531`; `11,322` `test_unseen`: `6,395 / 4,927`). Evaluation mirrors the `6,395` test real clips against `4,125` fair `test_unseen` fake clips (excluding `mlaad/OmniVoice`, which was seen by earlier heads `v1` and `v2` F13) or `4,927` total `test_unseen` fake clips:

| Dataset / Tool | Role | Used by Zigard 2 (`v2`) | Used by Zigard 2 Open (`v2c`) & Zigard 2.1 Open (`v2c1`) | Used by Zigard 2.2 Open (`v2c2`) | Licence | Commercial OK |
|---|---|---|---|---|---|---|
| **Kathbath** (AI4Bharat, Hindi) | Real (`bonafide`) | Yes | Yes | Yes | `CC0` / `CC BY 4.0` | Yes (with attribution) |
| **FLEURS** (Google, `hi_in`) | Real (`bonafide`) | Yes | Yes | Yes | `CC BY 4.0` | Yes (with attribution) |
| **IndicVoices** (AI4Bharat, Hindi) | Real (`bonafide`) | Yes | Yes | Yes | `CC BY 4.0` (no redistribution) | Yes (with attribution) |
| **Lahaja** (AI4Bharat, Hindi) | Real (`bonafide`, `test` / `test_unseen` only) | Test only | Test only | Test only | `CC BY 4.0` / `MIT` *(see `licences.md`)* | Test only |
| **Indic Parler-TTS** (AI4Bharat) | Self-generated fakes (`train`/`val`/`test`) | Yes | Yes | Yes | `Apache-2.0` | Yes |
| **Chatterbox Multilingual** (Resemble AI) | Self-generated fakes (`train`/`val`/`test`, PerTh kept) | Yes | Yes | Yes | `MIT` | Yes |
| **OpenVoice V2** (MyShell AI) | Self-generated fakes (`train`/`val`/`test`, `wavmark` kept) | Yes | Yes | Yes | `MIT` | Yes |
| **Kokoro-82M** (`hexgrad/Kokoro-82M`, 4 Hindi voices) | Self-generated fakes (`679` clips in `hindi_v5`) | No | No | Yes | `Apache-2.0` | Yes |
| **IndicF5** (AI4Bharat, `indicf5_own`) | Self-generated fakes (`test_unseen` only) | Test only | Test only | Test only | *(see `licences.md`)* | Test only |
| **IndicSynth** (Hindi) | Fakes (`xtts_v2` train/val/test; `freevc24` `test_unseen`) | Yes | **Excluded** | **Excluded** | `CC BY-NC 4.0` | **No** |
| **MLAAD v9** (`fake/hi/`) | Fakes (`Indri-TTS`, `Ringg Squirrel`, `Veena`, `Voxtral`, `xtts_v2` train/val/test; `OmniVoice`, `IndicF5`, `VoxCPM2`, `bark` `test_unseen`) | Yes | **Excluded** | **Excluded** | `CC BY-NC 4.0` | **No** |

- **Speaker & system isolation:** No speaker appears in two splits; held-out `test_unseen` tools (`freevc24`, `indicf5_own`, `mlaad/IndicF5`, `mlaad/OmniVoice`, `mlaad/VoxCPM2`, `mlaad/bark`) never appear in `Zigard 2`, `Zigard 2 Open`, `Zigard 2.1 Open`, or `Zigard 2.2 Open` training. **Zigard 2.1 Open** (`v2c1`) trains on the exact same commercially usable data subset as **Zigard 2 Open** (`v2c`); **Zigard 2.2 Open** (`v2c2`) uses `hindi_v5` (`hindi_v4` + **679** `Kokoro-82M` Hindi clips, `test_unseen` unchanged). **Veena** (`maya-research/Veena`) is not in any released licence-clean model (`F39`).
- **Svarah** (AI4Bharat, Indian English, `CC BY 4.0`) was used as a **test-only** real-world check in F22 (never in training).

---

## Quantitative Evaluation: Zigard 2 (`v2`), Zigard 2.2 Open (`v2c2`), Zigard 2.1 Open (`v2c1`) & Zigard 2 Open (`v2c`)

Full comparison tables: [docs/results/f21-results.md](results/f21-results.md) · Baselines & fusion (`F30`–`F32`): [docs/results/baselines.md](results/baselines.md) · One-class, `v2c1`, `v2c2` & `F39` (`F33`–`F39`): [docs/results/one-class.md](results/one-class.md).

### 1. Fair 4-Head Comparison (`hindi_v4.csv`, `clean / g711_mulaw / opus_nb`)

| Split / System | Condition | Zigard 1 (`v1`) EER (%) | Zigard 2 Preview (`v2` F13) EER (%) | **Zigard 2 (`v2` F21)** EER (%) | **Zigard 2 Open (`v2c`)** EER (%) | Zigard 2 `FPR@5%FNR` (%) |
|---|---|---:|---:|---:|---:|---:|
| `val` (all) | `clean` / `g711_mulaw` | 10.19 / 10.60 | 4.81 / 5.18 | **0.20 / 0.29** | 5.30 / 5.91 | **0.00 / 0.00** |
| `test` (seen tools, incl. Voxtral) | `clean` / `g711_mulaw` / `opus_nb` | 10.06 / 10.71 / 10.83 | 6.07 / 6.79 / 6.66 | **0.07 / 0.14 / 0.39** | 6.27 / 7.25 / 7.25 | **0.00 / 0.00 / 0.00** |
| **`test_unseen` (excl. OmniVoice)** | `clean` / `g711_mulaw` / `opus_nb` | 11.81 / 12.85 / 13.60 | 3.91 / 4.70 / 5.82 | **3.39 / 3.64 / 4.63** | 6.01 / 6.74 / 8.68 | **2.00 / 2.33 / 4.22** |
| `mlaad/OmniVoice` (`test_unseen` for `v2`/`v2c`) | `clean` / `g711_mulaw` / `opus_nb` | 1.52 / 1.88 / 2.86 | 0.24 / 0.23 / 0.37 | **0.47 / 0.63 / 1.12** | 1.37 / 2.00 / 2.87 | — |
| `mlaad/Voxtral` (seen by `v2` F21 only) | `clean` / `g711_mulaw` / `opus_nb` | 38.02 / 39.60 / 40.63 | 24.18 / 32.29 / 30.74 | **0.00 / 0.07 / 0.52** | 25.82 / 34.60 / 33.04 | — |
| `mlaad/Voxtral` (LOTO, **never seen** by `v2`) | `clean` / `g711_mulaw` / `opus_nb` | — | — | **26.38 / 37.36 / 38.93** | — | 59.09 / 82.46 / 84.83 |
| `indicf5_own` (`test_unseen`, regression in `v2`) | `clean` / `g711_mulaw` / `opus_nb` | 25.68 / 25.03 / 24.29 | **5.67 / 5.88 / 6.82** | 8.20 / 7.94 / 8.63 | 9.80 / 9.77 / 11.18 | 12.43 / 10.02 / 11.79 |

- **Per-real-source false-alarm rate at validation 5%-FNR threshold (`Zigard 2`):** **`0.00%`** `FPR@val_thr` across all four real sources (`fleurs`, `indicvoices`, `kathbath`, and unseen `lahaja`) on both `clean` and `g711_mulaw`.
- **Whole-call check (`90` simulated `~60 s` `g711_mulaw` calls):**
  - **Zigard 2 (`v2`):** **`0/20`** real calls flagged `likely cloned` (`0/20` `unsure`; worst real call `87.31%`), and **`70/70` (`100%`)** fake calls caught as `likely cloned` (`0` misses / `0` unsures across `mlaad/Voxtral` and all 6 held-out tools).
  - **Zigard 2 Open (`v2c`):** **`0/20`** real calls flagged `likely cloned` (`0/20` `unsure`; worst real call `88.91%`), and **`65/70`** fake calls caught (`mlaad/Voxtral`: `5` cloned, `3` unsure, `2` real; `60/60` on the other 6 tools).

### 2. Zigard 2.2 Open (`v2c2`, Current Public Model), Zigard 2.1 Open (`v2c1`) & Zigard 2 Open (`v2c`)

- **Run directories:**
  - **Zigard 2.2 Open (`v2c2`, current licence-clean public model, pre-release `v0.3.0`, 2026-12-20):** `runs/2026-12-20-xlsr-head-v2c2-oc-ens3` (packs `3` `OC-softmax` seeds trained on `hindi_v5` / `xlsr300m_v5` with `Kokoro-82M` as a 4th licence-clean tool; z-stats from commercial val; calibrated via the live path on `1,453` val reals under `g711_mulaw`, `runs/2026-12-20-v2c2-on-v5-val`).
  - **Zigard 2.1 Open (`v2c1`, earlier public model, pre-release `v0.2.0`):** `runs/2026-12-18-xlsr-head-v2c1-oc-ens3` (packs `3` `OC-softmax` seeds into one `EnsembleHead` with validation-fixed z-score scaling over `3,840` commercial `val` rows; `calibration.json` fitted on `1,453` `val` reals under `g711_mulaw`).
  - **Zigard 2 Open (`v2c`, earlier public model, pre-release `v0.1.0`):** `runs/2026-12-03-xlsr-head-v2c` (`head.pt` SHA-256 `26278283ce2f...`, byte-identical to `runs/2026-12-03-xlsr-head-v2c-v4` because `--commercial-only` masks out all `9,734` non-commercial `IndicSynth` and `MLAAD` rows).
- **Licence status & training data:** **Zigard 2.2 Open** (`v2c2`) trains on `Kathbath`, `FLEURS`, `IndicVoices`, plus self-generated fakes from `Indic Parler-TTS`, `Chatterbox Multilingual`, `OpenVoice V2`, and **679** `Kokoro-82M` (`Apache-2.0`, `hexgrad/Kokoro-82M`) Hindi clips. **Zigard 2.1 Open** (`v2c1`) and **Zigard 2 Open** (`v2c`) use the same sources without `Kokoro-82M`. All three are suitable as the foundation for commercial deployment, subject to upstream attribution requirements (`docs/licences.md`).
- **Research preview — numbers are research results, not a commercial claim:** Every `Zigard 2.2 Open`, `Zigard 2.1 Open`, and `Zigard 2 Open` number in this card (and in [english-baseline.md](results/english-baseline.md) and [one-class.md](results/one-class.md)) is measured on test sets that include **MLAAD** and **IndicSynth** clones (`CC BY-NC 4.0`). MLAAD forbids any commercial use, evaluation included, so these numbers must not be used in sales, pilot or other commercial material. A commercial performance claim needs a re-test on commercially usable test data only.
- **Zigard 2.2 Open (`v2c2`) vs. Zigard 2.1 Open (`v2c1`) (`F37` / `F38`, `runs/2026-12-20-bootstrap-ci-v2c2`, `runs/2026-12-20-v2c2-pseudo-calls`):**
  - `test_unseen` *(excl. `mlaad/OmniVoice`, `clean / g711_mulaw / opus_nb`, identical clips)*: `4.53 / 4.53 / 5.63` → **`3.54 / 3.91 / 5.05 %`** (`Δ −1.00 / −0.63 / −0.58 pp`). Author approved shipping under the "no metric gets worse" rule; the stricter F36 gate misses on Opus (`CI −1.36 to +0.12`).
  - `test` *(seen tools)*: `4.83 / 5.68 / 5.62` → `3.59 / 5.36 / 4.96`.
  - `90` `g711_mulaw` pseudo calls: fakes caught **`69/70`** vs. `68/70` (`Voxtral` `9/10` vs. `8/10`); real calls **`20/20` likely real** vs. `18 + 2 unsure`.
- **Zigard 2.1 Open (`v2c1`) vs. Zigard 2 Open (`v2c`) (`runs/2026-12-18-bootstrap-ci-v2c1`, `runs/2026-12-18-v2c1-pseudo-calls/verdicts.csv`):**
  - `test_unseen` *(excl. `mlaad/OmniVoice`, `clean / g711_mulaw / opus_nb`)*: EER improves from **`6.01% / 6.74% / 8.68%`** (`v2c`, `FPR@5%FNR` `8.44% / 10.57% / 18.50%`) to **`4.53% / 4.53% / 5.63%`** (`v2c1`, `95% CIs` `[3.48, 5.61] / [3.61, 5.52] / [4.46, 6.77]`, paired `Δ = -1.47 / -2.21 / -3.05 pp`, all CIs strictly below `0`; `FPR@5%FNR` **`4.07% / 4.02% / 6.43%`**).
  - `test` *(seen commercial tools, `clean / g711_mulaw / opus_nb`)*: **`4.83% / 5.68% / 5.62%`** EER (`v2c1`, `FPR@5%FNR` `4.71% / 8.48% / 7.62%`) vs. `6.27% / 7.25% / 7.25%` (`v2c`).
  - `mlaad/Voxtral` *(never seen in commercial training)*: EER drops from `25.82% / 34.60% / 33.04%` (`v2c`) to **`15.39% / 21.44% / 20.88%`** (`v2c1`, `FPR@5%FNR` `27.85% / 47.63% / 48.35%`).
  - `90` simulated `~60 s` `g711_mulaw` pseudo-calls: both `v2c` and `v2c1` flag **`0/20`** real calls as `likely cloned` (`v2c1` returns `2/20` `unsure`, `18/20` `likely real` vs. `v2c`'s `20/20` `likely real`; the 90th-percentile validation `unsure` line expects `~10%`). On fake calls, both catch `60/60` on the other 6 unseen tools, and `v2c1` raises `mlaad/Voxtral` catches from `5/10` (`v2c`) to **`8/10`** (`68/70` total vs. `65/70`).

### 3. Real-World Recording Checks (`F22`, Zigard 2)

False-alarm rates on **real speakers** (`800` Hindi test clips under simulated everyday recording conditions + `400` real Indian-English clips from Svarah, never trained on):

| Recording Condition | Called Cloned (`likely_cloned`) | Can't Tell (`unsure`) |
|---|---:|---:|
| Hindi, uploaded as is | 2.2% | 6.5% |
| Hindi, phone voice memo (AAC) | 1.5% | 8.1% |
| Hindi, **noise suppression** | **4.1%** | 10.0% |
| Hindi, browser recorder (EQ + NS + AGC + MP3) | 3.6% | 9.6% |
| Indian English, uploaded as is | 3.5% | **18.2%** |
| Indian English, one-minute calls | 2.0% | 14.0% |

### 4. Trained-in-Domain Baselines & Score Fusion (`F30`–`F32`)

Evaluated on `hindi_v4.csv` (`clean` / `g711_mulaw` / `opus_nb`; `test_unseen` excludes `mlaad/OmniVoice`: `6,395` real / `4,125` fake clips; 1,000 speaker-cluster bootstrap resamples). Full tables: [docs/results/baselines.md](results/baselines.md).

| Model | `test` EER % (`clean / mulaw / opus`) | `test_unseen` EER % `[95% CI]` (`clean / mulaw / opus`, excl. OmniVoice) | Δ vs. Zigard 2 on `test_unseen` (pp) |
|---|---|---|---|
| **Zigard 2 (`v2`)** | **0.07 / 0.14 / 0.39** | **3.39 `[2.80, 4.15]` / 3.64 `[3.06, 4.37]` / 4.63 `[3.85, 5.47]`** | — |
| **Zigard 2 Open (`v2c`)** | 6.27 / 7.25 / 7.25 | 6.01 `[4.89, 7.05]` / 6.74 `[5.53, 7.81]` / 8.68 `[7.11, 10.15]` | +2.61 / +3.10 / +4.05 |
| **Fine-tuned AASIST (`aasist-ft`, `F31`)** | 2.94 / 4.11 / 5.10 | 12.32 `[10.79, 14.15]` / 15.61 `[13.78, 17.83]` / 17.48 `[15.49, 19.95]` | +8.93 / +11.97 / +12.85 |
| **LFCC-LCNN (`lfcc-lcnn`, `F30`)** | 3.33 / 5.42 / 6.78 | 16.70 `[14.34, 19.33]` / 21.53 `[18.56, 24.91]` / 24.55 `[22.10, 27.33]` | +13.31 / +17.89 / +19.92 |
| **Fusion `v2` + `aasist-ft` equal (`w=0.5`, `F32`)** | 0.20 / 0.26 / 0.46 | 4.30 `[3.58, 5.27]` / 5.19 `[4.43, 6.18]` / 6.40 `[5.47, 7.65]` | +0.90 / +1.55 / +1.77 |
| **Fusion `v2` + `aasist-ft` val-tuned (`w=0.6`, `F32`)** | 0.08 / 0.20 / 0.33 | 3.85 `[3.17, 4.64]` / 4.24 `[3.57, 5.09]` / 5.41 `[4.59, 6.46]` | +0.46 / +0.60 / +0.78 |

- **Baselines (`F30`–`F31`):** Both `lfcc-lcnn` (`runs/2026-12-17-lfcc-lcnn-v4`) and Kaggle fine-tuned `aasist-ft` (`runs/2026-12-18-aasist-ft-v4`) train on Zigard 2's exact clips and presets, yet lag **Zigard 2** by `+8.93` to `+19.92 pp` on unseen cloning tools (and lag **Zigard 2 Open** as well).
- **Fusion negative result (`F32`):** Because validation holds only seen tools where both `v2` and `aasist-ft` score low EER, validation-tuned score fusion (`w = 0.6`, `runs/2026-12-18-fusion-v2-aasist-val`) and equal fusion (`w = 0.5`, `runs/2026-12-18-fusion-v2-aasist-equal`) both worsen `test_unseen` EER across every preset (`g711_mulaw` and `opus_nb` 95% CIs strictly above `0`). Fusion is not shipped.

### 5. One-Class Loss (`OC-Softmax`, `F33`–`F34`) & End-to-End Fine-Tune (`F36`, Not Shipped)

Full tables: [docs/results/one-class.md](results/one-class.md).

- **One-class Zigard 2 (`F33`, mixed, not shipped):** Replacing BCE with `OC-softmax` (`runs/2026-12-18-xlsr-head-oc-v4`) sharply improves leave-one-tool-out (LOTO) generalisation (`runs/2026-12-18-oc-v4-loto-all/loto.csv`): mean LOTO EER drops `4.00 / 5.65 / 6.12 → 2.20 / 3.04 / 3.56%`, and held-out `mlaad/Voxtral` drops `26.38 / 37.36 / 38.93 → 11.09 / 17.69 / 17.58%` (`seed = 1`: `6.0 / 11.5 / 10.3%`). On `test_unseen` (excl. `mlaad/OmniVoice`), however, it is worse than `v2` (`4.30 / 5.24 / 5.04` vs. `3.39 / 3.64 / 4.63%`, `clean` and `g711_mulaw` CIs above `0`).
- **One-class Zigard 2 Open, 3-seed average (`F34`, positive; shipped as `v2c1` in `F35`):** Averaging 3 `OC-softmax` seeds trained with `--commercial-only` (`runs/2026-12-18-v2c-oc-ens3`) beats the 3-seed BCE average (`runs/2026-12-18-v2c-ens3`) on `test_unseen` (`5.92 / 6.27 / 8.02 → 4.56 / 4.51 / 5.67%`, paired `Δ = -1.36 / -1.76 / -2.36 pp`, all CIs below `0`) and on `mlaad/Voxtral` (`27.4 / 33.4 / 31.9 → 15.4 / 21.9 / 20.9%`). Single OC seeds are unstable (`seed = 1` worse than BCE everywhere despite lowest `val` EER), so the 3-seed ensemble is used.
- **End-to-end XLS-R fine-tune (`F36`, done 2026-12-20, not shipped):** Kaggle T4 × 2 fine-tune of XLS-R with the `OC-softmax` head on licence-clean data, warm-started from `v2c-oc` seed 0. **3-seed average on `test_unseen` (excl. `mlaad/OmniVoice`, same Kaggle audio):** **`3.37 / 3.97 / 4.34%`** vs. **`4.53 / 4.43 / 5.72%`** for Zigard 2.1 Open (`clean / g711_mulaw / opus_nb`; `Δ -1.17 [-2.14, -0.16] / -0.46 [-1.18, +0.38] / -1.38 [-2.23, -0.30]`). The `g711_mulaw` confidence interval crosses `0`, and **2 of 3 seeds are worse on `g711_mulaw`** (`s0`: `3.37 / 3.95 / 4.44%`, `s1`: `5.19 / 5.96 / 5.53%`, `s2`: `4.90 / 7.61 / 6.71%`). Seen-tools `test` improves for every seed (`avg 2.74 / 4.70 / 4.83%` vs. `4.83 / 5.75 / 5.68%`), so fine-tuning fits the training tools better without reliably generalising to new ones; validation (seen tools, saturated near `0%`) cannot tell the good seed from the bad ones. **Verdict: NOT shipped, Zigard 2.1 Open stays** (`runs/2026-12-20-bootstrap-ci-ft-avg3`).

---

## Known Failures, Caveats & Limitations

1. **Brand-new unseen cloning tools can slip through:** When `mlaad/Voxtral` is held out completely from training (LOTO), **Zigard 2** scores **`26.38% / 37.36% / 38.93%` EER** (`59.09% / 82.46% / 84.83%` `FPR@5%FNR`), showing that unseen new architectures outside training still miss ~26–39% at EER ([docs/results/f21-results.md](results/f21-results.md)).
2. **Known regression on `indicf5_own`:** Adding `mlaad/Voxtral` to training raised held-out `indicf5_own` EER from `5.67%–6.82%` (**Zigard 2 Preview**) to **`7.94%–8.63%`** (**Zigard 2**; `7.5%–10.2%` across 3 seeds), though all `10/10` `indicf5_own` `~60 s` pseudo-calls were still caught.
3. **Browser noise suppression & Indian English:** Browser-style noise suppression nearly doubles false `"cloned"` answers on real Hindi clips (**4.1%** vs. **2.2%** baseline), and Indian English comes back `"can't tell"` **18.2%** of the time on clean uploads (**14.0%** on one-minute calls) because the model has no English training data (`F16` and `F22-aug` are parked, not planned).
4. **Small call-level sample size:** `0/20` false alarms on `~60 s` Hindi pseudo-calls still allows a true call-level false-alarm rate up to **~14%** (95% statistical upper bound).
5. **Non-commercial licence boundary on Zigard 2:** `IndicSynth` and `MLAAD` restrict **Zigard 2** (`v2`), **Zigard 2 Preview**, and **Zigard 1** (`v1`) to non-commercial research (`CC BY-NC 4.0`). Commercial deployments must use or build upon **Zigard 2.2 Open** (`v2c2`), **Zigard 2.1 Open** (`v2c1`), or **Zigard 2 Open** (`v2c`). Mobile AMR-NB/WB codecs remain untested.

---

## Unpublished Candidate: Larger Model

A larger, slower model (**Zigard 2.2 Open Large**, internal ID `v2c2l`, built on the frozen `facebook/wav2vec2-xls-r-1b` encoder, `Apache-2.0`) exists in the repository as an **unpublished candidate** for checking recordings after a call rather than live-call screening. It uses the same licence-clean training recipe as **Zigard 2.2 Open** (`v2c2`).

- **Status:** Research preview only; **not published** and awaiting the author's approval. **Zigard 2.2 Open** (`v2c2`) remains the current public licence-clean release.
- **Details:** No metrics or claims are included in this card while the model remains unpublished; see [docs/results/larger-model.md](results/larger-model.md) for the research notes.

---

## Earlier Model: Zigard 1 (`v1`)

> Historical record for **Zigard 1** (`runs/2026-12-02-xlsr-head-v1`), trained on `data/manifests/hindi_v2.csv` (Kathbath + FLEURS real Hindi speech; IndicSynth + MLAAD fakes; `16,958` clips).

### 1. Seen vs. Held-Out Cloners (`hindi_v2.csv`, Zigard 1 vs. `v0` & Zero-Shot AASIST on `hindi_v1.csv`)

| Split | Condition | AASIST EER (`hindi_v1`, %) | Zigard v0 EER (`hindi_v1`, %) | Zigard 1 EER (`hindi_v2`, %) | Zigard 1 FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|
| `test` (seen cloners) | Phone-channel mean (`g711_mulaw`, `opus_nb`) | 49.59 | 0.70 | **0.28** | **0.00** |
| `test` (seen cloners) | Phone-channel mean (all 5 codecs) | — | 0.80 | **0.38** | **0.00** |
| `test` (seen cloners) | `clean` | 65.69 | 0.70 | **0.28** | **0.00** |
| `test_unseen` (held-out) | Phone-channel mean (`g711_mulaw`, `opus_nb`) | 62.58 | 8.13 | **7.79** | **12.68** |
| `test_unseen` (held-out) | Phone-channel mean (all 5 codecs) | — | 8.43 | **7.61** | **12.23** |
| `test_unseen` (held-out) | `clean` | 74.68 | 6.72 | **7.12** | **10.52** |

- **Seen-tool `test` EER (`runs/2026-12-02-xlsr-head-v1/metrics.csv`):** **`0.28%`** on `clean`, `g711_mulaw`, `g722`, and `opus_nb`, **`0.38%`** on `g711_alaw`, and **`0.70%`** on `g711_mulaw_noisy` (`0.00%` `FPR@5%FNR` across all 6 presets).
- **Per-unseen-tool 5-codec phone-channel mean EER (Zigard 1):** `mlaad/IndicF5` **1.44%**, `mlaad/VoxCPM2` **2.14%**, `freevc24` **2.86%**, `mlaad/tts_models_multilingual_multi-dataset_bark` **6.00%**, **`mlaad/Voxtral` 15.81%** (`17.11%` under `opus_nb`, `16.62%` under `g711_mulaw_noisy`).
- **Sanity controls:**
  - `duration_only_eer` (`data/manifests/duration_control_v2.csv`): `48.55%` (`test`, `n = 2,136`) / `37.26%` (`test_unseen`, `n = 5,725`) — clip length is at most a weak cue.
  - AASIST unpreprocessed `raw` control (`hindi_v1.csv`): `52.23%` (`test`) / `69.92%` (`test_unseen`) EER.

### 2. Second Real-Source & Before/After Ablation (`hindi_v2.csv`, Runs A → B → C)

Evaluated on matched splits (`runs/2026-12-02-v12-before-after/before_after_wide.csv`; full report in [docs/results/v1-results.md](results/v1-results.md)):

| Split | Preset | Real Source | Run A `v0-pp1` EER (%) | Run B `v0-pp2` EER (%) | Run C `v1-pp2` EER (%) | Δ `B → C` (pp) |
|---|---|---|---:|---:|---:|---:|
| `test` | `clean` / `g711_mulaw` / `opus_nb` | `fleurs` | 0.27 / 0.22 / 0.49 | 0.27 / 0.22 / 0.49 | **0.00 / 0.05 / 0.22** | -0.27 / -0.17 / -0.27 |
| `test` | `clean` / `g711_mulaw` / `opus_nb` | `kathbath` | 0.70 / 0.70 / 0.70 | 0.70 / 0.87 / 0.58 | **0.41 / 0.41 / 0.41** | -0.29 / -0.46 / -0.17 |
| `test_unseen` | `clean` / `g711_mulaw` / `opus_nb` | `fleurs` | 9.20 / 10.46 / 11.14 | 9.20 / 10.46 / 11.14 | **7.45 / 7.74 / 8.49** | **-1.75 / -2.72 / -2.65** |
| `test_unseen` | `clean` / `g711_mulaw` / `opus_nb` | `kathbath` | 6.72 / 7.98 / 8.29 | 6.86 / 8.02 / 8.56 | **6.69 / 7.15 / 7.72** | **-0.17 / -0.86 / -0.84** |

- **Bit-depth cue tested and ruled out (`A → B`):** Quantising all clips to 16-bit (`PREPROCESS_VERSION = 2`) changed EER by `≤ 0.273 pp` per source (`≤ 0.276 pp` overall), ruling out 24-bit Kathbath reals vs. 16-bit fakes as a cue.
- **Note on bundled changes (`B → C`):** Zigard 1 combined FLEURS in training, the 16-bit feature cache, and `val_loss` early stopping (epoch `3`). Error analysis on `v0` missed `mlaad/Voxtral` clips is in [04_voxtral_errors.ipynb](../notebooks/04_voxtral_errors.ipynb).
