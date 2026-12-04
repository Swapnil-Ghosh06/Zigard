# Zigard Model Card

> **Status:** **Zigard v1** (`runs/2026-12-02-xlsr-head-v1`), trained on `data/manifests/hindi_v2.csv` (Kathbath + FLEURS Hindi reals, 16-bit preprocessing `PREPROCESS_VERSION = 2`). Research prototype only; **non-commercial licence limits apply**.
>
> **Product naming:** Display names use versioned tiers while keeping internal API IDs (`v1`, `v2`, `v2c`) and run folders unchanged — **Zigard 1** (`v1`), **Zigard 2 Preview** (`v2` F13), **Zigard 2** (`v2` current default, F21), and **Zigard 2 Open** (`v2c`, licence-clean commercial-data tier); next milestones: **Zigard 2.5**, then **Zigard 3**.
>
> **Developed by:** Swapnil Ghosh ([@Swapnil-Ghosh06](https://github.com/Swapnil-Ghosh06)). Data pipeline, generated cloned-voice data, training, calibration and evaluation were all run by the author on their own machine; the XLS-R backbone (Apache-2.0) is used frozen.

---

## Model Details

- **Model name:** Zigard (`v1`: frozen `facebook/wav2vec2-xls-r-300m` + `LayerWeightedHead`)
- **Task:** Binary voice anti-spoofing / deepfake detection for Indian phone-call audio (`1` = cloned/synthetic, `0` = real `bonafide`; higher logit = more likely cloned).
- **Architecture:**
  - **Encoder (frozen):** `facebook/wav2vec2-xls-r-300m` (~300M parameters, Apache 2.0), keeping all **25** hidden states (CNN output + 24 Transformer layers), pooled over time as `mean || std` (`2048-D` per layer).
  - **Trainable head (`LayerWeightedHead`):** `524,826` trainable parameters — softmax layer weights (`25`), `Linear(2048, 256)` + `ReLU` + `Dropout(0.2)` + `Linear(256, 1)`, plus training-set per-`(layer, dim)` standardization buffers (`102,400` values).
- **Input preprocessing (`zigard.data.audio.load_clip`):** Mono `16 kHz` `float32`, quantised to 16-bit (`quantize_16bit`, `PREPROCESS_VERSION = 2`) before resampling, leading/trailing silence trimmed (`40 dB`), Kaiser band-limited (~`6.7 kHz`), peak-normalised to `0.95`, evaluated on **onset-aligned 4 s crops** (`clips < 4.0 s` post-trim dropped from manifests; training adds random crop offsets + random phone codec per epoch).
- **Output:** Uncalibrated real-valued fake-likelihood logit (`scores` are not probabilities yet; calibrated operating thresholds/verdicts are planned in `F18`).

---

## Intended Use & Out-of-Scope Uses

### Intended Use
- Research benchmarking and portfolio evaluation of synthetic voice detection across realistic telephony codecs (`clean`, `g711_mulaw`, `g711_alaw`, `opus_nb`, `g722`, `g711_mulaw_noisy`), including generalisation to **unseen cloning architectures**.
- Target languages: **Hindi** (`v0`/`v1`), with **Indian English** (`Svarah`, `F16`) planned next.

### Out-of-Scope / Prohibited Uses
- **Commercial or paid deployment:** Prohibited under the `CC BY-NC 4.0` licences of IndicSynth and MLAAD. A commercial release requires retraining solely on permissively licensed data.
- **Automated decision-making about people:** Do **not** use uncalibrated research logits to block accounts, deny banking access, or accuse callers without human verification and domain calibration.
- **Other languages or live PSTN/AMR calls:** Not trained or evaluated on non-Hindi speech yet, nor tested against mobile AMR-NB/AMR-WB codecs.

---

## Training & Evaluation Data (`data/manifests/hindi_v2.csv`)

| Dataset | Role | Clips (`v1`) | Licence | Commercial OK |
|---|---|---:|---|---|
| **Kathbath** (AI4Bharat, Hindi) | Real (`bonafide`) | `3,361` unique | `CC0` / `CC BY 4.0` | Yes (with attribution) |
| **FLEURS** (Google, `hi_in`) | Real (`bonafide`, added in `F12`) | `2,751` unique | `CC BY 4.0` | Yes (with attribution) |
| **IndicSynth** (Hindi) | Fakes (`xtts_v2` train/test; `freevc24` held-out) | `1,855` unique | `CC BY-NC 4.0` | **No** |
| **MLAAD v9** (`fake/hi/`) | Fakes (`5` seen + `4` held-out TTS tools) | `7,879` unique | `CC BY-NC 4.0` | **No** |

- **Speaker & system isolation:** No Kathbath/IndicSynth speaker appears in more than one split; MLAAD text-file speaker groups stay disjoint across splits; FLEURS splits map 1-to-1 (`train`, `validation` → `val`, `test` → `test` + `test_unseen`).
- **Held-out cloning systems (`test_unseen` only):** `freevc24` (VC), `mlaad/IndicF5`, `mlaad/VoxCPM2`, `mlaad/Voxtral`, and `mlaad/tts_models_multilingual_multi-dataset_bark`.

---

## Quantitative Evaluation (`Zigard v1`)

### 1. Seen vs. Held-Out Cloners (`hindi_v2.csv`, Zigard v1 vs. `v0` & Zero-Shot AASIST on `hindi_v1.csv`)

| Split | Condition | AASIST EER (`hindi_v1`, %) | Zigard v0 EER (`hindi_v1`, %) | Zigard v1 EER (`hindi_v2`, %) | Zigard v1 FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|
| `test` (seen cloners) | Phone-channel mean (`g711_mulaw`, `opus_nb`) | 49.59 | 0.70 | **0.28** | **0.00** |
| `test` (seen cloners) | Phone-channel mean (all 5 codecs) | — | 0.80 | **0.38** | **0.00** |
| `test` (seen cloners) | `clean` | 65.69 | 0.70 | **0.28** | **0.00** |
| `test_unseen` (held-out) | Phone-channel mean (`g711_mulaw`, `opus_nb`) | 62.58 | 8.13 | **7.79** | **12.68** |
| `test_unseen` (held-out) | Phone-channel mean (all 5 codecs) | — | 8.43 | **7.61** | **12.23** |
| `test_unseen` (held-out) | `clean` | 74.68 | 6.72 | **7.12** | **10.52** |

- **Seen-tool `test` EER (`runs/2026-12-02-xlsr-head-v1/metrics.csv`):** **`0.28%`** on `clean`, `g711_mulaw`, `g722`, and `opus_nb`, **`0.38%`** on `g711_alaw`, and **`0.70%`** on `g711_mulaw_noisy` (`0.00%` `FPR@5%FNR` across all 6 presets).
- **Per-unseen-tool 5-codec phone-channel mean EER (v1):** `mlaad/IndicF5` **1.44%**, `mlaad/VoxCPM2` **2.14%**, `freevc24` **2.86%**, `mlaad/tts_models_multilingual_multi-dataset_bark` **6.00%**, **`mlaad/Voxtral` 15.81%** (`17.11%` under `opus_nb`, `16.62%` under `g711_mulaw_noisy`).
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

- **`A → B` (bit depth only):** EER changed by `≤ 0.273 pp` per source (`≤ 0.276 pp` overall), ruling out 24-bit vs. 16-bit quantisation as a cue.
- **`B → C` (three bundled changes, not separated):** `v1` combines (1) FLEURS in training, (2) the 16-bit feature cache, and (3) `val_loss` early stopping (best epoch `3`, `val_loss = 0.002108`, `val_eer = 0.00%`). Because FLEURS is a **seen** real source for `v1`, its larger `test_unseen` gain (`-1.75` to `-2.72 pp`) vs. Kathbath (`-0.17` to `-0.86 pp`) is partly expected. Seen-tool `test` EER is under `0.5%` everywhere (`0.00%–0.41%`).

---

## Known Failures, Caveats & Limitations

1. **Held-out TTS weaknesses (`mlaad/Voxtral` & `bark`) and noisy calls:** Performance degrades sharpest on `mlaad/Voxtral` (`15.81%` 5-codec phone mean EER; `17.11%` on `opus_nb`, `16.62%` on `g711_mulaw_noisy`) and `bark` (`6.00%`). Error analysis on `v0` in [04_voxtral_errors.ipynb](../notebooks/04_voxtral_errors.ipynb) shows Voxtral misses (`74.14%` FNR at the `v0` seen-test threshold `2.254`) concentrate in louder (`~ -15.7 dBFS` raw RMS), dense speech (`~9.2%` near-silence vs. `~21.9%` for caught clips).
2. **Optimistic seen-tool validation/test metrics:** `v1` validation reached `0.00%` `val_eer` at epoch `0` and again at its best-`val_loss` checkpoint (epoch `3`), and `test` shares both real corpora (Kathbath + FLEURS) and seen cloners with training (`0.28%–0.70%` EER is optimistic relative to `test_unseen` `6.91%–8.09%`).
3. **Bit-depth cue tested and ruled out:** Bit depth (24-bit Kathbath reals vs. 16-bit fakes) was tested and ruled out: rounding all clips to 16-bit (`PREPROCESS_VERSION = 2`) changed EER by **≤ 0.28 percentage points** across every split, preset, and real source (`zigard-v0-pp1` vs. `zigard-v0-pp2`). Preprocessing now rounds every clip to 16-bit regardless.
4. **Uncalibrated scores & fixed 4 s window:** Thresholds shift substantially between seen cloners and `mlaad/Voxtral`; calibration (`F18`) and chunked long-audio scoring (`F19`) are pending.
5. **Non-commercial licensing & missing mobile AMR:** `IndicSynth` and `MLAAD` restrict trained models to **non-commercial research (`CC BY-NC 4.0`)**; see [docs/licences.md](licences.md). Mobile AMR-NB/WB codecs are not yet included.
6. **New unseen tools like Voxtral (`v2` F21 demo default):** Even though training on `mlaad/Voxtral` cuts its seen-tool `test` EER to `0.00%–0.52%`, new tools like Voxtral that were **never seen in training** still show **`26.38%–38.93%` EER** (`59.09%–84.83%` `FPR@5%FNR`) — i.e., missed ~26–39% of the time at EER — and held-out `indicf5_own` regressed from `5.67%–6.82%` to `7.94%–8.63%` EER ([docs/results/f21-results.md](results/f21-results.md)).
