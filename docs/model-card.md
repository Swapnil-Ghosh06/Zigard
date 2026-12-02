# Zigard Model Card

> **Status:** Draft for **Zigard v0** (`runs/2026-12-01-xlsr-head-v0`) — **numbers marked to update after v1** (`hindi_v2` + 16-bit preprocessing + FLEURS training). Research prototype only; **non-commercial licence limits apply**.

---

## Model Details

- **Model name:** Zigard (`v0`: frozen `facebook/wav2vec2-xls-r-300m` + `LayerWeightedHead`)
- **Task:** Binary voice anti-spoofing / deepfake detection for Indian phone-call audio (`1` = cloned/synthetic, `0` = real `bonafide`; higher logit = more likely cloned).
- **Architecture:**
  - **Encoder (frozen):** `facebook/wav2vec2-xls-r-300m` (~300M parameters, Apache 2.0), keeping all **25** hidden states (CNN output + 24 Transformer layers), pooled over time as `mean || std` (`2048-D` per layer).
  - **Trainable head (`LayerWeightedHead`):** `524,826` trainable parameters — softmax layer weights (`25`), `Linear(2048, 256)` + `ReLU` + `Dropout(0.2)` + `Linear(256, 1)`, plus training-set per-`(layer, dim)` standardization buffers (`102,400` values).
- **Input preprocessing (`zigard.data.audio.load_clip`):** Mono `16 kHz` `float32`, leading/trailing silence trimmed (`40 dB`), Kaiser band-limited (~`6.7 kHz`), peak-normalised to `0.95`, evaluated on **onset-aligned 4 s crops** (`clips < 4.0 s` post-trim dropped from manifests; training adds random crop offsets + random phone codec per epoch).
  - *Note:* `v0` was trained under `PREPROCESS_VERSION = 1` (pre-16-bit rounding); `PREPROCESS_VERSION = 2` adds `quantize_16bit` (`v1` retraining in progress).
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

## Training & Evaluation Data

| Dataset | Role | Clips (`v0` / `v1`) | Licence | Commercial OK |
|---|---|---:|---|---|
| **Kathbath** (AI4Bharat, Hindi) | Real (`bonafide`) | `3,361` unique (`v0` & `v1`) | `CC0` / `CC BY 4.0` | Yes (with attribution) |
| **FLEURS** (Google, `hi_in`) | Real (`bonafide`, added in `F12`) | `0` (`v0`) / `2,751` unique (`v1`) | `CC BY 4.0` | Yes (with attribution) |
| **IndicSynth** (Hindi) | Fakes (`xtts_v2` train/test; `freevc24` held-out) | `1,855` unique | `CC BY-NC 4.0` | **No** |
| **MLAAD v9** (`fake/hi/`) | Fakes (`5` seen + `4` held-out TTS tools) | `7,879` unique | `CC BY-NC 4.0` | **No** |

- **Speaker & system isolation:** No Kathbath/IndicSynth speaker appears in more than one split; MLAAD text-file speaker groups stay disjoint across splits; FLEURS splits map 1-to-1 (`train`, `validation` → `val`, `test` → `test` + `test_unseen`).
- **Held-out cloning systems (`test_unseen` only):** `freevc24` (VC), `mlaad/IndicF5`, `mlaad/VoxCPM2`, `mlaad/Voxtral`, and `mlaad/tts_models_multilingual_multi-dataset_bark`.

---

## Quantitative Evaluation *(v0 Numbers — to Update After v1)*

### 1. Seen vs. Held-Out Cloners (`hindi_v1.csv`, v0 Head vs. Zero-Shot AASIST)

| Split | Condition | AASIST EER (%) | Zigard v0 EER (%) *(to update after v1)* | Zigard v0 FPR@5%FNR (%) *(to update after v1)* |
|---|---|---:|---:|---:|
| `test` (seen cloners) | Phone-channel mean (`g711_mulaw`, `opus_nb`) | 49.59 | **0.70** | 0.00 |
| `test` (seen cloners) | Phone-channel mean (all 5 codecs) | — | **0.80** | 0.03 |
| `test` (seen cloners) | `clean` | 65.69 | **0.70** | 0.00 |
| `test_unseen` (held-out) | Phone-channel mean (`g711_mulaw`, `opus_nb`) | 62.58 | **8.13** | 15.38 |
| `test_unseen` (held-out) | Phone-channel mean (all 5 codecs) | — | **8.43** | 16.22 |
| `test_unseen` (held-out) | `clean` | 74.68 | **6.72** | 9.16 |

- **Per-unseen-tool phone-channel mean EER (v0, *to update after v1*):** `mlaad/IndicF5` **1.92%**, `mlaad/VoxCPM2` **2.87%**, `freevc24` **3.61%**, `mlaad/tts_models_multilingual_multi-dataset_bark` **8.72%**, **`mlaad/Voxtral` 17.52%** (`22.87%` under `g711_mulaw_noisy`).
- **Sanity controls:**
  - `duration_only_eer`: `38.65%` (`test`) / `29.16%` (`test_unseen`).
  - AASIST unpreprocessed `raw` control: `52.23%` (`test`) / `69.92%` (`test_unseen`) EER (still worse than chance).

### 2. Second Real-Source Check — Run A (`hindi_v2.csv`, v0 Model + Preprocessing v1 — *to Update After v1*)

Evaluated zero-shot on unseen **FLEURS `hi_in`** reals vs. **Kathbath** reals (`runs/2026-12-02-zigard-v0-pp1/metrics_by_real_source.csv`):

| Split | Preset (`clean` / `g711_mulaw` / `opus_nb`) | FLEURS EER (%) *(to update after v1)* | Kathbath EER (%) *(to update after v1)* | Difference (FLEURS − Kathbath) |
|---|---|---:|---:|---:|
| `test` (seen cloners) | `clean` / `g711_mulaw` / `opus_nb` | **0.27 / 0.22 / 0.49** | 0.70 / 0.70 / 0.70 | −0.43 to −0.21 pp |
| `test_unseen` (held-out cloners) | `clean` / `g711_mulaw` / `opus_nb` | **9.20 / 10.46 / 11.14** | 6.72 / 7.98 / 8.29 | **+2.48 to +2.85 pp (~2.5 pts worse)** |

**Interpretation:** Even though v0 had never seen a FLEURS clip in training, FLEURS real clips score **fine on seen cloners** (`0.22%–0.49%` EER), showing v0 did **not** merely learn "Kathbath = real". However, on **unseen cloning tools**, FLEURS EER is **~2.5 percentage points worse** than Kathbath (`9.2%–11.1%` vs. `6.7%–8.3%`, with `FPR@5%FNR` rising to `16.7%–31.0%`), indicating a residual corpus effect that `v1` (16-bit rounding + FLEURS training) is designed to test and reduce.

---

## Known Failures, Caveats & Limitations

1. **Held-out TTS weaknesses (`mlaad/Voxtral` & `bark`) and noisy calls:** Performance degrades sharpest on `mlaad/Voxtral` (`17.52%` phone mean EER; `22.87%` on `g711_mulaw_noisy`, 15 dB SNR) and `bark` (`8.72%`). Error analysis in [04_voxtral_errors.ipynb](../notebooks/04_voxtral_errors.ipynb) shows Voxtral misses (`74.14%` FNR at the seen-test threshold `2.254`) concentrate in louder (`~ -15.7 dBFS` raw RMS), dense speech (`~9.2%` near-silence vs. `~21.9%` for caught clips).
2. **Optimistic seen-tool validation/test metrics:** `v0` validation EER hit `0.00%` at epoch 1 (`history.csv`), and `test` shares both real corpus (Kathbath) and seen cloners with training (`0.58%–1.16%` EER is optimistic).
3. **Bit-depth cue tested and ruled out:** Bit depth (24-bit Kathbath reals vs. 16-bit fakes) was tested and ruled out: rounding all clips to 16-bit (`PREPROCESS_VERSION = 2`) changed EER by **≤ 0.28 percentage points** across every split, preset, and real source (`zigard-v0-pp1` vs. `zigard-v0-pp2`). Preprocessing now rounds every clip to 16-bit regardless.
4. **Uncalibrated scores & fixed 4 s window:** Thresholds shift substantially between seen cloners and `mlaad/Voxtral`; calibration (`F18`) and chunked long-audio scoring (`F19`) are pending.
5. **Non-commercial licensing & missing mobile AMR:** `IndicSynth` and `MLAAD` restrict trained models to **non-commercial research (`CC BY-NC 4.0`)**; see [docs/licences.md](licences.md). Mobile AMR-NB/WB codecs are not yet included.
