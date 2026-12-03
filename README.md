<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results/assets/zigard_logo_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/results/assets/zigard_logo.svg" />
  <img src="docs/results/assets/zigard_logo.svg" width="76" alt="Zigard logo" />
</picture>

# Zigard :)

**Detecting cloned voices in Indian phone-call audio.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![Tests](https://img.shields.io/badge/pytest-163%20passing-16a34a)](#conventions-provenance--testing)
[![Model](https://img.shields.io/badge/model-Zigard%20v1%20(XLS--R%20300M)-0f172a)](docs/model-card.md)
[![Status](https://img.shields.io/badge/status-research%20prototype%20(CC%20BY--NC)-d97706)](docs/licences.md)

[Demo & Live Scoring](#demo--live-scoring) · [Results & Graphs](#results--diagnostics) · [Architecture](#how-it-works) · [Datasets & Licences](#datasets-and-licences) · [Pipeline](#setup--end-to-end-pipeline) · [Python & CLI](#using-zigard-from-python--cli) · [Pilot Brief](docs/pitch/one-pager.md)

</div>

Zigard is a speech anti-spoofing detector built for Indian telephony audio. It takes a recording of a voice call, standardises format and bandwidth so dataset artefacts cannot leak, simulates narrowband phone codecs (`G.711 μ-law/A-law`, `Opus`, `G.722`), and scores how likely it is that the voice is synthetic (text-to-speech or voice conversion) rather than a real human speaker. **v1** targets **Hindi**, with **v2 / v2-commercial** (`F13`) expanding speaker and tool diversity and **Indian English** (`F16`) planned next.

Most public deepfake-voice detectors are trained on studio-quality English. Fraud calls in India are neither: they are spoken in Indian languages and arrive through lossy 8 kHz telephony channels that strip away the high-frequency cues studio detectors rely on. In our benchmark, an off-the-shelf English detector (**AASIST**, ASVspoof 2019 LA) scores **49.6%–74.7% EER** on Hindi phone calls — around or worse than random chance — while **Zigard v1** reaches **0.28%–0.70% EER** on seen cloning tools and **6.91%–8.09% EER** across all six presets on **held-out cloning systems never seen in training**.

| Metric | Seen Cloners (`test`, 6 presets) | Held-Out Cloners (`test_unseen`, 6 presets) | Whole-Call Check (`~60 s`) | Automated Tests |
|---|---|---|---|---|
| **Zigard v1** | **0.28%–0.70% EER** (`0.00%` FPR@5%FNR) | **6.91%–8.09% EER** (`10.16%–13.40%` FPR@5%FNR) | **100%** unseen fakes caught · **12%** real false alarms | **163 passing** |

> **Status:** research prototype, not a commercial product. `v1` relies on `CC BY-NC 4.0` synthetic datasets ([IndicSynth](https://huggingface.co/datasets/vdivyasharma/IndicSynth) and [MLAAD](https://huggingface.co/datasets/mueller91/MLAAD)) and must not be deployed commercially or used to make automated decisions about real people. See [Datasets and licences](#datasets-and-licences), [Model card](docs/model-card.md), and the [Pilot one-pager](docs/pitch/one-pager.md).

---

## Contents

- [Demo & live scoring](#demo--live-scoring)
- [Results & diagnostics](#results--diagnostics)
  - [1. Zero-shot English AASIST vs. Zigard v0](#1-zero-shot-english-aasist-vs-zigard-v0)
  - [2. Zigard v1 across all 6 phone presets & before/after ablation (F12)](#2-zigard-v1-across-all-6-phone-presets--beforeafter-ablation-f12)
  - [3. Per-unseen-system performance, training curve & layer weights](#3-per-unseen-system-performance-training-curve--layer-weights)
  - [4. Real-speech false-alarm analysis (A15) & whole-call demo check](#4-real-speech-false-alarm-analysis-a15--whole-call-demo-check)
- [How it works](#how-it-works)
- [Shortcut checks (confounds)](#shortcut-checks-confounds)
- [Datasets and licences](#datasets-and-licences)
- [Repository layout & notebooks](#repository-layout--notebooks)
- [Setup & end-to-end pipeline](#setup--end-to-end-pipeline)
- [Using Zigard from Python & CLI](#using-zigard-from-python--cli)
- [Conventions, provenance & testing](#conventions-provenance--testing)
- [How the work is organised](#how-the-work-is-organised)
- [Known limitations & roadmap](#known-limitations--roadmap)

---

## Demo & live scoring

![Zigard Gradio web demo showing real Hindi speech scored Likely Real, cloned speech scored Likely Cloned, calibrated percentile bar, score-colored 4 s timeline, and top 3 suspicious time ranges](docs/results/assets/zigard_demo.gif)

```bash
uv run python demo/app.py
```

### Interface gallery (`demo/app.py`)

| Initial Studio View (`0:00`) | Authentic Real Call (`Likely Real`, `10.8%`) |
|---|---|
| ![Empty Gradio studio view with halftone waveform](docs/results/assets/demo_screenshot_empty.png) | ![Real Hindi clip scored Likely Real at 10.8th percentile](docs/results/assets/demo_screenshot_real.png) |

| Synthetic Clone (`Likely Cloned`, `~100%`) | Multi-Window Timeline & Suspicious Ranges (`A17`) |
|---|---|
| ![Cloned Hindi clip scored Likely Cloned with red 4 s bars](docs/results/assets/demo_screenshot_cloned.png) | ![Mixed 22.4 s timeline showing green real, grey skipped, amber unsure, and red cloned bars plus top 3 suspicious ranges](docs/results/assets/demo_screenshot_timeline.png) |

The Gradio interface ([demo/app.py](demo/app.py)) wraps `zigard.predict.Predictor` on `runs/2026-12-02-xlsr-head-v1` and handles recordings of any length (`≥ 1 s` speech after silence trimming):

- **Windowed scoring (`F19`):** Audio is split into non-overlapping **4 s** windows; any leftover tail becomes the recording's final 4 s window (overlapping the previous window rather than tiling short tails, which causes false alarms on real voices). Windows with `< 50%` speech frames (`MIN_SPEECH_FRACTION = 0.5`, `SILENCE_FLOOR_DB = -60.0`) are marked **Not speech** and skipped. The recording score is `max(speech_window_scores)`.
- **Length-calibrated verdict (`F18`):** Using the empirical distribution of validation real-call window scores stored in `calibration.json` (tied to `head.pt` SHA-256 and `PREPROCESS_VERSION`), Zigard computes `100 * F(score)^k` where `k` is the number of scored speech windows — estimating how many real recordings of equal speech length would score lower:
  - **Likely Real:** `< 90%`
  - **Unsure:** `90% – 99%`
  - **Likely Cloned:** `≥ 99%` (flags ~1% tail of validation real windows)
- **Call timeline & suspicious ranges (`A17`):** Displays one flat bar per 4 s window colored continuously by score (green → amber → orange → red; grey for skipped non-speech) and lists the **top 3 most suspicious time ranges** (`m:ss–m:ss` + logit) plus a chronological window ledger.

---

## Results & diagnostics

Full tables and narrative write-ups live in [docs/results/v1-results.md](docs/results/v1-results.md) (`v1` + `F12` ablation) and [docs/results/first-results.md](docs/results/first-results.md) (`v0` + AASIST baseline). Lower is better for both **EER** (equal error rate) and **FPR @ 5% FNR** (false-alarm rate when catching 95% of fakes).

### 1. Zero-shot English AASIST vs. Zigard v0

![AASIST zero-shot vs Zigard v0 on matched presets and Zigard v0 EER by held-out cloning tool](docs/results/assets/zigard_v0_results.png)

On `hindi_v1` (`699` Kathbath real test clips; `1,024` seen-tool and `4,613` held-out unseen-tool fakes), zero-shot English **AASIST** (`clovaai/aasist`) performs around or worse than chance on Hindi audio — even on its own unpreprocessed input recipe (`52.23%` `test` / `69.92%` `test_unseen` EER under `--raw-control`):

| Split | Condition | AASIST EER | Zigard v0 EER | Zigard v1 EER | Zigard v1 FPR @ 5% FNR |
|---|---|---:|---:|---:|---:|
| `test` (seen cloners) | `clean` | 65.69% | 0.70% | **0.28%** | **0.00%** |
| `test` (seen cloners) | phone mean (`g711_mulaw`, `opus_nb`) | 49.59% | 0.70% | **0.28%** | **0.00%** |
| `test_unseen` (held-out) | `clean` | 74.68% | 6.72% | **7.12%** | **10.52%** |
| `test_unseen` (held-out) | phone mean (`g711_mulaw`, `opus_nb`) | 62.58% | 8.13% | **7.79%** | **12.68%** |

*(Note: `v0` and `AASIST` above were evaluated on `hindi_v1.csv` with `699` Kathbath reals; `v1` was evaluated on `hindi_v2.csv` with `1,112` Kathbath + FLEURS reals. See the matched `hindi_v2` ablation below.)*

---

### 2. Zigard v1 across all 6 phone presets & before/after ablation (F12)

![Zigard v1 EER across all 6 phone presets and before/after ablation on held-out cloners](docs/results/assets/zigard_v1_results.png)

**All 6 phone presets on `hindi_v2`** (`runs/2026-12-02-xlsr-head-v1/metrics.csv`, `1,112` real clips = `699` Kathbath + `413` FLEURS; `1,024` seen fakes; `4,613` held-out fakes):

| Preset | `test` EER (seen) | `test` FPR@5%FNR | `test_unseen` EER (held-out) | `test_unseen` FPR@5%FNR |
|---|---:|---:|---:|---:|
| `clean` (16 kHz, no codec) | **0.28%** | 0.00% | **7.12%** | 10.52% |
| `g722` (16 kHz wideband) | **0.28%** | 0.00% | **6.91%** | 10.16% |
| `g711_mulaw` (8 kHz PSTN/VoIP) | **0.28%** | 0.00% | **7.48%** | 11.96% |
| `g711_alaw` (8 kHz PSTN) | **0.38%** | 0.00% | **7.55%** | 12.41% |
| `opus_nb` (8 kHz, 12 kbps) | **0.28%** | 0.00% | **8.09%** | 13.40% |
| `g711_mulaw_noisy` (8 kHz + 15 dB SNR) | **0.70%** | 0.00% | **8.00%** | 13.22% |
| **5-codec phone mean** | **0.38%** | **0.00%** | **7.61%** | **12.23%** |

**Matched before/after ablation (`runs/2026-12-02-v12-before-after/before_after_wide.csv`):**

- **Run A (`v0-pp1`) → Run B (`v0-pp2`) (16-bit rounding only):** Changing only `quantize_16bit` (`PREPROCESS_VERSION` 1 → 2) moved EER by **`≤ 0.273 pp`** per real source (`0.000 pp` on every FLEURS row; `≤ 0.276 pp` overall), **ruling out** the 24-bit real vs. 16-bit fake bit-depth confound.
- **Run B (`v0-pp2`) → Run C (`v1-pp2`) (three bundled changes — not separated):** Retraining `v1` with **FLEURS `hi_in` reals**, the **16-bit feature cache**, and **validation-loss early stopping** lowered `test_unseen` EER across every `preset × real source` slice by **`0.17–0.86 pp`** on Kathbath (`clean`: `6.86% → 6.69%`; `g711_mulaw`: `8.02% → 7.15%`; `opus_nb`: `8.56% → 7.72%`) and **`1.75–2.72 pp`** on FLEURS (`clean`: `9.20% → 7.45%`; `g711_mulaw`: `10.46% → 7.74%`; `opus_nb`: `11.14% → 8.49%`; note FLEURS was unseen for `v0` and seen for `v1`). Seen-tool `test` EER stayed **under `0.5%`** across every non-noisy slice (`0.00%–0.41%`).

---

### 3. Per-unseen-system performance, training curve & layer weights

![Zigard v1 per-unseen-system EER, training loss curve, and learned XLS-R layer weights](docs/results/assets/zigard_v1_diagnostics.png)

From `runs/2026-12-02-xlsr-head-v1/metrics_by_system.csv` (`test_unseen`, `1,112` reals):

| Held-Out System | Kind | `n_fake` | `clean` EER | 5-Codec Phone Mean EER | Worst Preset (EER) |
|---|---|---:|---:|---:|---|
| `mlaad/IndicF5` | Zero-shot TTS | 927 | 0.98% | **1.44%** | `g711_mulaw` (**1.62%**) |
| `mlaad/VoxCPM2` | TTS | 939 | 1.07% | **2.14%** | `g711_mulaw_noisy` (**2.78%**) |
| `freevc24` (IndicSynth) | Voice conversion | 928 | 2.26% | **2.86%** | `g711_mulaw_noisy` (**4.21%**) |
| `mlaad/tts_models_multilingual_multi-dataset_bark` | Generative TTS | 891 | 5.14% | **6.00%** | `g722` (**6.64%**) |
| `mlaad/Voxtral` | TTS | 928 | 14.95% | **15.81%** | `opus_nb` (**17.11%**) |

- **Training dynamics (`history.csv`):** Validation EER hit `0.00%` at epoch `0`, so early stopping (`patience = 5`) tracks **`val_loss`** on `clean + g711_mulaw`. Best checkpoint: **Epoch `3`** (`val_loss = 0.002108`, `val_eer = 0.00%`, `train_loss = 0.005304`); training stopped after epoch `8`.
- **Learned XLS-R layer weights (`layer_weights.json`):** The 25 softmax weights peak gently in middle Transformer layers **8–11** (`0.0439–0.0442` vs. uniform `0.0400`, range `0.0374–0.0442`).
- **Voxtral error analysis (`notebooks/04_voxtral_errors.ipynb`):** Listening and acoustic inspection on `v0` showed missed Voxtral clips (`74.14%` FNR at the seen-test threshold) concentrate in louder (`~ -15.7 dBFS` raw RMS), dense speech (`~9.2%` near-silence vs. `~21.9%` for caught clips).

---

### 4. Real-speech false-alarm analysis (A15) & whole-call demo check

![Zigard v1 false alarms on real Hindi speech across corpora, 60 s speaker joins, and noise floor bins](docs/results/assets/zigard_v1_false_alarms.png)

In the `~60 s` whole-call demo check (used in [docs/pitch/one-pager.md](docs/pitch/one-pager.md)), **12% of real calls** were flagged `Likely Cloned` and **100% of unseen-tool fake calls** were caught. To understand why real speakers trigger false alarms, [notebooks/04_false_alarms.ipynb](notebooks/04_false_alarms.ipynb) scored all **`1,112` unique real clips** (shared across `test` and `test_unseen`) and **`79` joined `~60 s` same-speaker Kathbath calls** (`20` test speakers; FLEURS lacks speaker IDs) with `Predictor.from_run("runs/2026-12-02-xlsr-head-v1")`:

- **Single clips (`n = 1,112`):** `90` `likely cloned` (**8.09%**), `256` `unsure` (**23.02%**), `766` `likely real` (**68.88%**) — FLEURS `8.72%` (`36/413`) `likely cloned` / `22.03%` `unsure`; Kathbath `7.73%` (`54/699`) `likely cloned` / `23.61%` `unsure`.
- **Joined `~60 s` Kathbath calls (`n = 79`):** `6` `likely cloned` (**7.59%**), `7` `unsure` (**8.86%**), `66` `likely real` (**83.54%**).
- **Single-speaker outlier (`hi-846`):** All **`42/42` (`100%`)** of Kathbath speaker `hi-846`'s clips — and **`5/6`** of the `~60 s` false alarms — were flagged `likely cloned`. Listening to the top 20 highest-scoring clips (all `hi-846`, logits `+10.33` to `+16.34`) reveals a slow, syllable-spaced reading cadence (`47%–74%` quiet frames), muffled quiet mic (`-34.5` to `-43.2 dBFS` raw RMS), and a noise-gated silence floor (`-71` to `-74 dBFS`). Without `hi-846`, Kathbath single-clip `likely cloned` drops from `7.73%` to **`1.83%`** (`12/657`) and `~60 s` joined false alarms drop to **`1/74` (`1.35%`)**.
- **Noise-floor & loudness sensitivity:** Clips with ultra-clean / noise-gated silence (`noise_p10_db < -65 dBFS`, `n = 87`) are flagged `likely cloned` **`56.3%`** of the time (**`19.1%`** even excluding `hi-846`) vs. **`1.2%`** on noisier real clips (`>= -35 dBFS`). Quiet raw clips (`< -35 dBFS` RMS) false-alarm at **`26.7%`** (**`9.8%`** excl. `hi-846`) vs. **`2.4%`** for loud clips (`>= -18 dBFS`).

---

## How it works

![Zigard end-to-end architecture from audio preprocessing and phone-channel simulation through XLS-R 300M and calibrated 4 s verdict](docs/results/assets/zigard_pipeline.png)

![Spectrograms of the same 4 s real Hindi clip across clean, g711_mulaw, opus_nb, and g711_mulaw_noisy showing the 4 kHz narrowband wall](docs/results/assets/zigard_channel_spectrograms.png)

### 1. Preprocessing (`zigard.data.audio.load_clip`, `PREPROCESS_VERSION = 2`)

Every clip, real or fake, passes through the exact same pipeline so source format cannot leak:

1. Decode (`soundfile`; `ffmpeg` fallback for MP3/M4A), mix down to **mono**.
2. **Round to the 16-bit PCM grid** (`quantize_16bit`, no dither) to erase 24-bit vs. 16-bit precision differences.
3. Resample to **16 kHz**.
4. Trim leading and trailing silence (`40 dB` below the loudest `20 ms` frame).
5. Band-limit to **~6.7 kHz** via a Kaiser-sinc round trip through `14 kHz` so native bandwidth differences disappear.
6. Reject clips shorter than **1 s**; cap at **10 s** for training/eval (`3,600 s` cap in `zigard.predict`).
7. Peak-normalise to **0.95** (`float32`).

### 2. Phone-channel simulation (`zigard.channel.simulator`)

Clips are re-encoded through `ffmpeg` and decoded back to `16 kHz` `float32`:

| Preset | Codec | Sample Rate | Notes |
|---|---|---:|---|
| `clean` | none | 16 kHz | Preprocessed audio, no codec |
| `g711_mulaw` | G.711 μ-law | 8 kHz | Classic landline / VoIP |
| `g711_alaw` | G.711 A-law | 8 kHz | European / Indian PSTN variant |
| `opus_nb` | Opus | 8 kHz | `12 kbit/s` narrowband (WhatsApp-style VoIP) |
| `g722` | G.722 | 16 kHz | Wideband HD voice |
| `g711_mulaw_noisy` | G.711 μ-law | 8 kHz | Plus white noise at `15 dB` SNR |

Training samples one random preset per clip per epoch; evaluation reports every preset separately. `presets_fingerprint()` hashes the definitions into every cache and run config.

### 3. Crops, model, training & calibration

- **Crops (`zigard.data.dataset.ClipDataset`):** Train uses random 4 s crops; validation and test crop from **speech onset** for repeatability. Clips `< 4.0 s` post-trim are excluded when building manifests (`build_manifest.py`).
- **Encoder (`zigard.models.ssl.SSLEncoder`):** Frozen `facebook/wav2vec2-xls-r-300m` (`300M` params, Apache 2.0). All **25** hidden states (CNN output + 24 Transformer layers) are pooled over time as `mean || std` (`2,048` dims/layer).
- **Head (`zigard.models.head.LayerWeightedHead`):** Softmax-weighted sum over the 25 layers + standardizer buffers (`102,400` stats) + `Linear(2048, 256) → ReLU → Dropout(0.2) → Linear(256, 1)` (**`524,826`** trainable params).
- **Feature cache (`zigard.features`):** `scripts/cache_features.py` caches `float16` pooled states per `(split, preset)` with per-clip failure isolation (`<split>/<preset>.failures.csv`).
- **Training (`zigard.train.train_head`):** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), batch size `64`, up to `30` epochs, early stopping (`patience = 5`) on validation BCE loss across `clean + g711_mulaw`.
- **Calibration (`zigard.predict` + `scripts/calibrate.py`):** Stores sorted validation real per-window scores (`clean` + phone presets) and thresholds (`q90`, `q99`) in `<run>/calibration.json`, verified by SHA-256 against `head.pt` and `PREPROCESS_VERSION`.

---

## Shortcut checks (confounds)

| Shortcut | Check | Result / Status |
|---|---|---|
| **Clip length** | `duration_only_eer` (`hindi_v1`: `38.65% / 29.16%`; `hindi_v2` `duration_control_v2.csv`: **`48.55%` `test` / `37.26%` `test_unseen`**) | **Mitigated:** `< 4 s` clips dropped; onset-aligned `4 s` crops |
| **Bandwidth / sample rate** | Kaiser round-trip band-limit to `~6.7 kHz` | **Fixed** in `load_clip` |
| **Bit depth** (24-bit Kathbath vs. 16-bit fakes) | `v0-pp1` vs. `v0-pp2` (`quantize_16bit` only) | **Ruled out:** `≤ 0.28 pp` change across all 18 slices |
| **Real-source corpus** | Added Google FLEURS `hi_in` alongside Kathbath | **Tested (`F12`):** `v1` narrows `test_unseen` source gap to `0.43–0.76 pp` |
| **AASIST preprocessing check** | `AASIST --raw-control` (bypasses Zigard preprocessing) | **Ruled out:** `52.23%` `test` / `69.92%` `test_unseen` EER |
| **Watermark shortcut (`F13` upcoming)** | Chatterbox (`PerTh`) & OpenVoice (`wavmark`) keep default watermarks | **Planned check:** leave-one-tool-out runs in `F13` |

---

## Datasets and licences

Full verified records, HF links, official licence wording, and rejected F13 candidates are in [docs/licences.md](docs/licences.md).

| Source | Role | Licence | Commercial Use |
|---|---|---|---|
| **Kathbath** (AI4Bharat, Hindi) | `v1`/`v2` real speech (`3,361` clips) | `CC0` / `CC BY 4.0` (card vs. tag) | Yes (with attribution) |
| **FLEURS** (Google, `hi_in`) | `v1`/`v2` real speech (`2,751` clips) | `CC BY 4.0` | Yes (with attribution) |
| **IndicVoices** (AI4Bharat, Hindi, gated) | `F13` (`v2`) real speech (`51K` speakers) | `CC BY 4.0` | Yes (with attribution) |
| **Lahaja** (AI4Bharat, gated) | `F13` (`v2`) multi-accent Hindi (`~12.5 h`, **test only**) | `MIT` (tag) / `CC BY 4.0` (badge) | Yes (with attribution) |
| **IndicSynth** (Hindi) | `v1`/`v2` fakes (`xtts_v2`, `freevc24`) | `CC BY-NC 4.0` | **No** |
| **MLAAD v9** (`fake/hi/`) | `v1`/`v2` fakes (9 TTS tools) | `CC BY-NC 4.0` | **No** |
| **Chatterbox Multilingual** (`ResembleAI/chatterbox`) | `F13` self-generated fakes (PerTh watermark kept) | `MIT` | Yes |
| **Indic Parler-TTS** (`ai4bharat/indic-parler-tts`, gated) | `F13` self-generated description TTS fakes | `Apache 2.0` | Yes |
| **OpenVoice V2** (`myshell-ai/OpenVoiceV2`) | `F13` self-generated VC fakes (`wavmark` kept) | `MIT` | Yes |
| **IndicF5** (`ai4bharat/IndicF5`, gated) | `F13` self-generated fakes (**held-out test only**) | `MIT` | Yes |
| **Svarah** (AI4Bharat, gated) | Planned Indian English real speech (`F16`) | `CC BY 4.0` | Yes (with attribution) |
| **ASVspoof 2019 LA** | AASIST baseline training corpus | `ODC-By 1.0` | Yes (with attribution) |
| **HAV-DF** (BML Munjal Univ.) | Evaluated & skipped | None published (request-only) | **No** |

- **Dual-model commercial path (`F13`):** **`v2`** trains on all sources (research and demo), while **`v2-commercial`** trains exclusively on commercial-safe sources (`Kathbath`, `FLEURS`, `IndicVoices`, `Lahaja`, and self-generated `zigard_gen` fakes), excluding `IndicSynth` and `MLAAD`.

---

## Repository layout & notebooks

```text
src/zigard/
  data/
    audio.py          load_clip, quantize_16bit, trim_silence, band_limit, normalize, PREPROCESS_VERSION
    dataset.py        ClipDataset: crops + channel simulation
    manifest.py       manifest schema, speaker splits, leak checks
    sources.py        per-dataset row builders & download helpers (Kathbath, IndicSynth, MLAAD, FLEURS, F13)
    build.py          merging unsplit manifest parts with leak checks
    generate.py       F13 job planning, source commerciality masks & leave-one-family-out masks
  channel/
    simulator.py      PRESETS, apply_channel(), random_channel(), presets_fingerprint()
  features/
    encode.py         batched XLS-R feature extraction with per-clip failure isolation
    cache.py          FeatureStore: float16 on-disk cache with provenance checks
  models/
    ssl.py            SSLEncoder (wav2vec2-xls-r-300m wrapper)
    head.py           LayerWeightedHead, XLSRDetector, load_head
    aasist.py         AASIST zero-shot baseline wrapper (+ _aasist_vendored.py)
    base.py           Detector interface
  train/
    train_head.py     HeadConfig, train_head (val-loss early stopping)
  eval/
    metrics.py        compute_eer, fpr_at_fnr
    harness.py        score_clips, summarize, summarize_by_system, summarize_by_real_source, save_run
    controls.py       duration_only_eer
  predict.py          Predictor, predict(), whole-call 4 s windowing, calibration & verdict
  provenance.py       git sha / dirty flag / preprocess version / preset fingerprint

demo/
  app.py              Gradio web demo (stark monochrome UI, calibrated meter, 4 s timeline + top-3 ranges)

scripts/
  fetch_hindi.py, fetch_mlaad_hindi.py, fetch_fleurs_hindi.py
  fetch_indicvoices_hindi.py, fetch_lahaja.py, collect_texts.py, plan_jobs.py
  gen/{chatterbox_mtl,indic_parler,openvoice_v2}/run.py   isolated uv projects for F13 generation
  build_manifest.py, cache_features.py, train_head.py
  evaluate.py, compare_runs.py, calibrate.py, predict.py, download_weights.py

notebooks/
  01_explore_indicsynth.ipynb   clip durations, speaker/system counts, real vs. fake spectrograms
  02_channel_listening.ipynb    side-by-side listening across all 6 phone presets
  03_first_results.ipynb        v0 vs. AASIST EER, unseen-system breakdown, training curve & layer weights
  04_voxtral_errors.ipynb       mlaad/Voxtral miss analysis (loudness, pauses, spectrograms)
  04_false_alarms.ipynb         v1 false-alarm analysis on 1,112 real clips + ~60 s speaker joins (A15)

docs/
  model-card.md                 Zigard v1 model card
  licences.md                   verified dataset & tool licences (v1 + F13)
  pitch/one-pager.md            bank / call-centre pilot brief
  results/
    first-results.md            v0 & AASIST evaluation report
    v1-results.md               v1 & F12 before/after ablation report
    f13-results-template.md     TBD skeleton for v2 / v2-commercial results
    assets/                     all charts (zigard_v0_results, zigard_v1_results, diagnostics, false_alarms, demo GIF)
  TASKS.md                      shared task board
  superpowers/{specs,plans}/    design specs & test-first implementation plans

tests/                          163-test pytest suite mirroring src/
data/  (gitignored)             raw audio, manifests, feature caches, weights
runs/  (gitignored)             per-run configs, scores, metrics, checkpoints & calibration.json
```

---

## Setup & end-to-end pipeline

**Requirements:** Python **3.12** via [uv](https://docs.astral.sh/uv/), `ffmpeg` on `PATH` with `libopus` and `g722` (Homebrew's build includes both), ~16 GB+ RAM (developed on Apple Silicon M3 24 GB with MPS), and a Hugging Face account (`hf auth login`) for gated datasets.

```bash
git clone <this repo> && cd Zigard
uv sync                      # creates .venv from uv.lock
uv run pytest -q             # 163 tests, ~9 s, synthetic audio only
hf auth login                # required for gated HF datasets & XLS-R download
```

**Reproducing `v1` (`hindi_v2`):**

```bash
# 1. Fetch real & synthetic corpora (writes unsplit CSVs to data/manifests/parts/)
uv run python scripts/fetch_hindi.py --per-system 1000
uv run python scripts/fetch_mlaad_hindi.py
uv run python scripts/fetch_fleurs_hindi.py

# 2. Build leak-free split manifest (drops clips < 4 s post-trim)
uv run python scripts/build_manifest.py --parts data/manifests/parts/*.csv \
    --speaker-split data/manifests/speaker_split_hi.json data/manifests/speaker_split_fleurs.json \
    --heldout freevc24 mlaad/IndicF5 mlaad/VoxCPM2 mlaad/Voxtral \
              mlaad/tts_models_multilingual_multi-dataset_bark \
    --out data/manifests/hindi_v2.csv

# 3. Cache frozen XLS-R features across all 6 presets (~3.5 h on M3, resumable)
uv run python scripts/cache_features.py --manifest data/manifests/hindi_v2.csv

# 4. Train head with val-loss early stopping & save calibration
uv run python scripts/train_head.py --manifest data/manifests/hindi_v2.csv --run-name xlsr-head-v1
uv run python scripts/calibrate.py --run runs/<date>-xlsr-head-v1 \
    --scores runs/<date>-zigard-v1-pp2/scores.csv

# 5. Live end-to-end evaluation & cross-run comparison (~5 clips/s on M3)
uv run python scripts/evaluate.py --manifest data/manifests/hindi_v2.csv \
    --model zigard --head runs/<date>-xlsr-head-v1 \
    --splits val test test_unseen --presets clean g711_mulaw opus_nb \
    --run-name zigard-v1-pp2

uv run python scripts/compare_runs.py \
    --runs runs/<A> runs/<B> runs/<C> --labels v0-pp1 v0-pp2 v1-pp2 \
    --out runs/<date>-v12-before-after
```

For the **F13 (`v2` / `v2-commercial`)** build in progress, additional fetch and generation helpers live in `scripts/fetch_indicvoices_hindi.py`, `scripts/fetch_lahaja.py`, `scripts/collect_texts.py`, `scripts/plan_jobs.py`, and `scripts/gen/{chatterbox_mtl,indic_parler,openvoice_v2}/run.py`.

---

## Using Zigard from Python & CLI

**Whole-recording calibrated prediction (`zigard.predict`):**

```python
from zigard.predict import predict

p = predict("call.wav")  # defaults to runs/2026-12-02-xlsr-head-v1
print(p.verdict)         # "likely real" | "unsure" | "likely cloned"
print(f"{p.percent:.1f}% (max logit {p.score:+.2f})")
for start_s, end_s, score in p.windows:
    print(f"  {start_s:5.1f}-{end_s:5.1f}s ->", "not speech" if score is None else f"{score:+.2f}")
```

**CLI prediction & Gradio demo:**

```bash
uv run python scripts/predict.py call1.wav call2.m4a --run runs/2026-12-02-xlsr-head-v1
uv run python demo/app.py
```

**Low-level 4 s window scoring (uncalibrated logit):**

```python
import torch
from pathlib import Path
from zigard.data.audio import load_clip
from zigard.channel.simulator import apply_channel
from zigard.models.ssl import SSLEncoder
from zigard.models.head import XLSRDetector, load_head

head = load_head(Path("runs/2026-12-02-xlsr-head-v1"))
detector = XLSRDetector(SSLEncoder(), head).eval()

wav = load_clip("call.wav")[: 4 * 16000]
# wav = apply_channel(wav, "g711_mulaw")
with torch.no_grad():
    logit = detector(torch.from_numpy(wav)[None]).item()
```

---

## Conventions, provenance & testing

- **Labels & scores:** `1 = fake/cloned`, `0 = real` (`system = "bonafide"`); higher score = more likely fake.
- **Manifest schema:** `path,label,speaker,language,system,split,source` with zero speaker overlap across `train` / `val` / `test` and held-out cloners isolated in `test_unseen`.
- **Audio never committed:** `data/` and `runs/` are gitignored; notebooks clear outputs before commit.
- **Run provenance:** Every run writes `config.json` with `git_sha`, `git_dirty`, `preprocess_version`, `presets_fingerprint`, and `feature_store` metadata, alongside `scores.csv`, `metrics.csv`, `metrics_by_system.csv`, `metrics_by_real_source.csv`, and `failures.csv`.
- **Test suite:** `uv run pytest -q` (**163 passing tests** in ~9 s, synthetic audio & stub encoders, no network or GPU required) covering audio preprocessing invariants, channel codecs, leak checks, F13 source/commercial masks, feature caching failure isolation, early stopping, metrics, calibration/prediction, and reporting.

---

## How the work is organised

Two coding agents collaborate under [AGENTS.md](AGENTS.md), with shared tasks tracked in [docs/TASKS.md](docs/TASKS.md):

| Folder | Owner |
|---|---|
| `src/`, `tests/`, `configs/`, `scripts/`, `docs/superpowers/` | Claude Code |
| `notebooks/`, `demo/`, `docs/` (everything else) | Antigravity |
| `AGENTS.md`, `docs/TASKS.md`, `README.md`, `pyproject.toml`, `uv.lock` | shared: small edits, commit right away |

---

## Known limitations & roadmap

1. **False alarms on unfamiliar / quiet / gated real speakers:** `12%` of `~60 s` real calls in the demo check (`7.59%` on `79` Kathbath `~60 s` joins; `1.35%` excluding outlier `hi-846`) and `10.2%–13.4%` (`FPR@5%FNR` on `test_unseen`) are too high for automated caller blocking.
2. **Held-out generator gaps:** `mlaad/Voxtral` (`15.81%` phone mean EER) and `mlaad/bark` (`6.00%`) remain the hardest unseen architectures.
3. **Commercial licence boundary in `v1`:** `IndicSynth` and `MLAAD` are `CC BY-NC 4.0`, restricting `v1` to research/demo use.
4. **Scope:** Hindi only so far, frozen XLS-R backbone, no mobile `AMR-NB/WB` codec yet, and limited background noise diversity (`15 dB` white noise only).

**Roadmap ([docs/TASKS.md](docs/TASKS.md)):**
- **F13 (in progress):** Add `IndicVoices` + `Lahaja` reals and self-generated `Chatterbox Multilingual`, `Indic Parler-TTS`, `OpenVoice V2`, and held-out `IndicF5` fakes to train **`v2`** (target `≤ 5%` `test_unseen` `FPR@5%FNR` & `≤ 5%` `~60 s` real false alarms) and a sellable **`v2-commercial`** model (`docs/results/f13-results-template.md`).
- **F14:** Stronger realistic phone noise (street, crowd, low SNR, packet loss).
- **F15:** Fine-tune top XLS-R layers.
- **F16:** Indian English (`Svarah` reals + English fakes).
- **F20:** In-the-wild sanity check on `20–50` publicly posted deepfake-call clips.

---

## Credits

- **Backbone:** `facebook/wav2vec2-xls-r-300m` (Apache 2.0) and zero-shot baseline `clovaai/aasist` (MIT).
