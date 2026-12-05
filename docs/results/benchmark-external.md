# External Detector Benchmark: Zigard vs. Zero-Shot Public Models (`F27` / `A30`)

**Runs:** `runs/2026-12-04-bench-external/` (local, not in git) (`table.md`, `metrics.csv`, `eer.png`) · **Evaluation only: no model was trained or changed.**  
**Per-model runs:** `runs/2026-12-04-bench-{hindi_v4,english_eval_v1}-{aasist,gustking_xlsr,melody_w2v2}`, `runs/2026-12-03-v2{,c}-v4-on-v4`, `runs/2026-12-04-en-baseline-{v2,v2c}`, `runs/2026-12-04-bench-english_eval_v1-zigard-{v2,v2c}-opus`  
**Related reports:** [f21-results.md](f21-results.md) · [english-baseline.md](english-baseline.md) · **Licences:** [licences.md](../licences.md#external-benchmark-detectors-f27--a30)

---

## Summary

We benchmarked **Zigard 2** (`runs/2026-12-03-xlsr-head-v2-v4`) and **Zigard 2 Open** (`runs/2026-12-03-xlsr-head-v2c-v4`) against three open-weights voice deepfake detectors evaluated zero-shot — **AASIST** (`clovaai/aasist`), **Gustking XLS-R** (`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`), and **MelodyMachine w2v2** (`MelodyMachine/Deepfake-audio-detection-V2`) — on fixed `2,000`-clip `test_unseen` samples (`1,000` real + `1,000` fake, `seed = 0`) of Hindi and Indian English speech across `clean`, `g711_mulaw`, and `opus_nb`. On phone-compressed **Hindi** (`g711_mulaw` / `opus_nb`), **Zigard 2** reaches **`4.0% / 4.8%` EER** (`2% / 4%` FPR at 5% FNR) and **Zigard 2 Open** reaches **`6.2% / 7.5%` EER**, whereas **Gustking XLS-R** (the strongest outside detector) is **`20.6% / 21.9%` EER** (`44% / 57%` FPR@5%FNR), **MelodyMachine w2v2** is **`53.1% / 54.7%`**, and **AASIST** is **`63.0% / 63.3%`**. The same gap holds on **Indian English**: **Zigard 2** scores **`3.2% / 4.5% / 6.0%` EER** and **Zigard 2 Open** scores **`5.0% / 6.1% / 7.2%`**, compared with **`20.2% / 21.5% / 22.8%`** for **Gustking XLS-R**, **`54.2% / 55.7% / 58.4%`** for **MelodyMachine w2v2**, and **`68.7% / 61.1% / 60.5%`** for **AASIST**. The three outside detectors were run zero-shot: as far as their model cards say, none was trained on Hindi speech or phone-codec audio, so this measures how they do on Indian phone audio out of the box, not how good they are on their own benchmarks. All numbers here are research results: the test fakes include MLAAD clones (all 15 English tools and 4 of the 6 Hindi tools), and MLAAD's licence (CC BY-NC 4.0) forbids commercial use, evaluation included, so no number here, Zigard 2 Open's included, is a commercial claim.

---

## Benchmark Results (`runs/2026-12-04-bench-external/`)

![External detector benchmark EER comparison across Hindi and Indian English phone presets](img/benchmark-external-eer.png)

### Hindi (`test_unseen`), EER % (FPR at 5 % FNR, %)

*Source: `runs/2026-12-04-bench-external/table.md` (`1,000` real + `1,000` fake clips, fixed sample `seed 0`).*

| Model | `clean` | `g711_mulaw` | `opus_nb` |
|---|---:|---:|---:|
| **Zigard 2** | **4.2 (2)** | **4.0 (2)** | **4.8 (4)** |
| **Zigard 2 Open** | 5.5 (7) | 6.2 (9) | 7.5 (16) |
| **AASIST** | 67.6 (100) | 63.0 (100) | 63.3 (100) |
| **Gustking XLS-R** | 18.7 (44) | 20.6 (44) | 21.9 (57) |
| **MelodyMachine w2v2** | 52.7 (92) | 53.1 (94) | 54.7 (95) |

### Indian English (`test_unseen`), EER % (FPR at 5 % FNR, %)

*Source: `runs/2026-12-04-bench-external/table.md` (`1,000` real + `1,000` fake clips, fixed sample `seed 0`).*

| Model | `clean` | `g711_mulaw` | `opus_nb` |
|---|---:|---:|---:|
| **Zigard 2** | **3.2 (2)** | **4.5 (4)** | **6.0 (7)** |
| **Zigard 2 Open** | 5.0 (5) | 6.1 (7) | 7.2 (10) |
| **AASIST** | 68.7 (98) | 61.1 (98) | 60.5 (98) |
| **Gustking XLS-R** | 20.2 (52) | 21.5 (57) | 22.8 (56) |
| **MelodyMachine w2v2** | 54.2 (94) | 55.7 (95) | 58.4 (95) |

---

## Setup

- **Models compared (all outside models run zero-shot; see [docs/licences.md](../licences.md#external-benchmark-detectors-f27--a30)):**
  - **Zigard 2** (`runs/2026-12-03-xlsr-head-v2-v4`): Frozen `facebook/wav2vec2-xls-r-300m` (`Apache-2.0`) + `LayerWeightedHead`; non-commercial research training (`IndicSynth` & `MLAAD`, `CC BY-NC 4.0`).
  - **Zigard 2 Open** (`runs/2026-12-03-xlsr-head-v2c-v4`): Same architecture trained strictly on commercial-permitted sources (`Kathbath`, `FLEURS`, `IndicVoices`, `Indic Parler-TTS`, `Chatterbox Multilingual`, `OpenVoice V2`).
  - **AASIST** ([`clovaai/aasist`](https://github.com/clovaai/aasist), **MIT**): Pretrained weights (`data/weights/AASIST.pth`) trained on English ASVspoof 2019 LA (`ODC-By 1.0`).
  - **Gustking XLS-R** ([`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`](https://huggingface.co/Gustking/wav2vec2-large-xlsr-deepfake-audio-classification), **Apache-2.0**): Card `base_model` chain `alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech` → `facebook/wav2vec2-xls-r-300m` (`Apache-2.0`); fine-tuning data not stated on card.
  - **MelodyMachine w2v2** ([`MelodyMachine/Deepfake-audio-detection-V2`](https://huggingface.co/MelodyMachine/Deepfake-audio-detection-V2), **Apache-2.0**): Card `base_model` chain `mo-thecreator/Deepfake-audio-detection` → `mo-thecreator/wav2vec2-base-finetuned` → `facebook/wav2vec2-base` (`Apache-2.0`); fine-tuning data not stated on card (`audiofolder`).
- **Fixed stratified samples (`scripts/make_benchmark_sample.py`, `seed = 0`, `1,000` real + `1,000` fake from `test_unseen`):**
  - **Hindi:** `data/manifests/benchmark_hindi_v4.csv` from `data/manifests/hindi_v4.csv` (`702` Lahaja, `127` IndicVoices, `114` Kathbath, `57` FLEURS reals; `166–167` fakes each from `freevc24`, `indicf5_own`, `mlaad/IndicF5`, `mlaad/OmniVoice`, `mlaad/VoxCPM2`, `mlaad/tts_models_multilingual_multi-dataset_bark`).
  - **Indian English:** `data/manifests/benchmark_english_eval_v1.csv` from `data/manifests/english_eval_v1.csv` (`1,000` Svarah Indian-English reals; `66–67` fakes each across 15 held-out `mlaad/fake/en` TTS/cloning systems).
- **Channel presets & unified preprocessing (`scripts/evaluate.py`, `PREPROCESS_VERSION = 2`):** Evaluated across `clean`, `g711_mulaw`, and `opus_nb`. Every model receives the exact same Zigard preprocessing pipeline: mono `16 kHz`, 16-bit rounding, silence trimming, ~`6.7 kHz` Kaiser band-limiting, onset-aligned **4 s crop** from speech onset, and `0.95` peak normalisation.
- **Metrics:** Equal Error Rate (`EER`, %) and false-positive rate at 5% false-negative rate (`FPR at 5% FNR`, %), matching [f21-results.md](f21-results.md).

---

## Caveats

1. **Zero-shot cross-domain comparison:** None of the three external detectors was trained on Hindi speech or telephony codec audio (`G.711 μ-law`, `Opus NB`), as far as their model cards say: AASIST was trained on English ASVspoof 2019 LA, and the Gustking and MelodyMachine cards do not state their fine-tuning data. These results measure out-of-domain zero-shot behaviour on Indian phone speech, not whether those detectors are good models on clean English benchmarks.
2. **EER above 50% indicates inverted score direction:** **AASIST** (`60.5%–68.7%`) and **MelodyMachine w2v2** (`52.7%–58.4%`) score worse than random chance because genuine Indian phone speech receives higher fake-class scores than synthetic clips under domain mismatch (matching the AASIST `v0` behaviour documented in [first-results.md](first-results.md)).
3. **Research vs. commercial-clean training data:** **Zigard 2** trained on some non-commercial data (`IndicSynth` and `MLAAD v9`, `CC BY-NC 4.0`). **Zigard 2 Open** (`v2c`) is the commercially usable model trained without `CC BY-NC` datasets. Its *training* data allows commercial use, but its *test* numbers here are research results, not a commercial claim: the test fakes include MLAAD clones, and MLAAD (`CC BY-NC 4.0`) forbids commercial use, evaluation included.
4. **All `test_unseen` cloning tools are unseen by both Zigard models (`mlaad/OmniVoice` handling):** As detailed in [f21-results.md](f21-results.md), moving `mlaad/Voxtral` into **Zigard 2**'s F21 training and holding out `mlaad/OmniVoice` instead means neither **Zigard 2** nor **Zigard 2 Open** trained on any of the 6 Hindi `test_unseen` systems (`mlaad/OmniVoice` included). *(Note: in [f21-results.md](f21-results.md), fair 4-head Hindi `test_unseen` tables exclude `mlaad/OmniVoice` only when comparing against earlier `v1` and `v2` F13 heads that trained on `651` `OmniVoice` clips; here neither Zigard head saw `OmniVoice`, so all 6 systems remain in the 2,000-clip sample.)* On Indian English, all 15 `MLAAD` `fake/en` systems and Svarah reals are unseen by both Zigard models, though non-Indian accents in `MLAAD fake/en` may make separation easier than Indian-accented English clones ([english-baseline.md](english-baseline.md)).
5. **2,000-clip sample size:** Each language benchmark uses `2,000` clips rather than the full `test_unseen` split (`11,322` Hindi clips = `6,395` real + `4,927` fake; `8,376` Indian English clips = `5,395` real + `2,981` fake), so differences under roughly `1–2` EER points are within sampling noise (on the full `hindi_v4` `test_unseen` split incl. `OmniVoice`, **Zigard 2** EER is `3.02% / 3.27% / 4.22%` vs. `4.2% / 4.0% / 4.8%` on this 2,000-clip sample).

---

## Per-Tool Breakdown: Zigard 2 vs. Best Outside Detector (`Gustking XLS-R`)

Values below are copied directly from each run's `metrics_by_system.csv` (`clean / g711_mulaw / opus_nb` EER %, plus `g711_mulaw` `FPR@5%FNR` %). Note that **Gustking XLS-R** and **Zigard 2 (`opus_nb` English)** were evaluated on the `2,000`-clip benchmark sample (`1,000` real, `166–167` Hindi / `66–67` English fake per system), while **Zigard 2** Hindi (`runs/2026-12-03-v2-v4-on-v4`) and English `clean`/`g711_mulaw` (`runs/2026-12-04-en-baseline-v2`) come from the full `test_unseen` `metrics_by_system.csv` files (`6,395` Hindi / `5,395` English reals).

### 1. Hindi (`hindi_v4` `test_unseen`)

| Held-Out System | Zigard 2 EER % (`clean / mulaw / opus`) | Zigard 2 `mulaw` FPR@5%FNR (%) | Gustking XLS-R EER % (`clean / mulaw / opus`) | Gustking XLS-R `mulaw` FPR@5%FNR (%) |
|---|---:|---:|---:|---:|
| `freevc24` | **0.54 / 0.43 / 0.64** | 0.05 | 30.52 / 31.72 / 40.71 | 52.00 |
| `indicf5_own` | **8.20 / 7.94 / 8.63** | 10.02 | 19.89 / 18.64 / 18.14 | 51.80 |
| `mlaad/IndicF5` | **0.76 / 1.07 / 1.39** | 0.14 | 11.99 / 14.39 / 16.73 | 20.70 |
| `mlaad/OmniVoice` | **0.47 / 0.63 / 1.12** | 0.05 | 15.13 / 15.68 / 16.78 | 24.80 |
| `mlaad/VoxCPM2` | **2.44 / 3.18 / 4.14** | 2.17 | 14.99 / 20.38 / 17.38 | 32.00 |
| `mlaad/tts_models_multilingual_multi-dataset_bark` | **4.04 / 4.83 / 6.85** | 4.75 | 19.78 / 20.38 / 23.33 | 56.50 |

### 2. Indian English (`english_eval_v1` `test_unseen`)

| Held-Out System | Zigard 2 EER % (`clean / mulaw / opus*`) | Zigard 2 `mulaw` FPR@5%FNR (%) | Gustking XLS-R EER % (`clean / mulaw / opus`) | Gustking XLS-R `mulaw` FPR@5%FNR (%) |
|---|---:|---:|---:|---:|
| `mlaad/Cartesia.ai (Sonic-3)` | **2.01 / 3.08 / 3.02** | 1.95 | 12.11 / 12.11 / 13.87 | 20.80 |
| `mlaad/ElevenLabs-Turbo-v2.5` | **3.47 / 2.45 / 3.02** | 2.04 | 19.70 / 18.14 / 31.81 | 34.50 |
| `mlaad/ElevenLabs-v3` | **4.08 / 4.71 / 6.08** | 4.82 | 16.68 / 14.83 / 24.22 | 26.00 |
| `mlaad/Fish-S2-Pro` | **1.98 / 3.02 / 5.99** | 2.09 | 20.90 / 24.09 / 22.64 | 56.90 |
| `mlaad/Gemini-3.1-Flash-TTS` | **5.02 / 6.03 / 5.99** | 6.90 | 7.63 / 11.57 / 16.41 | 16.80 |
| `mlaad/Microsoft VibeVoice Large` | **4.59 / 5.20 / 6.28** | 5.56 | 40.90 / 43.92 / 42.41 | 91.00 |
| `mlaad/MiniMax-Speech-2.8-Turbo` | **3.07 / 4.00 / 4.49** | 2.65 | 17.91 / 17.91 / 17.81 | 55.80 |
| `mlaad/OmniVoice` | **2.02 / 4.02 / 4.49** | 2.43 | 22.39 / 23.99 / 23.59 | 46.50 |
| `mlaad/OpenAI TTS-1 HD` | **0.92 / 0.92 / 1.60** | 0.28 | 1.50 / 2.99 / 2.99 | 1.60 |
| `mlaad/Qwen3-TTS-12Hz-1.7B-Base` | **2.52 / 4.52 / 6.09** | 3.84 | 31.17 / 30.08 / 25.39 | 58.80 |
| `mlaad/Spark-TTS-0.5B` | **3.52 / 6.58 / 9.23** | 7.25 | 28.03 / 31.37 / 28.38 | 72.00 |
| `mlaad/VoxCPM2` | **6.40 / 7.50 / 9.23** | 10.32 | 20.75 / 28.38 / 20.85 | 55.30 |
| `mlaad/f5-tts` | **2.00 / 2.08 / 3.02** | 1.19 | 10.60 / 10.60 / 12.11 | 12.50 |
| `mlaad/kokoro` | **1.50 / 3.00 / 2.74** | 1.74 | 16.41 / 13.52 / 20.75 | 30.30 |
| `mlaad/suno_bark` | **3.46 / 5.01 / 10.52** | 5.02 | 17.91 / 19.40 / 22.09 | 80.80 |

*Note (`opus*`): Zigard 2 English `clean` and `g711_mulaw` per-tool rows come from the full English baseline run (`runs/2026-12-04-en-baseline-v2/metrics_by_system.csv`, `n_real = 5,395`), while `opus_nb` comes from the 2,000-clip benchmark run (`runs/2026-12-04-bench-english_eval_v1-zigard-v2-opus/metrics_by_system.csv`, `n_real = 1,000`).*
