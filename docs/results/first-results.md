# Zigard v0 — First Model Results (Hindi Phone-Channel Evaluation)

**Runs:** [runs/2026-12-01-xlsr-head-v0](../../runs/2026-12-01-xlsr-head-v0) · [runs/2026-12-02-aasist-zeroshot](../../runs/2026-12-02-aasist-zeroshot)  
**Analysis notebook:** [notebooks/03_first_results.ipynb](../../notebooks/03_first_results.ipynb) · **Spec:** [v1.1 design spec](../superpowers/specs/2026-11-30-zigard-voice-clone-detector-design.md) · **Licences:** [dataset licences](../licences.md)

---

## Setup

- **Dataset (`data/manifests/hindi_v1.csv`, 13,794 rows / 13,095 unique clips / 191 speakers & text-groups after dropping clips `< 4.0 s` post-trim):**
  - **Real (`bonafide`):** Kathbath (`ai4bharat/Kathbath`, Hindi — `3,361` unique clips across 101 speakers; `699` `test` real clips also pair into `test_unseen`).
  - **Seen cloning systems (train / val / `test`):** IndicSynth `xtts_v2` (`927`); MLAAD `mlaad/tts_models_multilingual_multi-dataset_xtts_v2` (`907`), `mlaad/Indri-TTS-0.1` (`851`), `mlaad/OmniVoice` (`802`), `mlaad/Ringg Squirrel TTS v1.0` (`844`), `mlaad/Veena` (`790`).
  - **Held-out cloning systems (`test_unseen` only):** IndicSynth `freevc24` (`928`, voice conversion); MLAAD `mlaad/IndicF5` (`927`), `mlaad/VoxCPM2` (`939`), `mlaad/Voxtral` (`928`), `mlaad/tts_models_multilingual_multi-dataset_bark` (`891`).
- **Preprocessing (`zigard.data.audio.load_clip` & `zigard.data.dataset.ClipDataset`):** Mono 16 kHz float32, leading/trailing silence trimmed (`40 dB`), Kaiser band-limited (~6.7 kHz cutoff), onset-aligned 4 s crops for eval/validation (`start = 0`, no tiling since clips `< 4.0 s` post-trim are dropped), peak-normalised to `0.95`.
- **Phone presets (`zigard.channel.simulator.PRESETS`):** `clean`, `g711_mulaw`, `g711_alaw`, `opus_nb`, `g722`, `g711_mulaw_noisy`.
- **Models compared:**
  1. **AASIST (zero-shot baseline, `runs/2026-12-02-aasist-zeroshot/`):** Published English weights (`clovaai/aasist`), evaluated without Hindi fine-tuning on **`clean`, `g711_mulaw`, and `opus_nb`**, plus an unpreprocessed **`raw` control** (AASIST's own 4 s input recipe via `--raw-control`); fake logit = `out[:, 0] - out[:, 1]`.
  2. **Zigard v0 (`runs/2026-12-01-xlsr-head-v0/`):** Frozen `facebook/wav2vec2-xls-r-300m` (25 hidden states, time mean + std = 2048-D per layer) + `LayerWeightedHead` (524,826 params) trained with random channel preset sampling per epoch and evaluated across **all 6 presets**.
- **Sanity controls:** `data/manifests/duration_control.csv` (`duration_only_eer` on trimmed length) and AASIST `raw` (`preset="raw"`).

---

## Headline Summary (Phone-Channel Audio First)

| Split | Condition | AASIST EER (%) | Zigard v0 EER (%) | AASIST FPR@5%FNR (%) | Zigard v0 FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|
| `test` (seen cloners) | Phone-channel mean (matched: `g711_mulaw`, `opus_nb`) | 49.59 | **0.70** | 88.27 | **0.00** |
| `test` (seen cloners) | Phone-channel mean (all 5 phone presets) | — | **0.80** | — | **0.03** |
| `test` (seen cloners) | `clean` | 65.69 | **0.70** | 99.14 | **0.00** |
| `test_unseen` (held-out cloners) | Phone-channel mean (matched: `g711_mulaw`, `opus_nb`) | 62.58 | **8.13** | 100.00 | **15.38** |
| `test_unseen` (held-out cloners) | Phone-channel mean (all 5 phone presets) | — | **8.43** | — | **16.22** |
| `test_unseen` (held-out cloners) | `clean` | 74.68 | **6.72** | 99.86 | **9.16** |

Zigard v0 reaches **0.58%–1.16% EER** on seen cloners and **7.18%–10.73% EER** on held-out cloners across phone codecs, while zero-shot English AASIST performs around or worse than random chance (**45.50%–74.68% EER**). Unseen performance is uneven across architectures: `mlaad/IndicF5` (`1.92%` phone mean), `mlaad/VoxCPM2` (`2.87%`), and `freevc24` (`3.61%`) separate cleanly, whereas `mlaad/Voxtral` (`17.52%` phone mean, `22.87%` noisy G.711) and `bark` (`8.72%`) drive most unseen errors.

---

## Full Breakdown (Split × Preset)

| Split | Preset | `n_real` | `n_fake` | AASIST EER (%) | Zigard v0 EER (%) | Δ EER (pp) | AASIST FPR@5%FNR (%) | Zigard v0 FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test` | `g711_mulaw` | 699 | 1024 | 53.68 | **0.70** | -52.98 | 91.99 | 0.00 |
| `test` | `g711_alaw` | 699 | 1024 | — | **0.58** | — | — | 0.00 |
| `test` | `opus_nb` | 699 | 1024 | 45.50 | **0.70** | -44.80 | 84.55 | 0.00 |
| `test` | `g722` | 699 | 1024 | — | **0.87** | — | — | 0.00 |
| `test` | `g711_mulaw_noisy` | 699 | 1024 | — | **1.16** | — | — | 0.14 |
| `test` | `clean` | 699 | 1024 | 65.69 | **0.70** | -64.99 | 99.14 | 0.00 |
| `test_unseen` | `g711_mulaw` | 699 | 4613 | 65.94 | **7.98** | -57.95 | 100.00 | 14.02 |
| `test_unseen` | `g711_alaw` | 699 | 4613 | — | **7.98** | — | — | 15.45 |
| `test_unseen` | `opus_nb` | 699 | 4613 | 59.23 | **8.29** | -50.94 | 100.00 | 16.74 |
| `test_unseen` | `g722` | 699 | 4613 | — | **7.18** | — | — | 10.01 |
| `test_unseen` | `g711_mulaw_noisy` | 699 | 4613 | — | **10.73** | — | — | 24.89 |
| `test_unseen` | `clean` | 699 | 4613 | 74.68 | **6.72** | -67.96 | 99.86 | 9.16 |

---

## Per-Unseen-System EER (`metrics_by_system.csv`)

| System (`test_unseen`, sorted hardest-first) | `n_real` | `n_fake` | Zigard Phone Mean EER (%) | `clean` EER (%) | Worst Preset | Worst EER (%) | AASIST Phone Mean EER (%) |
|---|---:|---:|---:|---:|---|---:|---:|
| `mlaad/Voxtral` | 699 | 928 | **17.52** | 12.72 | `g711_mulaw_noisy` | 22.87 | 53.59 |
| `mlaad/tts_models_multilingual_multi-dataset_bark` | 699 | 891 | **8.72** | 7.99 | `g722` | 9.56 | 36.89 |
| `freevc24` | 699 | 928 | **3.61** | 2.28 | `g711_mulaw_noisy` | 6.33 | 83.47 |
| `mlaad/VoxCPM2` | 699 | 939 | **2.87** | 1.71 | `g711_mulaw_noisy` | 3.72 | 66.91 |
| `mlaad/IndicF5` | 699 | 927 | **1.92** | 1.54 | `g711_mulaw` | 2.28 | 70.82 |

---

## Sanity Controls (Raw Input & Duration-Only)

| Control | Source | `test` EER (%) | `test` FPR@5%FNR (%) | `test_unseen` EER (%) | `test_unseen` FPR@5%FNR (%) | Takeaway |
|---|---|---:|---:|---:|---:|---|
| **Duration-only (`duration_only_eer`)** | `data/manifests/duration_control.csv` | **38.65** (`n=1,723`) | — | **29.16** (`n=5,312`) | — | Clip length alone carries label signal; dropping `< 4.0 s` clips + onset-aligned 4 s crops blocks this shortcut (`Zigard v0`: `0.80%` / `8.43%` phone mean). |
| **AASIST raw-input (`preset="raw"`)** | `runs/2026-12-02-aasist-zeroshot/` | **52.23** | 89.99 | **69.92** | 100.00 | Bypassing Zigard preprocessing still yields worse-than-chance AASIST scores (`45.88%–87.27%` EER across systems), confirming domain mismatch rather than preprocessing distortion. |

---

## Training & Learned XLS-R Layer Weights

- **Best validation checkpoint (`history.csv`):** **Epoch `1`** (`val_eer` = **`0.00%`**, down from `0.26%` at epoch `0`; training loss fell to `0.00335` at epoch `1` and `0.00055` at epoch `3`, early-stopping after epoch `6` with `patience=5`).
- **Top-3 weighted XLS-R hidden states (`layer_weights.json`):** Layer `11` (`0.0411`), Layer `6` (`0.0411`), Layer `10` (`0.0409`). Weights stay close to uniform across all 25 hidden states (`0.0388`–`0.0411` vs. uniform `0.0400`).

---

## Known Limitations

1. **Source-dataset confound:** **All real clips come from Kathbath** (`3,361` unique clips), while all fake clips come from **IndicSynth** or **MLAAD** (and MLAAD groups clips by source text file `mlaad/<system>/g<k>` rather than human speaker IDs). Any residual corpus signature surviving preprocessing (`trim_silence`, ~6.7 kHz `band_limit`, onset-aligned 4 s crop, peak normalisation, and channel codecs) can inflate separation — a second real-Hindi source is required before trusting generalisation claims.
2. **Bit-depth mismatch (24-bit reals vs. 16-bit fakes):** **Kathbath reals are 24-bit** FLAC (`PCM_24`, `16 kHz`, `.m4a` container), whereas fakes are **16-bit** WAV (`PCM_16`: IndicSynth `24 kHz`, MLAAD `22.05 kHz`); real clips are also shorter (`5.74 s` median vs. `8.16 s` fake median). Quantization noise-floor differences remain on `clean` audio even after float32 resampling/normalisation.
3. **Validation EER hit `0.00%` at epoch 1:** Because validation (`clean` + `g711_mulaw` mean) reached `0.00%` EER at epoch `1` and `test` shares the same Kathbath real corpus and seen cloners, seen-tool test metrics (`0.58%–1.16%` EER) are likely optimistic. Furthermore, `mlaad/Voxtral` exhibits a **74.14% FNR** on `g711_mulaw` at the seen-test EER logit threshold (`2.254`, vs. Voxtral median `-2.768`), underscoring the need for unseen-calibrated operating thresholds.
4. **AASIST scores worse than chance, even on raw input:** Off-the-shelf English studio-trained AASIST (ASVspoof 2019 LA) rates real Hindi clips as more fake than cloned ones (`45.50%–74.68%` EER on preprocessed presets, and worse than chance even on unpreprocessed `raw` input); the logit sign `out[:, 0] - out[:, 1]` was verified directly against `clovaai/aasist`.
5. **Licence boundary & v0 scope:** IndicSynth and MLAAD are **CC BY-NC 4.0** (non-commercial research/portfolio only; see [docs/licences.md](../licences.md)). Mobile AMR-NB/WB is omitted (no `opencore-amr` in installed `ffmpeg`), XLS-R remained frozen, and Indian English (`Svarah`) is not yet included.

---

## Next Steps

- **Break the Kathbath confound (`F12`):** Add a second public real-Hindi source (`FLEURS hi_in`) and re-evaluate Zigard v0 before trusting seen-tool numbers.
- **Inspect `mlaad/Voxtral` misses (`A8`):** Listen to and compare length/loudness of missed vs. caught Voxtral clips (`median logit -2.768` vs. `bonafide -11.416`).
- **Weeks 5–6 product & calibration path:** Implement threshold calibration (`F18`), selective top-layer encoder fine-tuning (`F15`), Indian English (`F16`), CoreML export, and the `demo/` upload-a-clip app (`A9`) (the Gradio demo was retired on 2026-12-04; use the website: run the API with `uv run uvicorn zigard.service:app --port 8000` and the website with `cd web && npm install && npm run dev`, then open http://localhost:5173).
