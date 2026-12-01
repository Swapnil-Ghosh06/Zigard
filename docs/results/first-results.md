# Zigard v0 — First Model Results (Hindi Phone-Channel Evaluation)

**Status:** Draft scaffold — awaiting real run outputs (`runs/*-aasist-zeroshot/` and `runs/*-xlsr-head-v0/`) from Weeks 3–4 Tasks 3 and 5.  
**Analysis notebook:** [notebooks/03_first_results.ipynb](../../notebooks/03_first_results.ipynb) · **Spec:** [v1.1 design spec](../superpowers/specs/2026-11-30-zigard-voice-clone-detector-design.md) · **Licences:** [dataset licences](../licences.md)

---

## Setup

- **Dataset (`data/manifests/hindi_v1.csv`, 13,794 rows / 13,095 unique clips / 191 speakers & text-groups after dropping clips `< 4.0 s` post-trim):**
  - **Real (`bonafide`):** Kathbath (`ai4bharat/Kathbath`, Hindi — `3,361` unique clips across 101 speakers; `699` `test` real clips also pair into `test_unseen`).
  - **Seen cloning systems (train / val / `test`):** IndicSynth `xtts_v2` (`927`); MLAAD `mlaad/tts_models_multilingual_multi-dataset_xtts_v2` (`907`), `mlaad/Indri-TTS-0.1` (`851`), `mlaad/OmniVoice` (`802`), `mlaad/Ringg Squirrel TTS v1.0` (`844`), `mlaad/Veena` (`790`).
  - **Held-out cloning systems (`test_unseen` only):** IndicSynth `freevc24` (`928`, voice conversion); MLAAD `mlaad/IndicF5` (`927`), `mlaad/VoxCPM2` (`939`), `mlaad/Voxtral` (`928`), `mlaad/tts_models_multilingual_multi-dataset_bark` (`891`).
- **Preprocessing (`zigard.data.audio.load_clip` & `zigard.data.dataset.ClipDataset`):** Mono 16 kHz float32, leading/trailing silence trimmed (`40 dB`), Kaiser band-limited (~6.7 kHz cutoff), onset-aligned 4 s crops for eval/validation (`start = 0`, no tiling since clips `< 4.0 s` after trimming are dropped), peak-normalised to `0.95`.
- **Duration sanity control (`data/manifests/duration_control.csv`):** `duration_only_eer` = `38.65%` (`test`, `n=1,723`) and `29.16%` (`test_unseen`, `n=5,312`) — trimmed clip length alone carries label signal, motivating onset-aligned fixed 4 s windows and dropping `< 4.0 s` clips.
- **Phone presets (`zigard.channel.simulator.PRESETS`):** `clean`, `g711_mulaw`, `g711_alaw`, `opus_nb`, `g722`, `g711_mulaw_noisy`.
- **Models compared:**
  1. **AASIST (zero-shot baseline, `runs/<date>-aasist-zeroshot/`):** Published English weights (`clovaai/aasist`), evaluated without Hindi fine-tuning on **`clean`, `g711_mulaw`, and `opus_nb` only** (plus optional unpreprocessed `raw` control when `--raw-control` is passed); fake logit = `out[:, 0] - out[:, 1]`.
  2. **Zigard v0 (`runs/<date>-xlsr-head-v0/`):** Frozen `facebook/wav2vec2-xls-r-300m` (25 hidden states, time mean + std = 2048-D per layer) + `LayerWeightedHead` trained with random channel preset sampling per epoch and evaluated across **all 6 presets** (`metrics.csv`, `metrics_by_system.csv`, `history.csv`, `layer_weights.json`, `scores.csv`).

---

## Headline Summary (Phone-Channel Audio First)

| Split | Condition | AASIST EER (%) | Zigard v0 EER (%) | AASIST FPR@5%FNR (%) | Zigard v0 FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|
| `test` (seen cloners) | Phone-channel mean (matched: `g711_mulaw`, `opus_nb`) | TBD | TBD | TBD | TBD |
| `test` (seen cloners) | Phone-channel mean (all 5 phone presets) | — | TBD | — | TBD |
| `test` (seen cloners) | `clean` | TBD | TBD | TBD | TBD |
| `test_unseen` (held-out cloners) | Phone-channel mean (matched: `g711_mulaw`, `opus_nb`) | TBD | TBD | TBD | TBD |
| `test_unseen` (held-out cloners) | Phone-channel mean (all 5 phone presets) | — | TBD | — | TBD |
| `test_unseen` (held-out cloners) | `clean` | TBD | TBD | TBD | TBD |

---

## Full Breakdown (Split × Preset)

*(Paste the generated table from Cell 3 of [notebooks/03_first_results.ipynb](../../notebooks/03_first_results.ipynb) once runs complete; `—` indicates presets where zero-shot AASIST is not evaluated.)*

| Split | Preset | `n_real` | `n_fake` | AASIST EER (%) | Zigard v0 EER (%) | Δ EER (pp) | AASIST FPR@5%FNR (%) | Zigard v0 FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test` | `g711_mulaw` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test` | `g711_alaw` | TBD | TBD | — | TBD | — | — | TBD |
| `test` | `opus_nb` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test` | `g722` | TBD | TBD | — | TBD | — | — | TBD |
| `test` | `g711_mulaw_noisy` | TBD | TBD | — | TBD | — | — | TBD |
| `test` | `clean` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test_unseen` | `g711_mulaw` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test_unseen` | `g711_alaw` | TBD | TBD | — | TBD | — | — | TBD |
| `test_unseen` | `opus_nb` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test_unseen` | `g722` | TBD | TBD | — | TBD | — | — | TBD |
| `test_unseen` | `g711_mulaw_noisy` | TBD | TBD | — | TBD | — | — | TBD |
| `test_unseen` | `clean` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

---

## Per-Unseen-System EER (`metrics_by_system.csv`)

*(Paste the generated table from Cell 5 of [notebooks/03_first_results.ipynb](../../notebooks/03_first_results.ipynb) once `runs/*-xlsr-head-v0/metrics_by_system.csv` exists.)*

| System (`test_unseen`) | `n_real` | `n_fake` | Phone-channel mean EER (%) | `clean` EER (%) | Worst preset | Worst EER (%) |
|---|---:|---:|---:|---:|---|---:|
| `freevc24` | TBD | TBD | TBD | TBD | TBD | TBD |
| `mlaad/IndicF5` | TBD | TBD | TBD | TBD | TBD | TBD |
| `mlaad/VoxCPM2` | TBD | TBD | TBD | TBD | TBD | TBD |
| `mlaad/Voxtral` | TBD | TBD | TBD | TBD | TBD | TBD |
| `mlaad/tts_models_multilingual_multi-dataset_bark` | TBD | TBD | TBD | TBD | TBD | TBD |

---

## Training & Learned XLS-R Layer Weights

- **Best validation checkpoint (`history.csv`):** Epoch `TBD` (`val_eer` = `TBD` %, averaged across `clean` and `g711_mulaw`).
- **Top-3 weighted XLS-R hidden states (`layer_weights.json`, fallback `head.pt` `layer_logits`):** `TBD` *(from Cell 7 of [notebooks/03_first_results.ipynb](../../notebooks/03_first_results.ipynb); 0 = CNN output, 1–24 = Transformer layers)*.

---

## Known Limitations

1. **Source-dataset confound:** Every real clip in `hindi_v1.csv` comes from **Kathbath** and every fake clip comes from **IndicSynth** or **MLAAD** (and MLAAD groups clips by source text file `mlaad/<system>/g<k>` rather than human speaker IDs). Because real and fake labels correlate perfectly with source corpus, any residual recording-condition difference not removed by identical preprocessing (`trim_silence`, ~6.7 kHz `band_limit`, tiling, peak normalisation, and phone-channel simulation) can inflate apparent separation. Adding more real Hindi corpora and matched-source synthetic pairs is required before making strong generalisation claims.
2. **Bit-depth mismatch (16-bit fakes vs. 24-bit reals):** Fakes are **16-bit** WAV (`PCM_16`: IndicSynth `24 kHz`, MLAAD `22.05 kHz`) whereas Kathbath reals are **24-bit** FLAC (`PCM_24`, `16 kHz`, `.m4a` container), audited across all `13,095` unique clips in [notebooks/01_explore_indicsynth.ipynb](../../notebooks/01_explore_indicsynth.ipynb); real clips are also shorter (`5.74 s` median; `2.4%` / `80` clips `> 10 s`) than fake clips (`8.16 s` median; `30.1%` / `2,926` clips `> 10 s`, led by `mlaad/IndicF5` at `14.34 s` median). Although `load_clip` resamples to 16 kHz `float32`, band-limits near 6.7 kHz, uses onset-aligned 4 s crops (`0` clips `< 4.0 s`), and peak-normalises to `0.95`, the underlying quantization noise floor differs on `clean` audio — another reason phone-channel presets (8-bit G.711 μ-law/A-law, 12 kbps Opus) are our headline metric.
3. **AASIST zero-shot domain mismatch:** AASIST is an English studio-trained model (ASVspoof 2019 LA) scored without retraining (on `clean`, `g711_mulaw`, and `opus_nb` only). An early sanity-check sample showed it rating real Hindi clips as more fake than cloned ones (logit sign `out[:, 0] - out[:, 1]` was verified against `clovaai/aasist` rather than flipping labels).
4. **Licence boundary:** Both IndicSynth and MLAAD are **CC BY-NC 4.0** (non-commercial research and portfolio use only; see [docs/licences.md](../licences.md)). Any commercial deployment requires retraining on permissively licensed data.
5. **Mobile codec gap & v0 scope:** Mobile **AMR-NB / AMR-WB** is not included in the current preset grid because the installed `ffmpeg` lacks `opencore-amr`; only the lightweight `LayerWeightedHead` on frozen XLS-R features is trained in v0, and Indian-accented English (`Svarah`) is not yet evaluated.

---

## Next Steps

- Run `notebooks/03_first_results.ipynb` after Claude Code finishes Weeks 3–4 Tasks 3 and 5 (`aasist-zeroshot` and `xlsr-head-v0`) and replace all `TBD` cells above with the observed numbers.
- Inspect false negatives / false positives across `test_unseen` systems (`freevc24` VC vs. MLAAD TTS systems).
- Proceed to Weeks 5–6: selective encoder fine-tuning, distillation to a compact model, CoreML export, and the `demo/` upload-a-clip app.
