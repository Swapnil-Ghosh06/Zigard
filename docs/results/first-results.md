# Zigard v0 — First Model Results (Hindi Phone-Channel Evaluation)

**Status:** Draft scaffold — awaiting real run outputs (`runs/*-aasist-zeroshot/` and `runs/*-xlsr-head-v0/`) from Weeks 3–4 Tasks 3 and 5.  
**Analysis notebook:** [notebooks/03_first_results.ipynb](../../notebooks/03_first_results.ipynb) · **Spec:** [v1.1 design spec](../superpowers/specs/2026-11-30-zigard-voice-clone-detector-design.md) · **Licences:** [dataset licences](../licences.md)

---

## Setup

- **Dataset (`data/manifests/hindi_v1.csv`):**
  - **Real (`bonafide`):** Kathbath (`ai4bharat/Kathbath`, Hindi).
  - **Seen cloning systems (train / val / `test`):** IndicSynth `xtts_v2`; MLAAD `mlaad/tts_models_multilingual_multi-dataset_xtts_v2`, `mlaad/Indri-TTS-0.1`, `mlaad/OmniVoice`, `mlaad/Ringg Squirrel TTS v1.0`, `mlaad/Veena`.
  - **Held-out cloning systems (`test_unseen` only):** IndicSynth `freevc24` (voice conversion); MLAAD `mlaad/IndicF5`, `mlaad/VoxCPM2`, `mlaad/Voxtral`, `mlaad/tts_models_multilingual_multi-dataset_bark`.
- **Preprocessing (`zigard.data.audio.load_clip`):** Mono 16 kHz float32, leading/trailing silence trimmed (`40 dB`), Kaiser band-limited (~6.7 kHz cutoff), 4 s crops (short clips tiled, not zero-padded), peak-normalised to `0.95`.
- **Phone presets (`zigard.channel.simulator.PRESETS`):** `clean`, `g711_mulaw`, `g711_alaw`, `opus_nb`, `g722`, `g711_mulaw_noisy`.
- **Models compared:**
  1. **AASIST (zero-shot baseline):** Published English weights (`clovaai/aasist`), evaluated without Hindi fine-tuning; fake logit = `out[:, 0] - out[:, 1]`.
  2. **Zigard v0:** Frozen `facebook/wav2vec2-xls-r-300m` (25 hidden states, time mean + std = 2048-D per layer) + `LayerWeightedHead` trained with random channel preset sampling per epoch.

---

## Headline Summary (Phone-Channel Audio First)

| Split | Condition | AASIST EER (%) | Zigard v0 EER (%) | AASIST FPR@5%FNR (%) | Zigard v0 FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|
| `test` (seen cloners) | Phone-channel mean (non-`clean`) | TBD | TBD | TBD | TBD |
| `test` (seen cloners) | `clean` | TBD | TBD | TBD | TBD |
| `test_unseen` (held-out cloners) | Phone-channel mean (non-`clean`) | TBD | TBD | TBD | TBD |
| `test_unseen` (held-out cloners) | `clean` | TBD | TBD | TBD | TBD |

---

## Full Breakdown (Split × Preset)

*(Paste the generated table from Cell 3 of [notebooks/03_first_results.ipynb](../../notebooks/03_first_results.ipynb) once runs complete.)*

| Split | Preset | `n_real` | `n_fake` | AASIST EER (%) | Zigard v0 EER (%) | Δ EER (pp) | AASIST FPR@5%FNR (%) | Zigard v0 FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test` | `g711_mulaw` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test` | `g711_alaw` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test` | `opus_nb` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test` | `g722` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test` | `g711_mulaw_noisy` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test` | `clean` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test_unseen` | `g711_mulaw` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test_unseen` | `g711_alaw` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test_unseen` | `opus_nb` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test_unseen` | `g722` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `test_unseen` | `g711_mulaw_noisy` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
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

1. **Source-dataset confound (Spec v1.1):** Every real Hindi clip in `hindi_v1.csv` comes from **Kathbath**, while every fake Hindi clip comes from **IndicSynth** or **MLAAD** (and MLAAD uses text-file speaker groups `mlaad/<system>/g<k>` rather than human speaker IDs). Because real and fake labels correlate perfectly with source corpus, any residual recording-condition difference not removed by identical preprocessing (`trim_silence`, ~6.7 kHz `band_limit`, tiling, peak normalisation, and phone-channel simulation) can inflate apparent separation. Adding more real Hindi corpora and matched-source synthetic pairs is required before making strong generalisation claims.
2. **Bit-depth & container mismatch (16-bit fakes vs. 24-bit reals):** Verified on the downloaded clips in `data/manifests/parts/hindi_indicsynth_kathbath.csv`: **Kathbath** reals are `16 kHz FLAC PCM_24` (24-bit) whereas **IndicSynth** fakes are `24 kHz WAV PCM_16` (16-bit; **MLAAD** WAVs are also 16-bit). Although `load_clip` resamples and normalises to `float32`, the underlying quantization noise floor differs between 16-bit and 24-bit recordings on `clean` audio — another reason phone-channel presets (8-bit G.711 μ-law/A-law, 12 kbps Opus) are our headline metric.
3. **Licence boundary:** Both IndicSynth and MLAAD are **CC BY-NC 4.0** (non-commercial research and portfolio use only; see [docs/licences.md](../licences.md)). Any commercial deployment requires retraining on permissively licensed data.
4. **Mobile codec gap:** Mobile **AMR-NB / AMR-WB** is not included in the current preset grid because the installed `ffmpeg` lacks `opencore-amr`.
5. **Frozen encoder & Hindi-only scope in v0:** Only the lightweight `LayerWeightedHead` is trained here, and Indian-accented English (`Svarah`) is not yet evaluated.

---

## Next Steps

- Run `notebooks/03_first_results.ipynb` after Claude Code finishes Weeks 3–4 Tasks 3 and 5 (`aasist-zeroshot` and `xlsr-head-v0`) and replace all `TBD` cells above with the observed numbers.
- Inspect false negatives / false positives across `test_unseen` systems (`freevc24` VC vs. MLAAD TTS systems).
- Proceed to Weeks 5–6: selective encoder fine-tuning, distillation to a compact model, CoreML export, and the `demo/` upload-a-clip app.
