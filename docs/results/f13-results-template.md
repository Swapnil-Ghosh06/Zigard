# Zigard F13 Results (**Zigard 2 Preview** `v2` and **Zigard 2 Open** `v2c`) — Report Template

> **Status:** Template (`TBD`). Populate every `TBD` cell strictly from `runs/` CSV outputs once Zigard 2 Preview (`v2`) and Zigard 2 Open (`v2-commercial` / `v2c`) training, live evaluation, leave-one-tool-out runs, and `~60 s` demo checks finish.  
> **Previous report (Zigard 1 `v1`):** [docs/results/v1-results.md](v1-results.md) · **Licences:** [docs/licences.md](../licences.md) · **False-alarm analysis (`A15`):** [notebooks/04_false_alarms.ipynb](../../notebooks/04_false_alarms.ipynb)

**Runs (to fill when complete):**
- `v1` on `hindi_v3` (matched baseline): `TBD`
- `v2` (`xlsr-head-v2`, all data): `TBD`
- `v2-commercial` (`xlsr-head-v2c`, commercial-only data): `TBD`
- Before/after comparison (`compare_runs.py`): `TBD`

---

## 1. What Changed Since `v1`

- **New real Hindi voices:**
  - **IndicVoices** (`ai4bharat/IndicVoices`, `CC BY 4.0`): speaker-split across `train` / `val` / `test` (mostly unscripted speech).
  - **Lahaja** (`ai4bharat/Lahaja`, `MIT` / `CC BY 4.0`): held out as an unseen **test-only** real corpus in `test` / `test_unseen` (multi-accent Hindi).
- **Self-generated Hindi fakes (`zigard_gen`, permissive licences):**
  - **Chatterbox Multilingual** (`chatterbox_mtl`, `MIT`): zero-shot voice cloning TTS (`train` / `val` / `test`).
  - **Indic Parler-TTS** (`indic_parler`, `Apache 2.0`): description-conditioned TTS (`train` / `val` / `test`).
  - **OpenVoice V2** (`openvoice_v2`, `MIT`): tone-colour voice conversion (`train` / `val` / `test`).
- **New held-out test tool:**
  - **IndicF5** (`indicf5_own`, `CHECK` — HF tag `MIT`, README lacks Licence section): self-generated fakes placed in **`test_unseen` only** (never in training).
- **Two trained models from the shared `hindi_v3` data build:**
  - **`v2`:** trained on all data (research and demo).
  - **`v2-commercial`:** trained strictly on licence-safe commercial sources only (Kathbath, FLEURS, IndicVoices, Lahaja, and our own generated fakes; excluding non-commercial `IndicSynth` and `MLAAD`).

---

## Data Summary (`hindi_v3`)

### Real Sources

Counts read directly from `data/manifests/hindi_v2.csv`, `data/manifests/parts/hindi_indicvoices.csv`, `data/manifests/speaker_split_indicvoices.json`, and `data/manifests/parts/hindi_lahaja.csv`.

| source | clips | speakers | splits used |
|---|---:|---:|---|
| `kathbath` (`hindi_v2.csv`) | 3,361 unique (4,060 rows) | 101 | `train` (2,349), `val` (313), `test` (699), `test_unseen` (699, mirrored from `test`) |
| `fleurs` (`hindi_v2.csv`) | 2,751 unique (3,164 rows) | 1,696* | `train` (2,104), `val` (234), `test` (413), `test_unseen` (413, mirrored from `test`) |
| `indicvoices` (`parts/hindi_indicvoices.csv`) | 6,029 | 1,725 | `train` (4,213), `val` (915), `test` (901) |
| `lahaja` (`parts/hindi_lahaja.csv`) | 5,630 | 132 | `test` / `test_unseen` only |

\* In `hindi_v2.csv`, `fleurs` `speaker` IDs are prompt-ID groups (`fleurs/<split>/<prompt_id>`) rather than unique human speaker IDs.

### Self-Generated Fake Tools (`zigard_gen`)

Source and licence details are tracked in [docs/f13-sources.md](../f13-sources.md). Across all four tools, **0 jobs failed**; every dropped clip was removed by the trimmed `4 s` minimum floor (matching real clips so length cannot leak real vs. fake, which leaves three tools below a 90% keep rate).

| tool | type | planned clips | splits | held out? | generated (kept >=4 s) | licence |
|---|---|---:|---|---|---|---|
| `indic_parler` | Description-conditioned TTS (4 Hindi voices: Rohit, Divya, Aman, Rani) | 1,000 | `train` / `val` / `test` | No | 835 / 1,000 (83.5%) | Apache 2.0 ([docs/f13-sources.md](../f13-sources.md)) |
| `chatterbox_mtl` | Zero-shot voice cloning TTS | 500 | `train` / `val` / `test` | No | 423 / 500 (84.6%) | MIT ([docs/f13-sources.md](../f13-sources.md)) |
| `openvoice_v2` | Tone-colour voice conversion | 2,000 | `train` / `val` / `test` | No | 1,952 / 2,000 (97.6%) | MIT ([docs/f13-sources.md](../f13-sources.md)) |
| `indicf5_own` | Zero-shot voice cloning TTS | 558 | `test_unseen` only | Yes | 440 / 558 (78.9%) | CHECK — HF tag `MIT`, README lacks Licence section ([docs/f13-sources.md](../f13-sources.md)) |

### Data (`hindi_v3`)

The combined `hindi_v3` manifest contains **36,232 clips** across **3,748 speakers**, with the speaker-overlap leak check passed. All **16,958** clips from `hindi_v2` preserve their existing split assignments; **Lahaja** appears only in `test` / `test_unseen`, and **`indicf5_own`** appears only in `test_unseen`.

### Generation Rules

- **Prompts:** Hindi transcripts sampled from `data/manifests/texts_hi.csv` (25–160 characters).
- **Audio format:** 16-bit PCM `.wav` files generated per tool (`data/gen/<tool>/`), later standardized to Zigard's mono 16 kHz `float32` pipeline input.
- **Minimum duration filter:** Generated clips shorter than 4 s are dropped by `gen_part` before manifest inclusion.
- **Speaker & split hygiene:** No speaker appears in more than one split (`train`, `val`, `test`, `test_unseen`).
- **Held-out cloning system:** `indicf5_own` is strictly confined to `test_unseen` and never used in training; default tool watermarks (`PerTh` on `chatterbox_mtl`, `wavmark` on `openvoice_v2`) are kept intact and audited via the leave-one-tool-out protocol below.

### Plan Changes

- **Incremental feature cache (`data/features/xlsr300m_v3`):** copies existing cached features by file path and encodes only newly added clips instead of a full re-cache (keeping the original `data/features/xlsr300m` cache intact).
- **Channel preset subset & `test_unseen` reuse:** training and evaluation use `clean`, `g711_mulaw`, and `opus_nb` (replacing the 6-preset sweep); `test_unseen` real clips copy the `test` split's cached features.
- **Cached evaluation:** evaluation scores are computed directly from the cached features (verified identical to live feature extraction: diff `0.0`).
- **Scoped leave-one-family-out (LOTO) & pseudo calls:** LOTO runs only for the three newly added training families (`openvoice_v2`, `chatterbox_mtl`, `indic_parler`); whole-call `~60 s` pseudo calls run through `g711_mulaw` (`<= 10` calls per group).

---

## 2. `v1` vs. `v2` vs. `v2-commercial` Across All 6 Phone Presets

Evaluated on matched rows of `hindi_v3` (`test` = seen cloning tools; `test_unseen` = held-out cloning tools including `indicf5_own`). Lower is better.

| Preset | `v1` `test` EER | `v2` `test` EER | `v2-commercial` `test` EER | `v1` `test_unseen` EER | `v2` `test_unseen` EER | `v2-commercial` `test_unseen` EER |
|---|---:|---:|---:|---:|---:|---:|
| `clean` | TBD | TBD | TBD | TBD | TBD | TBD |
| `g711_mulaw` | TBD | TBD | TBD | TBD | TBD | TBD |
| `g711_alaw` | TBD | TBD | TBD | TBD | TBD | TBD |
| `opus_nb` | TBD | TBD | TBD | TBD | TBD | TBD |
| `g722` | TBD | TBD | TBD | TBD | TBD | TBD |
| `g711_mulaw_noisy` | TBD | TBD | TBD | TBD | TBD | TBD |

- **Notes / per-real-source breakdown (`kathbath`, `fleurs`, `indicvoices`, `lahaja`):** `TBD`
- **Notes / `FPR @ 5% FNR` summary (`test_unseen` goal `≤ 5%` for `v2`):** `TBD`

---

## 3. Leave-One-Tool-Out Evaluation (`v2`)

Each row removes one training tool family from `v2` training and reports `test_unseen` EER (and left-out-family EER) to measure generalisation across cloning architectures and watermarks.

| Tool Family Left Out | `test_unseen` EER | Left-Out Family EER | Notes |
|---|---:|---:|---|
| `xtts_v2` (IndicSynth + MLAAD) | TBD | TBD | |
| `mlaad/Indri-TTS-0.1` | TBD | TBD | |
| `mlaad/OmniVoice` | TBD | TBD | |
| `mlaad/Ringg Squirrel TTS v1.0` | TBD | TBD | |
| `mlaad/Veena` | TBD | TBD | |
| `chatterbox_mtl` (Chatterbox Multilingual) | TBD | TBD | Checks PerTh watermark reliance |
| `indic_parler` (Indic Parler-TTS) | TBD | TBD | |
| `openvoice_v2` (OpenVoice V2) | TBD | TBD | Checks `wavmark` watermark reliance |

---

## 4. Whole-Call Demo Check (`~60 s` Calls)

Evaluated with `zigard.predict.Predictor` on `~60 s` speaker-consistent real calls and `~60 s` stitched unseen-tool fake calls:

| Model | Real Calls Flagged `Likely Cloned` | Target | Unseen-Tool Fake Calls Caught (`Likely Cloned`) | Target |
|---|---:|---:|---:|---:|
| `v1` (reference baseline) | `12%` | — | `100%` | — |
| `v2` | TBD | `≤ 5%` | TBD | `≥ 95%` |
| `v2-commercial` | TBD | report-only | TBD | report-only |

- **Per-held-out-system `~60 s` catch rate (`v2` / `v2-commercial`):** `TBD`

---

## 5. False Alarms (`v1` vs. `v2`)

Baseline analysis for `v1` is recorded in [notebooks/04_false_alarms.ipynb](../../notebooks/04_false_alarms.ipynb) (`A15`). Compare `v1` vs. `v2` (and `v2-commercial`) false alarms after retraining:

| False-Alarm Slice | `v1` (see `04_false_alarms.ipynb`) | `v2` | `v2-commercial` |
|---|---|---|---|
| Single real clips (`likely cloned` / `unsure`) | TBD | TBD | TBD |
| `~60 s` same-speaker real calls (`likely cloned` / `unsure`) | TBD | TBD | TBD |
| Outlier quiet / gated speakers (e.g. `hi-846`, `< -65 dBFS` floor) | TBD | TBD | TBD |
| By real corpus (`kathbath`, `fleurs`, `indicvoices`, `lahaja`) | TBD | TBD | TBD |

- **Qualitative comparison (`v1` vs. `v2` listening & acoustic shifts):** `TBD`

---

## 6. Watermark Caveat

Both **Chatterbox Multilingual** (Resemble's **PerTh** watermark) and **OpenVoice V2** (**`wavmark`** watermark) embed audio watermarks by default, and we keep those watermarks intact rather than stripping them. Because a classifier trained on watermarked synthetic clips might learn the watermark signal instead of genuine voice-cloning artefacts, the **leave-one-tool-out** runs in Section 3 (leaving out `chatterbox_mtl` and `openvoice_v2` individually, and checking performance on non-watermarked tools) test whether `v2` relies on watermarks or generalises without them.

- **Findings once Section 3 completes:** `TBD`
