# Zigard

**Detecting cloned voices in Indian phone-call audio.**

Zigard is a research detector that takes a short audio clip, the kind you would hear on a phone
call, and scores how likely it is that the voice is synthetic: a text-to-speech or voice-conversion
clone rather than a real person. v1 targets **Hindi** first, with **Indian English** to follow.

Most public anti-spoofing models are trained on studio-quality English. Fraud calls in India are
neither: they are in Indian languages and they arrive through narrowband phone codecs (G.711, Opus,
G.722) that strip away much of the detail those detectors rely on. Zigard is trained and evaluated
on audio passed through simulated phone channels, and it reports results on cloning systems it
never saw during training.

> **Status:** research prototype, not a product. Several training datasets are licensed
> **non-commercial only** (see [Licences](#datasets-and-licences)). Do not deploy it to make
> decisions about real people.

---

## Contents

- [Headline results](#headline-results)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [End-to-end pipeline](#end-to-end-pipeline)
- [Conventions and hard rules](#conventions-and-hard-rules)
- [Evaluation methodology](#evaluation-methodology)
- [Shortcut checks (confounds)](#shortcut-checks-confounds)
- [Datasets and licences](#datasets-and-licences)
- [Outputs: what a run directory contains](#outputs-what-a-run-directory-contains)
- [Using Zigard from Python](#using-zigard-from-python)
- [Testing](#testing)
- [How the work is organised](#how-the-work-is-organised)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)

---

## Headline results

Zigard v0 (frozen XLS-R 300M plus a small trained head) compared with a published AASIST model used
zero-shot. Lower is better for both metrics. Full tables:
[v1 (with FLEURS + before/after)](docs/results/v1-results.md) · [v0](docs/results/first-results.md).

| Split | Condition | AASIST EER | Zigard v0 EER | Zigard v0 FPR @ 5% FNR |
|---|---|---:|---:|---:|
| `test` (cloners seen in training) | clean | 65.7% | **0.70%** | 0.00% |
| `test` | phone codecs (μ-law, Opus) | 49.6% | **0.70%** | 0.00% |
| `test_unseen` (held-out cloners) | clean | 74.7% | **6.7%** | 9.2% |
| `test_unseen` | phone codecs (μ-law, Opus) | 62.6% | **8.1%** | 15.4% |

- On held-out cloners, Zigard v0 gets **7.2–10.7% EER** across the phone presets. English AASIST
  scores around or worse than chance on Hindi phone audio.
- The hardest unseen system is **Voxtral**: 17.5% EER averaged over phone presets, 22.9% on noisy μ-law.
- These numbers come with caveats. The original real clips all came from one corpus. Work in
  progress tests whether that inflated them: see [Shortcut checks](#shortcut-checks-confounds).

![Zigard v1 EER across all 6 phone presets and before/after ablation on held-out cloners](docs/results/assets/zigard_v1_results.png)

![Zigard Gradio demo showing a real Hindi clip scored LIKELY REAL (green) and a cloned clip scored LIKELY CLONED (red)](docs/results/assets/zigard_demo.gif)

> **Try it locally:** `uv run python demo/app.py` (uses `runs/2026-12-02-xlsr-head-v1`). Full model card: [docs/model-card.md](docs/model-card.md).

---

## How it works

```
audio file ──► load_clip ──► channel simulator ──► 4 s crop ──► XLS-R 300M (frozen) ──► LayerWeightedHead ──► score
               (preprocess)   (ffmpeg codec)                    25 hidden states         learned layer mix      higher =
                                                                mean+std pooled          + MLP                  more fake
```

### 1. Preprocessing: `zigard.data.audio.load_clip`

Every clip, real or fake and whatever its native format, goes through the same steps, so the
dataset a clip came from cannot leak through as a format artefact:

1. Read the file (soundfile; ffmpeg fallback for MP3/M4A), mix down to mono.
2. **Round to the 16-bit PCM grid** (`quantize_16bit`, no dither). This removes the extra
   low-order detail of 24-bit sources. Added in preprocessing version 2.
3. Resample to **16 kHz**.
4. Trim leading and trailing silence (frames more than **40 dB** below the loudest 20 ms frame).
5. Band-limit to about **6.7 kHz** with a Kaiser-sinc round trip through 14 kHz. This erases
   differences in each source's native bandwidth.
6. Reject clips shorter than **1 s**; cut to at most **10 s**.
7. Peak-normalise to **0.95**.

`PREPROCESS_VERSION` (now **2**) is recorded in feature caches and run configs, so results produced
under different preprocessing are never silently mixed.

### 2. Phone-channel simulation: `zigard.channel.simulator`

Each clip is re-encoded through ffmpeg and decoded back to 16 kHz float32:

| Preset | Codec | Sample rate | Notes |
|---|---|---|---|
| `clean` | none | 16 kHz | Preprocessed audio, no codec |
| `g711_mulaw` | G.711 μ-law | 8 kHz | Classic landline / VoIP |
| `g711_alaw` | G.711 A-law | 8 kHz | European / Indian PSTN variant |
| `opus_nb` | Opus | 8 kHz | 12 kbit/s narrowband (WhatsApp-style VoIP) |
| `g722` | G.722 | 16 kHz | Wideband HD voice |
| `g711_mulaw_noisy` | G.711 μ-law | 8 kHz | Plus white noise at 15 dB SNR |

Training samples a random preset for each clip each epoch. Evaluation reports every preset separately.
`presets_fingerprint()` hashes the preset definitions and is stored with caches and runs.

### 3. Fixed 4-second crops: `zigard.data.dataset.ClipDataset`

Train clips are randomly cropped. Validation and test clips are cropped from **speech onset** so
results are repeatable. Clips shorter than 4 s after trimming are dropped when the manifest is
built: otherwise clip length alone separates real from fake (see the duration control below).

### 4. Model: `zigard.models`

- **Encoder:** `facebook/wav2vec2-xls-r-300m`, frozen. All **25** hidden states are kept. Each one
  is pooled over time as mean + std, giving 2,048 dims per layer.
- **Head:** `LayerWeightedHead`, a softmax-weighted sum over the 25 layers, then a small MLP
  (hidden 256, dropout 0.2), about **525k trainable parameters**. Features are standardised
  with training-set statistics stored in the head.
- Because the encoder is frozen, features are computed once per clip × preset and cached
  (`scripts/cache_features.py`). Training the head then takes minutes, not hours.
- **Baseline:** published AASIST weights (`clovaai/aasist`, ASVspoof 2019 LA), run zero-shot via
  `zigard.models.aasist`.

### 5. Training: `zigard.train.train_head`

AdamW (lr 1e-3, weight decay 1e-4), batch 64, up to 30 epochs. Early stopping (patience 5) uses
**validation loss** on the `clean` + `g711_mulaw` presets. Validation EER is also logged, but it
saturated at 0 in v0, so it can't be used to pick a checkpoint.

---

## Repository layout

```
src/zigard/
  data/
    audio.py        load_clip, quantize_16bit, trim_silence, band_limit, normalize, PREPROCESS_VERSION
    dataset.py      ClipDataset: crops + channel simulation as a torch Dataset
    manifest.py     manifest schema, speaker splits, leak checks
    sources.py      per-dataset row builders (IndicSynth, Kathbath, MLAAD, FLEURS), download helpers
    build.py        merging manifest parts into one split manifest
  channel/
    simulator.py    PRESETS, apply_channel(), random_channel(), presets_fingerprint()
  features/
    encode.py       encode_split: batched encoding with per-clip failure isolation
    cache.py        FeatureStore: on-disk float16 feature cache, load_split
  models/
    ssl.py          SSLEncoder (XLS-R wrapper)
    head.py         LayerWeightedHead, XLSRDetector, load_head
    aasist.py       AASIST baseline wrapper (+ _aasist_vendored.py)
    base.py         Detector interface
  train/
    train_head.py   HeadConfig, train_head
  eval/
    metrics.py      compute_eer, fpr_at_fnr
    harness.py      score_clips, summarize, summarize_by_system, summarize_by_real_source, save_run
    controls.py     duration_only_eer
  provenance.py     git sha / dirty flag / preprocess version / preset fingerprint for every run

scripts/            command-line entry points (see the pipeline below)
tests/              pytest suite, mirrors src/
notebooks/          exploration and result analysis (import from zigard, never copy code)
docs/
  superpowers/specs/   design spec (the source of truth for decisions)
  superpowers/plans/   implementation plans, one per feature batch
  results/             written-up results
  licences.md          verified licence for every dataset
  TASKS.md             task board shared by both agents
data/   (gitignored)   raw audio, manifests, feature caches, weights
runs/   (gitignored)   one directory per training or evaluation run
```

---

## Setup

**Requirements**

- Python **3.12**, managed with [uv](https://docs.astral.sh/uv/).
- **ffmpeg** on `PATH`, built with `libopus` and `g722` (Homebrew's build has both). AMR is not
  used; most ffmpeg builds lack `opencore-amr`.
- Developed on an Apple Silicon Mac (M3, 24 GB). PyTorch uses **MPS** when available, otherwise CPU.
  Anything with ~16 GB of RAM should work; feature caching is the slow step.
- A Hugging Face account. Several datasets are gated (see below).

**Install**

```bash
git clone <this repo> && cd Zigard
uv sync                      # creates .venv from uv.lock
uv run pytest -q             # should be all green
hf auth login                # needed for gated datasets and XLS-R download
```

Always run commands as `uv run ...`, and add packages with `uv add <pkg>`, never `pip install`.

---

## End-to-end pipeline

All data lands in `data/`, and all outputs in `runs/<YYYY-MM-DD>-<run-name>/`. Both are gitignored.

### Step 1: Get dataset access

Accept the terms on Hugging Face for each gated dataset:

- [ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath): real Hindi speech (gated)
- [mueller91/MLAAD](https://huggingface.co/datasets/mueller91/MLAAD): multilingual TTS fakes (gated, CC BY-NC 4.0)
- [vdivyasharma/IndicSynth](https://huggingface.co/datasets/vdivyasharma/IndicSynth): Indian-language fakes
- [google/fleurs](https://huggingface.co/datasets/google/fleurs): real Hindi speech (ungated)

Record every source you download, with its licence, in `data/SOURCES.md` (template:
[docs/data-sources-template.md](docs/data-sources-template.md)).

### Step 2: Download audio and write unsplit manifest parts

```bash
uv run python scripts/fetch_hindi.py --per-system 1000     # IndicSynth fakes + Kathbath reals, speaker split
uv run python scripts/fetch_mlaad_hindi.py                 # 9 MLAAD Hindi systems, ~3.6 GB
uv run python scripts/fetch_fleurs_hindi.py                # FLEURS hi_in reals (second real source)
```

`fetch_hindi.py` splits speakers into train/val/test **before** choosing clips. That way the
held-out voice-conversion system (`freevc24`) is drawn only from test speakers, for both its source
and target voices. Only the parquet row groups that hold the chosen clips are downloaded. Each script
is resumable and writes a part to `data/manifests/parts/`.

### Step 3: Build the split manifest

```bash
uv run python scripts/build_manifest.py --parts data/manifests/parts/*.csv \
    --speaker-split data/manifests/speaker_split_hi.json data/manifests/speaker_split_fleurs.json \
    --heldout freevc24 mlaad/IndicF5 mlaad/VoxCPM2 mlaad/Voxtral \
              mlaad/tts_models_multilingual_multi-dataset_bark \
    --out data/manifests/hindi_v2.csv
```

This merges the parts and assigns splits. It drops clips under 4 s after trimming, and **fails** if a
speaker appears in two splits or a held-out system appears outside `test_unseen`. Real test clips
are copied into `test_unseen`, so that split has both classes.

Current manifest `hindi_v2.csv`: **16,958 rows** (Kathbath + FLEURS reals; IndicSynth + MLAAD fakes).

### Step 4: Cache XLS-R features

```bash
uv run python scripts/cache_features.py --manifest data/manifests/hindi_v2.csv
```

This runs every clip × preset through the frozen encoder once, and takes about **3.5 h** on an M3. Options:
`--splits`, `--presets`, `--val-presets`, `--batch-size 8`, `--workers 4`, `--limit N` (speed test).
It is resumable per (split, preset). Clips that fail to load or encode are written to
`<split>/<preset>.failures.csv` instead of crashing the run. If the cache's preprocessing version
or preset fingerprint doesn't match the code, the cache is treated as stale: delete
`data/features/xlsr300m` and re-run.

### Step 5: Train the head

```bash
uv run python scripts/train_head.py --manifest data/manifests/hindi_v2.csv --run-name xlsr-head-v1
```

This writes `runs/<date>-xlsr-head-v1/` with `head.pt`, `history.csv` (train loss, val loss, val EER
per epoch), `layer_weights.json` and test metrics from the cached features.

### Step 6: Evaluate live, end to end from audio

```bash
uv run python scripts/evaluate.py --manifest data/manifests/hindi_v2.csv \
    --model zigard --head runs/<date>-xlsr-head-v1 \
    --splits val test test_unseen --presets clean g711_mulaw opus_nb \
    --run-name zigard-v1-pp2
```

| Flag | Meaning |
|---|---|
| `--model` | `zigard` (needs `--head`), `aasist` (zero-shot; run `scripts/download_weights.py aasist` first), or `constant` (wiring check, EER 0.5) |
| `--splits` | default `test test_unseen`; add `val` to get validation thresholds for the per-source report |
| `--presets` | any of the six preset names |
| `--raw-control` | AASIST only: also score the unpreprocessed audio using AASIST's own input recipe |

At about **5 clips/s** on an M3, a full three-split, three-preset run takes about 1.5 h. Progress is printed
as it goes.

### Step 7: Compare runs

```bash
uv run python scripts/compare_runs.py \
    --runs runs/<A> runs/<B> runs/<C> --labels v0-pp1 v0-pp2 v1-pp2 \
    --out runs/<date>-v12-before-after
```

This compares the runs only on the clips **every** run scored, and writes `before_after.csv` (long)
and `before_after_wide.csv` (EER and false-alarm rate side by side per split × preset × real source).

---

## Conventions and hard rules

| Rule | Value |
|---|---|
| Model input | mono, **16 kHz**, float32 in **[-1, 1]**, max **10 s**; clips under **1 s** rejected |
| Labels | **1 = fake / cloned**, **0 = real** |
| Scores | **higher = more likely fake** |
| Manifest columns (exact) | `path,label,speaker,language,system,split,source` |
| Real clips | `system = "bonafide"` |
| Splits | `train`, `val`, `test`, `test_unseen` |
| Speakers | no speaker appears in two splits |
| Held-out cloners | appear **only** in `test_unseen` |
| Audio in git | **never**: `data/` and `runs/` are gitignored |
| Data sources | public datasets only, no self-recorded audio; each source + licence recorded in `data/SOURCES.md` |

The full set of agent and contributor rules is in [AGENTS.md](AGENTS.md).

---

## Evaluation methodology

### Splits

| Split | Real clips | Fake clips | Purpose |
|---|---|---|---|
| `train` | train speakers | seen systems | fit the head |
| `val` | val speakers | seen systems | early stopping, operating thresholds |
| `test` | test speakers | seen systems | in-distribution accuracy |
| `test_unseen` | the same test reals | **held-out systems only** | generalisation to new cloning tools |

Held-out systems: `freevc24` (IndicSynth, voice conversion), and MLAAD's `IndicF5`, `VoxCPM2`, `Voxtral`
and `bark`. Seen systems: IndicSynth `xtts_v2`, and MLAAD's `xtts_v2`, `Indri-TTS-0.1`, `OmniVoice`,
`Ringg Squirrel TTS v1.0` and `Veena`.

Speakers come from the dataset's speaker IDs. MLAAD has no speaker IDs, so its clips are grouped by
source-text file. FLEURS has no speaker IDs either, so each FLEURS split is pinned to the matching
Zigard split (FLEURS train speakers differ from its dev/test speakers).

### Metrics

- **EER** (equal error rate): the point where the false-alarm rate equals the miss rate. It does not
  depend on a threshold, which makes it good for comparing models.
- **FPR @ 5% FNR**: the share of real callers wrongly flagged when the threshold is set to catch
  95% of clones. This is closer to how a deployed detector would be tuned.
- **FPR at val threshold** (per-source report): the threshold is fixed on **validation** fakes at a
  5% miss rate, then applied to test. This is the honest operating-point number, since the threshold
  is not tuned on test.

### Breakdowns written by every run

- `metrics.csv`: split × preset
- `metrics_by_system.csv`: split × preset × cloning system
- `metrics_by_real_source.csv`: split × preset × real-clip source (Kathbath vs FLEURS)

---

## Shortcut checks (confounds)

A detector can score well by learning something other than "is this voice synthetic". Zigard tests
for that explicitly.

| Shortcut | Check | Status |
|---|---|---|
| **Clip length**: reals were shorter than fakes | `duration_only_eer` scores clips by length alone: 38.7% / 29.2% EER (test / test_unseen) before the fix | Fixed: clips under 4 s dropped, fixed 4 s onset crops |
| **Bandwidth / sample rate**: sources had different native rates | Every clip band-limited to ~6.7 kHz | Fixed in preprocessing |
| **Bit depth**: Kathbath reals are 24-bit, every fake is 16-bit | Score v0 with preprocessing v1 vs v2 (16-bit rounding) and compare | In progress (F12) |
| **Real-source corpus**: in v0 every real clip came from Kathbath | Add FLEURS as a second real source; compare EER for Kathbath reals vs FLEURS reals | In progress (F12) |

**First result of the corpus check** (v0 model, preprocessing v1, EER):

| Split | Preset | FLEURS reals | Kathbath reals |
|---|---|---:|---:|
| `test` | clean / μ-law / Opus | 0.27% / 0.22% / 0.49% | 0.70% / 0.70% / 0.70% |
| `test_unseen` | clean / μ-law / Opus | 9.2% / 10.5% / 11.1% | 6.7% / 8.0% / 8.3% |

The model had never seen a FLEURS clip. It still treats FLEURS reals as real on cloners it was
trained against, so it did not simply learn "Kathbath = real". On held-out cloners, FLEURS reals come
out about 2.5 points worse, so some source effect remains. The next steps are the 16-bit re-run and
a v1 head retrained with FLEURS in its training data.

---

## Datasets and licences

| Dataset | Role | Licence | Commercial use |
|---|---|---|---|
| Kathbath (AI4Bharat), Hindi | real speech | CC0 / CC BY 4.0 (card and tag differ) | yes, with attribution |
| FLEURS (Google), `hi_in` | real speech (second source) | CC BY 4.0 | yes, with attribution |
| IndicSynth, Hindi | fakes (`xtts_v2`, `freevc24`) | CC BY-NC 4.0 | **no** |
| MLAAD v9, `fake/hi/` | fakes (9 systems) | CC BY-NC 4.0 | **no** |
| Svarah (AI4Bharat) | real Indian English (planned) | CC BY 4.0 | yes, with attribution |
| ASVspoof 2019 LA | AASIST baseline training data | ODC-By 1.0 | yes, with attribution |
| IndicVoices (AI4Bharat) | real speech (access requested) | to be verified | to be verified |

Because IndicSynth and MLAAD are **non-commercial**, any model trained on them is research-only. A
commercial version would need to be retrained without them. Verified licence details, links and
official wording are in [docs/licences.md](docs/licences.md).

---

## Outputs: what a run directory contains

```
runs/2026-12-02-zigard-v0-pp1/
  config.json                  CLI arguments + provenance (see below) + n_failed
  scores.csv                   one row per clip × preset: split, preset, idx, path, label, system, source, score
  metrics.csv                  EER, FPR@5%FNR per split × preset
  metrics_by_system.csv        ... per cloning system
  metrics_by_real_source.csv   ... per real source, plus FPR at the validation threshold
  failures.csv                 clips that could not be loaded or scored (if any)
```

Training runs add `head.pt`, `history.csv` and `layer_weights.json`.

Every `config.json` contains a `provenance` block:

```json
{
  "git_sha": "...", "git_dirty": false,
  "preprocess_version": 2,
  "presets": ["clean", "g711_mulaw", "..."], "presets_fingerprint": "sha256...",
  "feature_store": {"...": "cache metadata, when cached features were used"}
}
```

Treat a run with `git_dirty: true` as non-reproducible.

---

## Using Zigard from Python

```python
import torch
from pathlib import Path
from zigard.data.audio import load_clip
from zigard.channel.simulator import apply_channel
from zigard.models.ssl import SSLEncoder
from zigard.models.head import XLSRDetector, load_head

head = load_head(Path("runs/2026-12-01-xlsr-head-v0"))
detector = XLSRDetector(SSLEncoder(), head).eval()

wav = load_clip("call.wav")                       # mono 16 kHz float32, preprocessed
wav = wav[: 4 * 16000]                            # the model was trained on 4 s crops
# optionally: wav = apply_channel(wav, "g711_mulaw")   # to test under a phone codec
with torch.no_grad():
    score = detector(torch.from_numpy(wav)[None]).item()
print("fake-likelihood logit:", score)            # higher = more likely cloned
```

Scores are uncalibrated logits. Picking a threshold for a real use case is planned work (F18). Until
then, use the validation threshold in `metrics_by_real_source.csv` as a starting point.

Notebooks in `notebooks/` walk through the data (`01_explore_indicsynth`), what each codec sounds
like (`02_channel_listening`), the first results (`03_first_results`) and Voxtral error analysis
(`04_voxtral_errors`).

---

## Testing

```bash
uv run pytest -q                  # whole suite, ~15 s, no network or GPU needed
uv run pytest tests/data -q       # one area
```

The tests use small synthetic audio and tiny stand-in encoders, so they never download models or
datasets. They cover:

- preprocessing invariants (16-bit rounding, band limit, trimming, length limits)
- codec round trips
- manifest leak checks
- failure isolation in feature caching
- early stopping
- metric correctness
- the per-source and before/after reports

Run the suite before every commit. Red is never committed.

---

## How the work is organised

Two coding agents share this repo, each owning its own folders:

| Folder | Owner |
|---|---|
| `src/`, `tests/`, `configs/`, `scripts/`, `docs/superpowers/` | Claude Code |
| `notebooks/`, `demo/`, `docs/` (everything else) | Antigravity |
| `AGENTS.md`, `docs/TASKS.md`, `pyproject.toml`, `uv.lock` | shared: small edits, committed right away |

When one side needs a change in the other's folder, it adds a row to [docs/TASKS.md](docs/TASKS.md)
instead of making the edit.

Features follow a spec → plan → build → review cycle:

- The **design spec** ([docs/superpowers/specs/](docs/superpowers/specs/)) records what is being
  built and why.
- Each batch of work gets a **plan** ([docs/superpowers/plans/](docs/superpowers/plans/)) with
  test-first tasks.
- Every branch gets a whole-branch code review before it is merged.

Commits are small, one task per commit, with messages like `feat(data): ...` and `docs: ...`.

---

## Known limitations

1. **Real-source confound, partly addressed.** v0 learned from a single real corpus (Kathbath).
   FLEURS now provides a second one. On held-out cloners, FLEURS reals still score worse than
   Kathbath reals.
2. **Seen-cloner numbers are optimistic.** Validation EER hit 0% by epoch 1, and `test` shares
   cloners and the real corpus with training.
3. **Uneven generalisation.** Voxtral and Bark cause most held-out errors. Voxtral clips scored
   near the real clips.
4. **Uncalibrated scores.** There is no fixed operating threshold yet.
5. **Scope.** The encoder is frozen; there is no mobile AMR codec; Hindi only so far (Indian English
   via Svarah is planned); 4 s crops only.
6. **Licences.** The fake datasets are non-commercial, so the trained models are research-only.

---

## Roadmap

Tracked in [docs/TASKS.md](docs/TASKS.md). Highlights:

- **F10 + F12 (in progress):** run provenance, failure-tolerant caching, early stopping on val loss,
  live end-to-end evaluation, per-real-source reports, FLEURS as a second real source, 16-bit
  rounding, and the v1 head retrained on `hindi_v2`.
- **IndicVoices** as a third real source, once access is approved.
- **F15:** fine-tune the top encoder layers.
- **F16:** Indian English (Svarah).
- **F18:** threshold calibration on held-out data.
- **Demo:** an upload-a-clip app, plus CoreML export for on-device use.
