# Zigard: a cloned-voice detector for Indian phone calls (v1 design)

Date: 2026-11-30 · Status: approved in conversation ("let's start building")

## Why

Indian scam calls more and more often use cloned voices ("Papa, I've had an accident, send money on UPI").
Most public detectors are trained on clean English studio audio. They get worse on Hindi or Indian-English
speech that has gone through a narrowband phone line. Zigard targets that gap.

The owner wants two things from it:
1. A deep ML portfolio project: our own data pipeline, training and honest evaluation, not an API wrapper.
2. A credible start for a startup, with banks, fintechs and call centres as customers, and a consumer app later.

## Goals for v1 (about 6 weeks)

- A model that takes a **3–10 s phone-quality clip** in **Hindi or Indian English** and outputs P(cloned).
- A **phone-channel simulator** that turns clean audio into call-like audio.
- A **public evaluation report** showing:
  (a) how an off-the-shelf detector does on Indian phone audio, compared with
  (b) Zigard, broken down by language, by channel condition, and on **a cloning system held out from training**.
- A simple **demo**: upload a clip, get a score.
- Runs on the owner's MacBook Air M3 (24 GB). Colab is only a fallback if training on the Mac is too slow.

## Non-goals for v1

- Listening to live calls, or any phone app.
- Languages other than Hindi and Indian English. Hinglish code-mixing is a stretch goal, and only if data turns up.
- A hosted cloud product or API.
- Recording any audio ourselves. **All data comes from public datasets** (owner's decision).

## Anti-goals (it fails if any of these are true, even if it "works")

- It only catches fakes from cloning systems it saw in training. A held-out system is always kept for testing.
- The headline numbers come from clean audio rather than the phone-channel versions.
- Real and fake clips differ in something trivial (sample rate, silence, loudness, file format) and the model
  learns that instead of the voice. Every clip goes through the same preprocessing.
- A speaker appears in both train and test.

## Data (public only)

| Role | Dataset | Licence (verify before use) | Notes |
|---|---|---|---|
| Real + fake Indian speech (main) | **IndicSynth** (ACL 2025) | CC BY-NC 4.0 | 12 Indian languages incl. Hindi; real clips come from IndicSUPERB/Kathbath, so real and fake are matched |
| Extra real Hindi speech | **Kathbath** (AI4Bharat) | CC0 | Same source as IndicSynth's real side |
| Real Indian-English speech | **Svarah** (AI4Bharat) | to check (gated, HF token) | Indian-accented English |
| English baseline / pretraining | **ASVspoof 2019 LA** | check LICENSE.txt in the official download | Standard benchmark; used to reproduce a known baseline |
| Held-out "unseen cloner" test | **MLAAD** (Hindi part, if present) and/or **HAV-DF** audio | to check | Must come from cloning systems not in the training set |

**Licence warning for the startup path:** IndicSynth is non-commercial. That's fine for research and the portfolio.
A paid product would need the model retrained on commercially usable data, for example fakes we generate ourselves
from CC0 Kathbath speech using permissively licensed open TTS. That's a later phase, not v1.

Raw data lives in `data/` and is never committed. A `data/SOURCES.md` file records where each file came from and its licence.

## Approaches considered

1. **Pretrained speech encoder + small classifier head (chosen).** Use a self-supervised encoder
   (wav2vec2 / XLS-R family, multilingual) as the base, fine-tune or freeze it, and put a light head on top
   (AASIST-style or a pooled MLP). Pros: strongest published results on unseen attacks, and multilingual
   pretraining helps Hindi. Con: the encoder is large (~300M params), so the Mac needs small batches.
2. **AASIST from scratch on raw waveforms.** Small and fast on the Mac. Con: known to generalise worse to
   unseen cloners. **Kept as the off-the-shelf baseline**: its published English checkpoint is the
   "existing detector" in the report.
3. **Hand-built features (LFCC/CQCC) + GMM or small CNN.** Simple and very fast. Con: weak on modern
   neural TTS. Only an extra row in the results table if time allows.

## How it works (decided parts)

- **Phone-channel simulator** (`src/zigard/channel/`): resample to 8 kHz, then one of G.711 μ-law/A-law,
  Opus at low bitrate, or G.722, plus optional background noise, band-limiting and packet loss.
  It's applied randomly during training and in fixed, named presets for evaluation.
  Note: the installed ffmpeg has **no AMR encoder** (the main mobile codec). AMR is a stretch goal that
  needs an ffmpeg built with opencore-amr.
- **Splits:** by speaker, and by cloning system for the held-out test.
- **Metrics:** EER (the standard anti-spoofing metric), plus false alarm rate at a fixed miss rate. Reported
  per language × channel preset × seen/unseen cloner.
- **Experiment logging:** every run saves its config, metrics and plots under `runs/<date>-<name>/`.
  Later, a custom Claude Code skill (`/log-experiment`) will standardise this.
- **Stack:** Python 3.12 via `uv`, PyTorch (MPS backend), torchaudio, Hugging Face `datasets` and
  `transformers`, ffmpeg for codecs, pytest for the pipeline code.

## Repo layout and who owns what

```
src/zigard/{data,channel,models,train,eval}/   Claude Code
tests/                                         Claude Code
configs/                                       Claude Code
notebooks/                                     Antigravity (exploration, plots)
demo/                                          Antigravity (upload-a-clip page)
docs/ (except superpowers/)                    Antigravity (README, report drafts, licence notes)
docs/superpowers/                              Claude Code (specs and plans)
AGENTS.md, docs/TASKS.md                       shared; edit with care
data/, runs/                                   gitignored
```

Rule: each tool edits only its own folders. Shared files change in small commits.

## Left to the builder

- Exact encoder checkpoint and whether to freeze it (decide from memory/speed tests on the Mac).
- The noise source for the channel simulator (any permissively licensed noise set).
- Clip length and batch size.
- Demo technology (Gradio is the default suggestion).

---

## v1.1 changes (2026-12-01, approved: "yes add MLAAD")

**What we learned from the data**
- IndicSynth Hindi has only **two** cloners: `xtts_v2` (TTS) and `freevc24` (voice conversion). There is no vits.
  It has 101 speakers, and every one is both a freevc24 source and a target (~50 targets per source).
- Holding out freevc24 would leave **one** training cloner, which is too few to learn "cloned voice" rather than "xtts_v2".

**Decision: add MLAAD Hindi** (`mueller91/MLAAD`, `fake/hi/`, CC BY-NC 4.0, gated; 9 systems × 1,000 clips, ~3.6 GB).

| Role | Systems |
|---|---|
| Train / val / seen-test | IndicSynth `xtts_v2`; MLAAD `xtts_v2`, `Indri-TTS-0.1`, `OmniVoice`, `Ringg Squirrel TTS v1.0`, `Veena` |
| `test_unseen` only | IndicSynth `freevc24` (VC); MLAAD `IndicF5`, `VoxCPM2`, `Voxtral`, `bark` |

- MLAAD's xtts_v2 stays on the training side because the same model family is already in training via IndicSynth.
- MLAAD system names are prefixed `mlaad/` in the manifest, so they never collide with IndicSynth names.
- MLAAD fakes have no human speaker id. Their "speaker" is a group of the source text file (`mlaad/<system>/g<k>`),
  so a seen system's clips spread over train/val/test without the same source text appearing in two splits.
- Real Hindi clips still come only from Kathbath. **Known limitation:** every real clip comes from one corpus and every fake from
  two others, so the source dataset is still correlated with the label. The identical preprocessing (trim, band-limit, tiling,
  channel) is the mitigation, and the report must say so.

**Models (weeks 3–4)**
- **Baseline = published AASIST** (clovaai/aasist, MIT; weights trained on English ASVspoof 2019 LA), evaluated zero-shot.
  This is the report's "existing detector".
- **Zigard v0 = frozen XLS-R 300M** (`facebook/wav2vec2-xls-r-300m`, Apache 2.0) + a small trained head. Features are mean/std
  pooled per layer and cached once per clip × channel preset. Training samples a random preset per clip each epoch.
  The head learns a weighting over layers, followed by an MLP. This fits the MacBook. Fine-tuning the encoder is a later step.
- Open risk: if Kathbath access never arrives, the fallback for real Hindi speech is Google FLEURS `hi_in` (CC BY 4.0, ungated).
  It has no speaker ids, so speaker-disjoint splits for real clips would be weaker.
