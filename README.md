<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/banner-dark.svg" />
  <img src=".github/readme/banner-light.svg" width="100%" alt="Zigard: was that voice on the call real? A call strip is scanned four seconds at a time and the cloned parts turn red." />
</picture>

<br /><br />

[![Python 3.12](https://img.shields.io/badge/python-3.12-121212?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/uv-managed-121212?style=flat-square&logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Tests](https://img.shields.io/badge/tests-276%20passing-12804B?style=flat-square&logo=pytest&logoColor=white)](#-tests)
[![Model](https://img.shields.io/badge/model-XLS--R%20300M%20%2B%20small%20head-121212?style=flat-square)](docs/model-card.md)
[![Data](https://img.shields.io/badge/data-public%20only-12804B?style=flat-square)](docs/licences.md)
[![Licence: all rights reserved](https://img.shields.io/badge/licence-all%20rights%20reserved-121212?style=flat-square)](LICENSE)
[![Release](https://img.shields.io/badge/release-Zigard%202.2%20Open-121212?style=flat-square)](https://github.com/Swapnil-Ghosh06/Zigard/releases/tag/v0.3.0)
[![Status](https://img.shields.io/badge/status-research%20preview-D4157C?style=flat-square)](#-limits)

**Zigard listens to a phone call and says, in plain words, whether the voice sounds real or cloned, and which parts sounded wrong.**<br />
A **research preview**, built first for **Hindi** calls (Indian English too), for **phone-line audio**, trained on **public data only**.

[See it](#-see-it) · [How it works](#-how-it-works) · [Models](#-models) · [What's new](#-whats-new) · [Quick start](#-quick-start) · [Results](#-results) · [API](#-http-api) · [Tests](#-tests) · [Data](#-data-and-licences) · [Limits](#-limits)

</div>

<br />

## Why Zigard

Voice-cloning scams in India arrive as **Hindi** speech over **8 kHz phone lines** and WhatsApp voice notes, a very different sound from the clean studio English that many public detectors are built around.

Zigard is built for that gap:

- **Hindi first**, with Indian English measured separately.
- **Phone audio by design.** Training and testing run through simulated phone lines, not only clean recordings.
- **Plain answers.** *Sounds real*, *can't tell* or *sounds cloned*, with the 4-second parts that sounded wrong.
- **Open about its misses.** The weak spots and the experiments that failed are written down here too.

> [!IMPORTANT]
> **Research preview.** Zigard's results are probabilistic and can be wrong in both directions: real voices can be flagged and cloned voices missed. Treat a result as a signal, never as proof, and never as the only basis for a legal, financial, employment or other decision. The current public model is **Zigard 2.2 Open**; Zigard 2.1 Open and Zigard 2 Open are earlier releases, and the larger models described below are not released. Research measurements, with their limits, are under [Results](#-results) and [Limits](#-limits); they are not a performance or commercial claim.

<br />

## ✦ See it

▶ **[Watch the 90-second walkthrough video](https://lnkd.in/p/gKtKK_ug)** (research preview, recorded from the local web app).

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/orb-dark.gif" />
  <img src=".github/readme/orb-light.gif" width="380" alt="The Zigard orb: a sphere drawn in characters for a real voice on the left, and in red pixels for a cloned voice on the right. It breathes with a real recording's loudness." />
</picture>

<sub>The website's hero: one sphere, two voices. Characters on the left are a real voice; red pixels on the right are a cloned one. It breathes with a real recording's loudness, and you can drag the seam.</sub>

</div>

<table>
<tr>
<td width="73%"><img src=".github/readme/tour-desktop.gif" alt="Scrolling through the Zigard website on a laptop" /></td>
<td width="27%"><img src=".github/readme/tour-mobile.gif" alt="Scrolling through the Zigard website on a phone" /></td>
</tr>
<tr>
<td align="center"><sub>Desktop</sub></td>
<td align="center"><sub>Phone: its own compact layout</sub></td>
</tr>
</table>

<sub>Screen recordings of Home, How it works, Check a recording and Try your voice, in light and dark, on desktop and phone: [`.github/readme/recordings/`](.github/readme/recordings/). The Try your voice recordings play a public sample (IndicVoices, CC BY 4.0) into the recorder in place of a live microphone. The Check a recording clips were made earlier with Zigard 2, shown there as "v2 (current)".</sub>

> [!NOTE]
> This is the Zigard website in [`web/`](web/): six pre-rendered pages (Home, How it works, Results, For banks, Check a recording, Try your voice) with GSAP + Lenis motion, light and dark themes, and English and Hindi. Every page scores 100 for accessibility and 96 or more for performance in Lighthouse, on desktop and phone. Every answer shown comes from the real Zigard service.

<details open>
<summary><b>Gallery</b></summary>
<br />

| Home (light) | Home (dark) |
|---|---|
| ![Zigard home page, light theme](.github/readme/home-light.jpg) | ![Zigard home page, dark theme](.github/readme/home-dark.jpg) |
| **A cloned sample, checked with Zigard 2.2 Open** | **A real sample, checked with Zigard 2.2 Open (dark)** |
| ![Result: sounds like a cloned voice, with the whole call strip marked red](.github/readme/result-cloned.jpg) | ![Result: sounds like a real person, with the call strip marked green](.github/readme/result-real-dark.jpg) |
| **How it works** | **Results, with the weak spots (internal Zigard 2)** |
| ![How it works page](.github/readme/how.jpg) | ![Results page with real-world recording conditions](.github/readme/research.jpg) |
| **For banks and call centres** | **Try your voice** |
| ![For banks page, dark theme](.github/readme/teams-dark.jpg) | ![Try your voice recorder](.github/readme/voice.jpg) |

<table>
<tr>
<td align="center"><img src=".github/readme/m-home.jpg" width="230" alt="Phone: home" /><br /><sub>Phone: home</sub></td>
<td align="center"><img src=".github/readme/m-result.jpg" width="230" alt="Phone: a real voice, checked" /><br /><sub>Phone: a real sample</sub></td>
<td align="center"><img src=".github/readme/m-research-dark.jpg" width="230" alt="Phone: results page, dark" /><br /><sub>Phone: results (dark)</sub></td>
</tr>
</table>

</details>

### Try your voice

<div align="center">
<img src=".github/readme/voice-words.gif" width="760" alt="The Try your voice recorder: speaking turns into a mound of characters, the recording strip fills from the left, and the spoken Hindi words appear in the middle" />
</div>

Record yourself in the browser and watch your voice turn into characters while your words appear as you speak. Then **download the WAV** or **send it to Zigard** for the same plain answer a call would get.

- **Your recording stays on your device** until you press *Check*. Checked recordings are deleted by the service.
- **Live words use the browser's own on-device speech recognition** (Chrome and Edge), so neither the audio nor the words are sent anywhere. Browsers without it (Brave, Safari, Firefox) show a short note and just the character mound. The words in the clip above are scripted for the demo.
- **Browser noise filters are switched off** while you record, because noise suppression doubles false "cloned" answers (see [F22](#real-world-recordings-f22)).

<br />

## ✦ How it works

<div align="center">
<img src=".github/readme/pipeline.svg" width="100%" alt="A call recording is cleaned up, cut into 4-second pieces, read by a frozen XLS-R model and a small trained head, and turned into a plain answer." />
</div>

1. **Clean up.** Every clip, real or cloned, goes through the same steps: mono, rounded to 16-bit, 16 kHz, silence trimmed, band-limited to about 6.7 kHz and peak-normalised. Format, sample rate and bit depth can't give the answer away. Lead-silence offsets are kept, so times always match the original file.
2. **Phone lines.** Training and tests run through deterministic `ffmpeg` phone presets: `clean`, `g711_mulaw`, `g711_alaw`, `opus_nb`, `g722` and `g711_mulaw_noisy`. Everyday recording conditions (MP3, AAC, AGC, noise suppression, browser mic) live separately in `zigard.channel.recording`.
3. **Listen in 4-second pieces.** Speech is cut into non-overlapping 4 s windows. Windows that are mostly silence are skipped.
4. **Frozen backbone, small head.** [`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m) stays frozen. A small head (**524,826 trained weights**) learns a weighted mix of all 25 layers. The larger models use the same idea on [`facebook/wav2vec2-xls-r-1b`](https://huggingface.co/facebook/wav2vec2-xls-r-1b).
5. **Plain answer.** The call's score is its most suspicious window, calibrated against real calls of the same length: *sounds real*, *can't tell*, or *sounds cloned*. No raw scores are shown, only the 4-second parts that sounded wrong.

### Which voices go where

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/splits-dark.svg" />
  <img src=".github/readme/splits-light.svg" width="100%" alt="Which voices go where. Training uses 8,605 real clips and cloned voices from four licence-clean tools; the internal Zigard 2 also uses five research-only tools. One test uses the same tools with new speakers. A second test uses VoxCPM2, FreeVC24, IndicF5 and Bark, which no model trained on." />
</picture>
</div>

<br />

<details>
<summary><b>Shortcut checks</b>: making sure it isn't cheating</summary>
<br />

| Possible shortcut | Check | Result |
|---|---|---|
| Clip length | Duration-only classifier | 48.6 % / 37.3 % EER: no signal; short clips removed |
| Bandwidth or sample rate | Same band-limit for every clip | Neutralised |
| 24-bit vs 16-bit audio | Matched ablation with only the 16-bit rounding changed | ≤ 0.28 points of EER |
| One real corpus | Added FLEURS, IndicVoices and held-out Lahaja | 0.00 % false alarms on unseen Lahaja at the validation threshold |
| Audio watermarks | Leave out the watermarking tools (Chatterbox, OpenVoice) | Still detected at 0.96–6.40 % EER |

![Spectrograms of one clip through clean, G.711, Opus and noisy G.711](docs/results/assets/zigard_channel_spectrograms.png)

</details>

<br />

## ✦ Models

| Model | Status | What it is | Get it |
|---|---|---|---|
| **Zigard 2.2 Open** (`v2c2`) | **Current public release** | 2.1's recipe plus voices from a fourth licence-clean tool, Kokoro-82M | [v0.3.0](https://github.com/Swapnil-Ghosh06/Zigard/releases/tag/v0.3.0) |
| Zigard 2.1 Open (`v2c1`) | Earlier release | One-class training, three runs combined into one model | [v0.2.0](https://github.com/Swapnil-Ghosh06/Zigard/releases/tag/v0.2.0) |
| Zigard 2 Open (`v2c`) | Earlier release | The first model trained only on licence-clean data | [v0.1.0](https://github.com/Swapnil-Ghosh06/Zigard/releases/tag/v0.1.0) |
| **Zigard 2.2 Open Large** (`v2c2l`) | Ready, not released | 2.2's training data on a backbone about three times bigger, nine runs combined. Slower, so meant for checking a finished recording | – |
| Large, retrained | In testing, not released | The Large recipe plus about 1,000 new clips chosen to fix its misses | – |
| Zigard 2 (`v2`) | Internal research, not released | Also trained on non-commercial data | – |

"Licence-clean" means every *training* source allows commercial use. It does not change the [licence of Zigard itself](#licence): the released models are free for personal, non-commercial testing on your own computer.

<br />

## ✦ What's new

**December 2026: a larger model, and a way for it to learn from its mistakes.**

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/loop-dark.svg" />
  <img src=".github/readme/loop-light.svg" width="100%" alt="Learning from its own mistakes, in five steps: test it, find the misses, make similar clips with other tools, train again, then a fresh exam on tools it has never met." />
</picture>
</div>

- **Two sizes for two jobs.** Zigard 2.2 Open is the lighter model. Zigard 2.2 Open Large is slower and is meant for checking a recording once the call is over.
- **A one-time exam.** The Large model was scored once on five cloning tools the project had never used, with the pass rule written down before any clip was made. [See how it did](#a-one-time-exam-on-five-new-tools).
- **Learning from misses.** The Large model most often missed two tools, Voxtral and VoxCPM2. Instead of training on them, we made about 1,000 clips with two *other* tools under open licences, and trained again. [See what changed](#the-larger-models).
- **Still to come.** The retrained model has to pass its own fresh exam, on four more tools it has never met, before it can replace the Large model.

<br />

## ✦ Quick start

**Needs:** Python 3.12 via [uv](https://docs.astral.sh/uv/), `ffmpeg` on your `PATH` (`brew install ffmpeg`), Node 20+ for the web app, and a Hugging Face login for the gated AI4Bharat datasets.

```bash
git clone https://github.com/Swapnil-Ghosh06/Zigard.git && cd Zigard
uv sync                 # exact Python 3.12 environment from uv.lock
uv run pytest -q        # 276 tests, offline, under a minute
```

**Get the model:** download `zigard-2.2-open-v0.3.0.zip` from the [v0.3.0 release](https://github.com/Swapnil-Ghosh06/Zigard/releases/tag/v0.3.0) and unzip it in the repo folder (it creates `runs/2026-12-20-xlsr-head-v2c2-oc-ens3/`). The XLS-R backbone downloads from Hugging Face on first use. Zigard 2 (`v2`, the default in code) is not released, so pass `--run`.

**Check a recording from the command line**

```bash
uv run python scripts/predict.py call.m4a --run runs/2026-12-20-xlsr-head-v2c2-oc-ens3   # Zigard 2.2 Open
```

**From Python**

```python
from zigard.predict import Predictor

p = Predictor.from_run("runs/2026-12-20-xlsr-head-v2c2-oc-ens3")   # Zigard 2.2 Open: load once, score many
res = p("call.wav")
print(res.verdict, f"{res.percent:.1f}%")
for start, end, score in res.windows:           # 4-second windows, in original-file seconds
    print(f"{start:5.1f}–{end:5.1f}s", "not speech" if score is None else f"{score:+.2f}")

results = [p(f) for f in ("a.mp3", "b.m4a")]
```

**Run the service and the web app** (needs the model folders in `runs/`, which are not all released: with the release download, use the command line or Python above)

```bash
uv run uvicorn zigard.service:app --port 8000   # API docs at http://localhost:8000/docs
cd web && npm install && npm run dev            # http://localhost:5173
```

The web app calls the API at `VITE_API_BASE` (default `http://localhost:8000`). To try the production build with `npm run build && npm run preview` (port 4173), start the API with `ZIGARD_CORS_ORIGINS=http://localhost:4173` so it accepts that origin.

<details>
<summary><b>Rebuild Zigard 2 and Zigard 2 Open from public data</b></summary>
<br />

The later releases add generated voices (`scripts/gen/`), one-class training (`--loss ocsoftmax`) and a three-run ensemble (`scripts/build_ensemble.py`).

```bash
# 1. Fetch public corpora (real Hindi + cloned Hindi)
uv run python scripts/fetch_hindi.py --per-system 1000
uv run python scripts/fetch_mlaad_hindi.py
uv run python scripts/fetch_fleurs_hindi.py
uv run python scripts/fetch_indicvoices_hindi.py
uv run python scripts/fetch_lahaja.py
uv run python scripts/fetch_svarah.py            # Indian English, test only

# 2. Manifests with no speaker in two splits; held-out tools only in test_unseen
uv run python scripts/build_manifest.py --out data/manifests/hindi_v3.csv
uv run python scripts/resplit_manifest.py --in data/manifests/hindi_v3.csv --out data/manifests/hindi_v4.csv

# 3. Cache frozen XLS-R features, train v2 and the licence-clean v2c
uv run python scripts/cache_features.py --manifest data/manifests/hindi_v4.csv
uv run python scripts/train_head.py --manifest data/manifests/hindi_v4.csv --run-name xlsr-head-v2-v4
uv run python scripts/train_head.py --manifest data/manifests/hindi_v4.csv --commercial-only --run-name xlsr-head-v2c-v4

# 4. Calibrate on validation real calls, then evaluate
uv run python scripts/calibrate.py --run runs/<date>-xlsr-head-v2-v4
uv run python scripts/fair_compare.py --manifest data/manifests/hindi_v4.csv
uv run python scripts/pseudo_calls.py --manifest data/manifests/hindi_v4.csv
uv run python scripts/realworld_check.py
```

</details>

<br />

## ✦ Results

These are research measurements on fixed test sets, not a promise about any real call. **EER** (equal error rate) is where missed clones and false alarms are equal; lower is better.

### The public releases

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/releases-dark.svg" />
  <img src=".github/readme/releases-light.svg" width="100%" alt="Research measurement: equal error rate on cloning tools none of the public models trained on. Clean audio: Zigard 2 Open 6.01%, 2.1 Open 4.53%, 2.2 Open 3.54%. G.711 phone line: 6.74%, 4.53%, 3.91%. Opus narrowband: 8.68%, 5.63%, 5.05%. Lines show 95% confidence intervals." />
</picture>
</div>

The step from 2.1 to 2.2 on Opus could still be chance: the confidence interval of the difference includes zero.

### The larger models

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/larger-dark.svg" />
  <img src=".github/readme/larger-light.svg" width="100%" alt="Research measurement: equal error rate on cloning tools no model trained on. Clean audio: 2.2 Open 3.54%, 2.2 Open Large 2.79%, Large retrained 1.99%. G.711 phone line: 3.91%, 3.19%, 2.50%. Opus narrowband: 5.05%, 3.74%, 3.00%. Lines show 95% confidence intervals." />
</picture>
</div>

Each step down is larger than chance alone would explain (95 % confidence interval of the difference below zero). The other side of the retraining:

- **It helped most where it was aimed.** Voxtral over a phone line went from 13.76 % to 3.85 %, and VoxCPM2 from 6.07 % to 3.52 %. That shows the loop works on known weak spots, not that every new tool is covered.
- **One tool got worse.** Our own IndicF5 clips went from 1.59 % to 3.16 % over a phone line.

### A one-time exam on five new tools

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/exam-dark.svg" />
  <img src=".github/readme/exam-light.svg" width="100%" alt="Research measurement over a G.711 phone line on five new cloning tools, scored once. All five together: 2.2 Open 6.14%, 2.2 Open Large 4.74%. MOSS-TTS 15.50% to 10.00%, ZONOS3-Mini 3.09% to 2.06%, Indic-Mio 3.11% to 1.50%, Maya 2 Native 2.00% to 0.95%, Pocket TTS Hindi 1.13% to 0.44%." />
</picture>
</div>

The Large model passed: fewer errors on all five tools together, on clean audio, G.711 and Opus. **MOSS-TTS is the weak spot of both models.** The cloned clips were new, but the real clips were the same as in the earlier tests, and the clones are clean studio-style speech, not real scam calls. The retrained model has not taken this exam and never will: the set is now used up.

<details>
<summary><b>Every number for the larger models</b></summary>
<br />

EER in %, lower is better.

| Test | Phone line | Zigard 2.2 Open | 2.2 Open Large | Large, retrained |
|---|---|---:|---:|---:|
| `test`: new speakers | clean | 3.42 | 3.25 | 1.03 |
| | G.711 μ-law | 5.02 | 4.66 | 1.72 |
| | Opus narrowband | 4.84 | 4.05 | 1.36 |
| `test_unseen`: tools never trained on (excl. OmniVoice) | clean | 3.54 | 2.79 | 1.99 |
| | G.711 μ-law | 3.91 | 3.19 | 2.50 |
| | Opus narrowband | 5.05 | 3.74 | 3.00 |
| One-time exam: five new tools | clean | 5.74 | 3.83 | – |
| | G.711 μ-law | 6.14 | 4.74 | – |
| | Opus narrowband | 7.35 | 5.52 | – |

- On `test`, the retrained model's gain depends mostly on one tool (Voxtral) and could still be chance: the confidence intervals of the difference include zero.
- `test` here includes 101 clips from Kokoro's held-out test voice (1,632 cloned clips). The table further down leaves them out (1,531), so its Zigard 2.2 Open numbers differ slightly.
- Plans, pass rules and full results: [one-time exam](docs/superpowers/plans/2026-12-25-zigard-f45-final-exam.md) · [learning from mistakes](docs/superpowers/plans/2026-12-25-zigard-f48-mistakes.md) · [the next exam](docs/superpowers/plans/2026-12-25-zigard-f49-second-exam.md).

</details>

### The internal research model

The chart below is about **Zigard 2** (`v2`), which is not released. It also shows its earlier versions and, for comparison, Zigard 2 Open (`v2c`).

<div align="center">
<img src=".github/readme/results.svg" width="100%" alt="Error rate on cloning tools never seen in training, over a G.711 phone line: v1 12.85%, v2 (F13) 4.70%, v2c 6.74%, v2 current 3.64%. On 90 one-minute phone calls, v2 caught 70 of 70 cloned calls and flagged 0 of 20 real calls." />
</div>

Full reports: [first results](docs/results/first-results.md) · [v1](docs/results/v1-results.md) · [F13](docs/results/f13-results.md) · [F21](docs/results/f21-results.md) · [one-class and 2.1 / 2.2](docs/results/one-class.md) · [baselines](docs/results/baselines.md) · [faster and better](docs/results/faster-better.md).

<details>
<summary><b>Every model, both tests</b></summary>
<br />

Real test clips: 6,395 across Kathbath, FLEURS, IndicVoices and unseen Lahaja. EER in %.

| Split | Phone line | Zigard 1 (`v1`) | Zigard 2 Preview (`v2` F13) | **Zigard 2 (`v2`)** | Zigard 2 Open (`v2c`) | Zigard 2.1 Open (`v2c1`) | Zigard 2.2 Open (`v2c2`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `test`: tools Zigard 2 trained on, new speakers | clean | 10.06 | 6.07 | **0.07** | 6.27 | 4.83 | 3.59 |
| | G.711 μ-law | 10.71 | 6.79 | **0.14** | 7.25 | 5.68 | 5.36 |
| | Opus narrowband | 10.83 | 6.66 | **0.39** | 7.25 | 5.62 | 4.96 |
| `test_unseen`: tools never seen (excl. OmniVoice) | clean | 11.81 | 3.91 | **3.39** | 6.01 | 4.53 | 3.54 |
| | G.711 μ-law | 12.85 | 4.70 | **3.64** | 6.74 | 4.53 | 3.91 |
| | Opus narrowband | 13.60 | 5.82 | **4.63** | 8.68 | 5.63 | 5.05 |

- **The `test` rows are not "known tools" for the Open models.** Zigard 2.2 Open trained on 3 of the 8 tool families in this table (476 of the 1,531 cloned clips); the other five come from non-commercial data it never used. Zigard 2 trained on all eight.
- OmniVoice is left out of the fair `test_unseen` because Zigard 1 and Zigard 2 Preview trained on some of it.
- Voxtral is in Zigard 2's training data, so its near-zero score there measures recognition. With Voxtral held out entirely, EER is **26–39 %**: a brand-new cloning tool can still slip through.
- Zigard 2.1 Open (`v2c1`) is Zigard 2 Open's training data with a one-class loss (OC-softmax), three seeds averaged into one model.
- Zigard 2.2 Open (`v2c2`) adds speech from a fourth licence-clean tool (Kokoro-82M, Hindi voices) to Zigard 2.1 Open's recipe. This table leaves out Kokoro's held-out test voice, so every model is compared on the same clips.
- Internal API IDs stay `v1`, `v2`, `v2c`, `v2c1`, `v2c2` (`Zigard 1`, `Zigard 2`, `Zigard 2 Open`, `Zigard 2.1 Open`, `Zigard 2.2 Open`; `Zigard 2 Preview` for the F13 milestone).

</details>

<details>
<summary><b id="real-world-recordings-f22">Real-world recordings (F22)</b></summary>
<br />

How often a **real** person comes back as "cloned" or "can't tell" (**Zigard 2**). 800 Hindi test clips run through everyday recording conditions, plus 400 real Indian-English clips (Svarah, never trained on).

| Recording | Called cloned | Can't tell |
|---|---:|---:|
| Hindi, uploaded as is | 2.2 % | 6.5 % |
| Hindi, phone voice memo (AAC) | 1.5 % | 8.1 % |
| Hindi, **noise suppression** | **4.1 %** | 10.0 % |
| Hindi, browser recorder (EQ + NS + AGC + MP3) | 3.6 % | 9.6 % |
| Indian English, uploaded as is | 3.5 % | **18.2 %** |
| Indian English, one-minute calls | 2.0 % | 14.0 % |

Noise suppression roughly doubles false "cloned" answers, and English is "can't tell" about one time in five. Both are known limits.

</details>

<details>
<summary><b>What we tried that did not ship</b></summary>
<br />

A new model is released only if no headline measurement gets worse. These did not make it:

| Experiment | What happened | Report |
|---|---|---|
| Combining scores with a second detector (AASIST) | Worse than Zigard 2 alone | [baselines](docs/results/baselines.md) |
| Fine-tuning the whole XLS-R model | Unstable between training runs | [one-class](docs/results/one-class.md) |
| Adding a fifth cloning tool (Veena) | Worse: more tools is not always better | [one-class](docs/results/one-class.md) |
| A bigger backbone (XLS-R 1B) as the live model | Fewer errors on unseen tools, but about 3x the computation, too heavy for live calls. It became the separate [Large model](#the-larger-models) | [faster and better](docs/results/faster-better.md) |
| Training on machine-processed copies of real voices | Copies through audio codecs made no clear difference; copies through vocoders made it worse | – |
| Half-size backbone with averaged weights | Faster, and better on one test but worse on the other | [faster and better](docs/results/faster-better.md) |

The same test sets have been used across many of these rounds, so small differences deserve caution.

</details>

<br />

## ✦ HTTP API

`src/zigard/service.py` (FastAPI). Uploads are checked in a temporary folder and deleted when the answer is sent.

| Route | What it does |
|---|---|
| `GET /health` | Liveness check |
| `GET /models` | Models you can pick: `Zigard 2` (`v2`, default), `Zigard 2.2 Open` (`v2c2`), `Zigard 2.2 Open Large` (`v2c2l`, needs its unreleased model folder), `Zigard 2.1 Open` (`v2c1`), `Zigard 2 Open` (`v2c`), `Zigard 1` (`v1`) |
| `GET /samples` | Public test-split samples (`real`, `cloned`) with credits |
| `GET`/`HEAD /samples/{id}` | Stream a sample's audio |
| `POST /analyze` | Upload a recording (`file`, optional `model`): verdict, headline, reason, notes, 4-second timeline and the parts that sounded wrong |

```bash
curl -s -F "file=@call.wav" http://localhost:8000/analyze | python -m json.tool
```

```json
{
  "verdict": "likely_cloned",
  "headline": "Sounds like a cloned voice",
  "suspicious": [{ "label": "0:00-0:09", "level": "cloned" }],
  "timeline": [{ "start_s": 0.28, "end_s": 4.28, "level": "cloned" }, "…"]
}
```

Limits: up to 50 MB and 10 minutes, at least 1 s of speech. Errors come back as plain messages (`too_short`, `no_speech`, `unreadable`, `model_unavailable`).

<br />

## ✦ Tests

<div align="center">
<img src=".github/readme/tests.svg" width="100%" alt="uv run pytest -q: 276 passed in 12.79 seconds across 33 test files" />
</div>

Everything is test-first. The suite runs **offline** with synthetic audio and stub encoders: no GPU, no downloads.

| Package | Tests | What they check |
|---|---:|---|
| `tests/data/` | 96 | 16-bit rounding, silence trim and offsets, band-limit, manifests, **no speaker in two splits**, held-out tools only in `test_unseen`, licence masks |
| `tests/` (core) | 62 | `predict` windowing and calibration (SHA-256 checked), every API route and error, provenance, the Kaggle exam and training steps (held-out sets stay held out), smoke test |
| `tests/eval/` | 36 | EER and FPR@5%FNR, per-tool breakdowns, duration-only control, call joins, leave-one-tool-out, fair comparison |
| `tests/channel/` | 25 | Six deterministic phone presets, preset fingerprints, everyday recording conditions |
| `tests/features/` | 23 | Batched XLS-R features, `float16` cache, per-clip failure isolation, cache provenance |
| `tests/models/` | 20 | Head shapes and standardisation buffers, three-run ensemble, AASIST and other baseline wrappers |
| `tests/train/` | 14 | Reproducible training, early stopping, one-class loss, weight averaging, half-size training |

```bash
uv run pytest -q                                          # everything
uv run pytest tests/test_service.py tests/test_predict.py -v
uv run pytest tests/channel tests/data -v
(cd web && npm run build)                                 # web app type check and build
```

<br />

## ✦ Data and licences

Public datasets only, no self-recorded audio. Every source and its licence is recorded in [`docs/licences.md`](docs/licences.md) (and, locally, in `data/SOURCES.md`, which stays out of Git with the data). No audio is committed to this repository.

| Source | Used for | Licence | Commercial use |
|---|---|---|:---:|
| Kathbath (AI4Bharat) | Real Hindi | CC BY 4.0 | ✅ |
| FLEURS (Google) | Real Hindi | CC BY 4.0 | ✅ |
| IndicVoices (AI4Bharat) | Real Hindi | CC BY 4.0 | ✅ |
| Lahaja (AI4Bharat) | Real Hindi, many accents (test only) | CC BY 4.0 | ✅ |
| Svarah (AI4Bharat) | Real Indian English (test only) | CC BY 4.0 | ✅ |
| Indic Parler-TTS · OpenVoice V2 · Chatterbox · Kokoro-82M | Cloned and synthetic voices we generated | Apache-2.0 · MIT · MIT · Apache-2.0 | ✅ |
| Libra TTS · Audio8 Realistic Air | New clips for the retrained Large model | Apache-2.0 · Apache-2.0 | ✅ |
| MOSS-TTS · ZONOS3-Mini · Indic-Mio · Maya 2 Native · Pocket TTS Hindi | One-time exam only, never trained on | Apache-2.0 (first four) · CC BY 4.0 (Pocket TTS Hindi) | ✅ |
| IndicSynth | Cloned Hindi voices | CC BY-NC 4.0 | ❌ |
| MLAAD v9 (`fake/hi`) | Cloned Hindi voices, 9 tools | CC BY-NC 4.0 | ❌ |

> [!IMPORTANT]
> **Zigard 2** (`v2`) trains on IndicSynth and MLAAD (non-commercial), so it is for research. The **Open** models (2, 2.1, 2.2 and the unreleased larger ones) train only on sources that allow commercial use.
>
> **The Open models' test numbers are research results, not a sales claim.** Their *training* data allows commercial use, but both main test sets (`test` and `test_unseen`) include clones from MLAAD or IndicSynth (CC BY-NC 4.0), and MLAAD forbids any commercial use, evaluation included. Don't quote these numbers in commercial material; a commercial claim needs a re-test on commercially usable data only ([licences](docs/licences.md)).

<br />

## ✦ Limits

- **Brand-new cloning tools** can slip through. With Voxtral held out of training entirely, Zigard 2 scored 26–39 % EER, and MOSS-TTS is still hard for both 2.2 Open and the Large model (10–15.5 % over a phone line).
- **Hindi first.** On Indian English, Zigard 2 still tells real from cloned well (4.7 % EER over phone audio, against 15 cloning tools it never saw, including ElevenLabs, Cartesia and Gemini), but its Hindi threshold misses most English clones on single clips, and real English recordings come back "can't tell" about 18 % of the time. Full-call answers caught 150 of 150 English clone calls. No English training is planned for now. [Details](docs/results/english-baseline.md).
- **Noise suppression** in browsers and apps doubles false "cloned" answers (4.1 % vs 2.2 %).
- **Reused test sets.** Many experiments were compared on the same clips, which makes small gains look more certain than they are.
- **Small call-level sample.** 0 false alarms in 20 real calls still allows up to about 14 %.
- **It's a check, not proof.** Don't use it as the only basis for blocking an account or accusing someone.

**Did a call ask you for money?** Hang up and call back on a number you know. In India, report fraud on **1930** or at [cybercrime.gov.in](https://cybercrime.gov.in).

<br />

## ✦ Project layout

```text
Zigard/
├── src/zigard/        service.py · predict.py · data/ · channel/ · features/ · models/ · eval/ · train/
├── tests/             276 offline tests in 33 files
├── scripts/           fetch, generate, build manifests, cache, train, calibrate, evaluate
├── web/               the website: React + TypeScript + Vite, six pre-rendered pages
├── notebooks/         listening, error analysis, false alarms and training-run spread
└── docs/              model card, licences, results, pitch, design specs and plans
```

Swapnil Ghosh directs the work and uses two AI coding agents as tools, under the rules in [`AGENTS.md`](AGENTS.md): **Claude Code** owns `src/`, `tests/`, `configs/`, `scripts/`, `web/` and `docs/superpowers/`. **Antigravity** owns `notebooks/` and the rest of `docs/`. Work is tracked in [`docs/TASKS.md`](docs/TASKS.md), and every commit needs a green test run.

## Author

**Swapnil Ghosh** ([@Swapnil-Ghosh06](https://github.com/Swapnil-Ghosh06)) created Zigard: the idea and product, the data pipeline and phone-channel simulation, the cloned-voice data generated for training, the detection heads and their calibration (trained first on their own machine, now on Kaggle), the evaluation, the API and the website. Questions, bugs and pilot enquiries: [GitHub Issues](https://github.com/Swapnil-Ghosh06/Zigard/issues).

## Licence

© 2026 Swapnil Ghosh. **All rights reserved** ([LICENSE](LICENSE)). The code, trained model weights, website and docs are Swapnil Ghosh's property: you may view the code on GitHub and run the released Zigard 2 Open, Zigard 2.1 Open and Zigard 2.2 Open models on your own computer for personal, non-commercial testing, but copying, modifying, distributing, deploying or any other use needs prior written permission (ask via [GitHub Issues](https://github.com/Swapnil-Ghosh06/Zigard/issues)). Commits from 2026-12-04 to 2026-12-05 carried the MIT licence, and copies of those keep it.

Third-party parts keep their own licences and notices, which this licence does not change: the XLS-R backbone (Apache-2.0), the datasets and the voice tools (see [Data and licences](#-data-and-licences), [`docs/licences.md`](docs/licences.md) and [`docs/deployment-licences.md`](docs/deployment-licences.md)). **Zigard 2** (`v2`) learned from CC BY-NC 4.0 data and stays non-commercial research; only the Open models (**Zigard 2.2 Open**, 2.1 Open and 2 Open) are public.

## Built on open source

Zigard's own code, trained heads and results are the author's work. It builds on the frozen backbones [`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m) and [`facebook/wav2vec2-xls-r-1b`](https://huggingface.co/facebook/wav2vec2-xls-r-1b) (Apache-2.0), compares against [`clovaai/aasist`](https://github.com/clovaai/aasist) (MIT), and uses the public speech datasets and voice tools listed under [Data and licences](#-data-and-licences). Their licences ask for this attribution.

<div align="center"><sub>© 2026 Swapnil Ghosh. Zigard is a research preview, built on public data.</sub></div>
