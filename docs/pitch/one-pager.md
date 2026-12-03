# Zigard — Cloned Voice Detection for Indian Phone Calls

**One-page brief for a bank / call-centre pilot** · Current model: **Zigard v1** (research prototype)

---

## The Problem

Voice-cloning scams in India arrive over compressed phone calls in Indian languages — not studio-quality English. Public anti-spoofing detectors fail sharply in this setting: in our [v0 benchmark](../results/first-results.md), an off-the-shelf English detector (**AASIST**) scored **49.6%–74.7% EER** on Hindi telephony audio (chance or worse). Banks and call centres need a detector built specifically for Indian speech under real phone codecs (`G.711 μ-law/A-law`, `Opus`, `G.722`) and tested against cloning tools it has never seen.

---

## What Zigard Does & How the Demo Works

Zigard takes any speech recording (mono `16 kHz`, `≥ 1 s`), standardises bit depth (`16-bit` rounding) and bandwidth (`~6.7 kHz`) so dataset formats cannot leak, and scores it with a frozen **`wav2vec2-xls-r-300m`** encoder plus a lightweight trained head (`525k` parameters) trained across six simulated phone conditions (`clean`, `G.711 μ-law`, `G.711 A-law`, `Opus NB`, `G.722`, and noisy `G.711 μ-law`).

- **Whole-call scoring (`demo/app.py`):** Long recordings are split into **4-second** speech windows (non-speech silence windows are skipped) and aggregated by the highest-scoring window.
- **Calibrated three-band output:** Rather than raw logits, the demo reports where the call sits relative to real Hindi calls of the same duration: **Likely Real** (`< 90th` percentile), **Unsure** (`90–99th`), or **Likely Cloned** (`≥ 99th`), alongside a per-window timeline showing which segments triggered the alert.

---

## Current Honest Numbers (`Zigard v1`)

Evaluated on `hindi_v2` (`1,112` real Hindi clips from Kathbath + FLEURS; `1,024` seen-cloner and `4,613` held-out unseen-cloner fakes; full tables in [docs/results/v1-results.md](../results/v1-results.md)):

| Evaluation Slice | Metric | Result |
|---|---|---|
| **Seen cloning tools** (`test`, 6 presets) | EER (`FPR @ 5% FNR`) | **0.28%–0.70%** (`0.00%`) |
| **Unseen cloning tools** (`test_unseen`, `clean` / `G.722`) | EER (`FPR @ 5% FNR`) | **7.12%** (`10.52%`) / **6.91%** (`10.16%`) |
| **Unseen cloning tools** (`G.711 μ-law` / `A-law`) | EER (`FPR @ 5% FNR`) | **7.48%** (`11.96%`) / **7.55%** (`12.41%`) |
| **Unseen cloning tools** (`Opus NB` / noisy `G.711 μ-law`) | EER (`FPR @ 5% FNR`) | **8.09%** (`13.40%`) / **8.00%** (`13.22%`) |
| **Unseen phone-channel mean** (5 codecs) | EER (`FPR @ 5% FNR`) | **7.61%** (`12.23%`) |
| **Whole-call demo check** (`~60 s` pseudo-calls) | Flagged `Likely Cloned` | **12%** of real calls · **100%** of unseen-tool fake calls |

Per unseen tool (5-codec phone mean EER): `IndicF5` **1.44%**, `VoxCPM2` **2.14%**, `freevc24` **2.86%**, `bark` **6.00%**, and `Voxtral` **15.81%** (the hardest held-out system).

---

## Known Limits (Why v1 Is Not Ready for Production Decisions)

- **False alarms on unfamiliar real voices:** In the `~60 s` demo check, **12% of real calls** from held-out speakers were flagged **Likely Cloned** — far too high to block callers automatically. (On `test_unseen`, achieving 95% fake catch incurs **10.2%–13.4%** false alarms across presets.)
- **Hindi only:** v1 covers Hindi speech only; Indian English (`Svarah`) and other Indian languages are not yet supported.
- **Codec & environment gaps:** Mobile `AMR-NB/WB` codecs and heavy real-world call-centre noise (crowd, street, packet loss) are not yet in training.
- **Research-only status:** The demo and v1 weights are **not for automated decisions** about real customers and **cannot be deployed commercially** due to training-data licences.

---

## What's Next & Commercial Data-Licence Path

The next data milestone (**F13**) addresses both false alarms and commercial licensing before any live pilot:

1. **More real voices & diverse cloning tools (`v2`):** Add **IndicVoices** (`CC BY 4.0`) and **Lahaja** (`MIT` / `CC BY 4.0`, test only) alongside Kathbath and FLEURS, plus self-generated Hindi fakes from permissively licensed tools — **Chatterbox Multilingual** (`MIT`), **Indic Parler-TTS** (`Apache 2.0`), and **OpenVoice V2** (`MIT`), keeping **IndicF5** (`MIT`) held out for testing. Leave-one-tool-out checks will verify that watermarked tools (PerTh / `wavmark`) do not become a shortcut.
2. **A sellable `v2-commercial` model:** Train **`v2-commercial`** strictly on commercial-permitted sources (Kathbath, FLEURS, IndicVoices, Lahaja, and our own generated fakes), excluding non-commercial `CC BY-NC 4.0` datasets (**IndicSynth** and **MLAAD**). Full licence audit: [docs/licences.md](../licences.md).
3. **Pilot readiness path:** Follow F13 with stronger channel noise (`F14`), Indian English (`F16`), and encoder top-layer fine-tuning (`F15`) to bring real-call false alarms down to pilot-grade levels before human-in-the-loop shadow evaluation.
