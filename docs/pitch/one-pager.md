# Zigard — Cloned Voice Detection for Indian Phone Calls

**Pilot summary for banks and call centres** · Current default model: **Zigard 2** (`v2`, `hindi_v4`, research prototype) · Current licence-clean public model: **Zigard 2.2 Open** (`v2c2`, pre-release `v0.3.0`)

---

## The Problem

Voice-cloning scams in India arrive over compressed telephone calls and everyday messaging/browser recordings in Indian languages — not studio-quality English. Off-the-shelf English anti-spoofing detectors fail sharply on Indian telephony speech (in our [v0 benchmark](../results/first-results.md), **AASIST** scored **49.6%–74.7% EER** on Hindi calls, worse than chance). Risk teams need a detector built for Indian speech, tested under phone codecs (`G.711 μ-law`, `Opus NB`), everyday recording filters (`MP3`, `AAC`, `AGC`, browser noise suppression), and cloning tools never seen during training.

---

## What Zigard Does

Zigard analyses an uploaded speech recording (`>= 1 s` speech, `<= 50 MB` / `10 min`) in `4-second` windows, standardising bit depth (`16-bit`) and bandwidth (`~6.7 kHz`) with a frozen `wav2vec2-xls-r-300m` encoder + `525k`-parameter weighted head trained across `clean`, `G.711 μ-law`, and `Opus NB`:

- **Plain-language HTTP API (`src/zigard/service.py`, OpenAPI `/docs`):** Accepts optional `model=v2` (**Zigard 2**), `model=v2c2` (**Zigard 2.2 Open**), or earlier `v2c1`/`v2c` Open models, and returns an overall verdict (`Sounds like a real person`, `Can't tell for sure`, or `Sounds like a cloned voice`), a one-sentence explanation, up to 3 merged suspicious time ranges (`m:ss-m:ss`), and per-window levels (`real`, `unsure`, `cloned`, `silence`) — **no raw model scores**. Uploads live in a temporary directory deleted immediately after each request.
- **Call strip web UI (`web/`):** Shows the recording's real waveform alongside where the audio sounded unusual, calibrated strictly against validation real Hindi calls (`g711_mulaw` `90th` / `99th` percentiles).

---

## Current Honest Numbers (`F21` + `F22`)

### 1. Research Model (**Zigard 2**) vs. Commercial Path (**Zigard 2 Open**)

Evaluated on `hindi_v4` (`6,395` test real clips across Kathbath, FLEURS, IndicVoices, and unseen Lahaja; `4,125` fair `test_unseen` held-out fakes excluding OmniVoice so comparison against earlier heads stays fair; full tables in [docs/results/f21-results.md](../results/f21-results.md)):

| Comparison Slice | Metric (`clean / g711_mulaw / opus_nb`) | **Zigard 2** (`hindi_v4`, **non-commercial**) | **Zigard 2 Open** (**commercial path**, *research results*) |
|---|---|---|---|
| **Unseen cloning tools** (`test_unseen`, excl. OmniVoice) | EER (%) | **3.39 / 3.64 / 4.63** | 6.01 / 6.74 / 8.68 |
| **Unseen cloning tools** (`test_unseen`, excl. OmniVoice) | `FPR @ 5% FNR` (%) | **2.00 / 2.33 / 4.22** | 8.44 / 10.57 / 18.50 |
| **Held-out `mlaad/OmniVoice`** (`802` clips, unseen by Zigard 2) | EER (%) | **0.47 / 0.63 / 1.12** | 1.37 / 2.00 / 2.87 |
| **Held-out `indicf5_own`** (`440` clips, regression in Zigard 2) | EER (%) | 8.20 / 7.94 / 8.63 | 9.80 / 9.77 / 11.18 |
| **Seen `mlaad/Voxtral`** (`test`, `182` clips) | EER (%) | **0.00 / 0.07 / 0.52** *(seen tool)* | **25.82 / 34.60 / 33.04** *(unseen)* |
| **Never-seen `mlaad/Voxtral`** (Zigard 2 LOTO, excl. from train) | EER (%) / `FPR @ 5% FNR` (%) | **26.38 / 37.36 / 38.93** *(59.09 / 82.46 / 84.83)* | — |
| **`90` whole pseudo-calls** (`~60 s`, `g711_mulaw`) | Flagged `likely cloned` (real / fake) | **0/20 real · 70/70 fake** | **0/20 real · 65/70 fake** |

- **Why Zigard 2 cannot be sold as-is:** Zigard 2 trains on `IndicSynth` and `MLAAD v9` (`CC BY-NC 4.0`, non-commercial research only). Moving `mlaad/Voxtral` into Zigard 2 training solved Voxtral on known speaker/text groups (`10/10` fake calls caught), but leave-one-family-out (**never-seen** Voxtral at `26.38%–38.93%` EER) proves a brand-new cloning architecture outside training can still slip past.
- **Why Zigard 2 Open is the commercial path — and why its numbers above are research results, not a commercial claim:** Zigard 2 Open trains strictly on commercial-permitted sources (`Kathbath`, `FLEURS`, `IndicVoices`, plus our MIT/Apache-2.0 fakes `Chatterbox Multilingual`, `OpenVoice V2`, and `Indic Parler-TTS`). Its *training* data allows commercial use, so Zigard 2 Open is the commercial path, **but every test number above was measured on test sets that include clones from MLAAD and IndicSynth (`CC BY-NC 4.0`)**, and MLAAD forbids any commercial use, evaluation included. The numbers on this page are research results: they can't be used as a commercial performance claim until Zigard 2 Open is re-tested on commercially usable data only. Because it excludes `CC BY-NC` MLAAD from training, Zigard 2 Open also misses or marks unsure `5/10` Voxtral pseudo-calls (`65/70` total fake calls caught, `0/20` real false alarms). See [docs/licences.md](../licences.md).

### 2. Real-World False-Alarm Limits (`F22` Measurements on **Zigard 2**)

Before changing training, we measured Zigard 2 on out-of-distribution everyday recordings ([F22 plan ledger](../superpowers/plans/2026-12-03-zigard-f22-real-world-recordings.md)):

- **English speech (`Svarah` Indian English, test-only, `400` clips):** **`3.5%`** flagged `likely cloned` and **`18.2%`** `unsure` as clean uploads (`3.5% / 15.0%` over G.711; `5.2% / 18.0%` over simulated `browser_mp3`; `2.0% / 14.0%` across `100` `~60 s` calls). Compared to Hindi uploads (`0%–3.5%` cloned, `3.5%–7.5%` unsure), English roughly **doubles-to-triples `"can't tell"`** (~1 time in 5) because Zigard 2 trained on **Hindi only**.
- **Browser noise suppression (`800` Hindi test reals, simulated via `ffmpeg`):** Standard compression/gain/EQ barely shifts Zigard 2 false alarms (`mp3_48k` `2.0%` cloned / `7.0%` unsure, `aac_48k` `2.6% / 6.5%`, `agc` `2.2% / 6.9%`, `mic_eq` `1.5% / 7.2%`, `phone_memo_aac` `1.5% / 8.1%` vs. `2.2%` cloned / `6.5%` unsure baseline). **`noise_suppression` doubles false `likely cloned` to `4.1%`** (`10.0%` unsure), and composite **`browser_mp3`** yields **`3.6%` cloned / `9.6%` unsure**.
- **Sample-size caution on whole calls:** `0/20` false alarms on `~60 s` Hindi pseudo-calls still permits up to `~14%` call-level false-alarm risk at the 95% statistical upper bound. Use Zigard as a triage signal for human fraud analysts, never to block customers automatically.

---

## Commercial & Pilot Path

1. **Current release (research preview):** **Zigard 2.2 Open** (`v2c2`, GitHub pre-release [`v0.3.0`](https://github.com/Swapnil-Ghosh06/Zigard/releases/tag/v0.3.0), released 2026-12-20) is the current licence-clean public model, adding `hexgrad/Kokoro-82M` (`Apache-2.0`, `679` Hindi clips in `hindi_v5`) to the commercial-data training set of `Zigard 2.1 Open` (`v2c1`). Research results in `docs/TASKS.md` / [one-class.md](../results/one-class.md) include non-commercial `MLAAD` and `IndicSynth` test clones and are not a commercial claim.
2. **Parked items (not planned):** Browser-recording augmentation (`F22-aug`), Indian-English training (`F16`), stronger channel noise (`F14`), top-layer `XLS-R` fine-tuning (`F15`), in-the-wild clip checks (`F20`), mobile AMR codec support, new cloning tools, and any `F36` fine-tuning retry are parked.
3. **Evaluation today:** Teams can test the HTTP service locally (`uv run uvicorn zigard.service:app --port 8000`, Swagger UI at `/docs`) in shadow/research mode using Zigard 2 (`model=v2`, research) or **Zigard 2.2 Open** (`model=v2c2`, commercial path).

**Contact:** Swapnil Ghosh, creator of Zigard · [GitHub](https://github.com/Swapnil-Ghosh06) · [Pilot enquiries (GitHub Issues)](https://github.com/Swapnil-Ghosh06/Zigard/issues/new?title=Pilot%20enquiry)
