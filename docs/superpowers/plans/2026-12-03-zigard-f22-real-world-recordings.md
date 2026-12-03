# Zigard F22: real-world recordings (measure, then fix) + service and UI groundwork

**Why (user, 2026-12-03):** the user's own browser-mic recording (English, 48 kHz MP3 from an online recorder) got
"unsure, 98.2 %" from v2. Its first 4 s window scored -1.01 (only ~0.4 % of real test clips score that high); through a
simulated G.711 line it reads "likely real" (75 %), and without the first 4 s "likely real" (86 %). Every number so far
is measured on the training distribution; nothing on real people's own recordings (old F20 gap).

**Decided (user, 2026-12-03):** custom web app with a small service (API) behind it, replacing Gradio when ready;
order: (1) measure real-world false alarms, (2) the API, (3) a UI design spec, (4) Antigravity builds the front end,
(5) retrain with everyday recordings. The user's own recording is for trying the app only, never training data.

## Step 1: measure (this plan's first part)
- `scripts/realworld_check.py`: real recordings scored as uploads (no channel) and through a phone line; verdict
  shares per source and model; share whose worst window is the first one.
- Baseline on our Hindi test reals (lahaja, indicvoices, kathbath, fleurs; 200 clips each): `runs/2026-12-03-realworld-hindi-{upload,g711_mulaw}`.
- Indian English: **Svarah** (ai4bharat/Svarah, CC BY 4.0, gated; 6,656 clips, 117 speakers, 1.1 GB): access
  approved 2026-12-03, fetched with `scripts/fetch_svarah.py` (test only, never trained on in step 1).
- Hindi everyday recordings: **simulated** on our Hindi test reals with `zigard.channel.recording` (ffmpeg,
  deterministic, at 48 kHz): `mp3_48k`, `aac_48k`, `agc`, `noise_suppression`, `mic_eq`, and the composites
  `browser_mp3` (laptop mic + noise suppression + AGC + MP3, like the user's recorder) and `phone_memo_aac`.
  Kept separate from the phone presets so `presets_fingerprint()` and the v4 cache are untouched.
  The same conditions become training augmentation in step 5.
- Both are measured before any training change; record source + licence in `data/SOURCES.md` (row for Antigravity).

## Steps 2-5
Each gets its own short plan when reached.

## Ledger
- 2026-12-03: **Run A, Svarah (Indian English, real recordings), v2 / v1, % likely cloned | % unsure:**
  400 clips as uploaded 3.5 / 5.2 | 18.2 / 31.5; through G.711 3.5 / 6.8 | 15.0 / 32.5; simulated `browser_mp3`
  5.2 / 5.5 | 18.0 / 34.5; 100 one-speaker ~60 s calls 2.0 / 3.0 | 14.0 / 34.0 (`runs/2026-12-03-realworld-svarah-*`).
  Versus Hindi uploads (v2 cloned 0-3.5 %, unsure 3.5-7.5 %): English roughly doubles-to-triples "unsure" and adds a
  little "likely cloned"; a browser-style recording on top adds ~2 points of "likely cloned". The design target is
  ~1 % / ~9 %. Matches the user's own clip (English, browser MP3 -> "unsure").
  "Worst window first" is ~50-60 % on single clips (median 2 windows, so chance) and 5 % on calls (16 windows,
  chance ~6 %): no systematic first-window effect. Run B (Hindi x 7 simulated conditions, ~45 min) deferred to
  daytime 2026-12-04 by the user's choice.
- 2026-12-03: **Common Voice Hindi skipped by the user's choice** (no download; it is only on Mozilla Data Collective
  now). Hindi everyday-recording conditions are simulated instead (see Step 1). Common Voice can be added later as a
  real browser-recorded source if simulation turns out not to be enough. Cost if wrong: simulated AGC / noise
  suppression / mic EQ may miss what real browsers and phones do, so measured false alarms could be too optimistic;
  Svarah (real recordings) is the check on that.
- 2026-12-03: Svarah fetched (1.0 GB, 5,395 clips >= 1 s of 6,656; 1,261 shorter dropped). No speaker column and the
  file-name ids are per session (2,938 ids), so the speaker key is a hash of the speaker metadata: 115 values for
  the card's 117 speakers.
- 2026-12-03: Hindi baseline, 200 real test clips per source as uploads (v2 / v1, % likely cloned): fleurs 3.5 / 8.0,
  indicvoices 0.0 / 24.5, kathbath 3.0 / 7.0, lahaja 2.5 / 15.5; % unsure v2 3.5-7.5. Through G.711: v2 cloned
  1.5-3.0 %, unsure 3.0-12.5 %. Design target is ~1 % cloned / ~9 % unsure, so v2 is near target on in-domain Hindi.
- 2026-12-03: user spoke English in the test recording; the model has only Hindi speech (English is out of domain).
- 2026-12-03: `pseudo_calls.py` refactored onto `zigard.eval.calls.score_calls`; a 9-call sample reproduces the earlier
  run exactly (36 scores, max diff 0.0).
- 2026-12-03: 40-clip sample (10 per source, uploads, v2): likely cloned kathbath 1/10, lahaja 1/10. Too small; full
  baseline running.
