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
- Indian English: **Svarah** (ai4bharat/Svarah, CC BY 4.0, gated; 6,656 clips, 117 speakers, 1.1 GB). Blocked: the
  user's HF account must request access.
- Hindi browser recordings: **Mozilla Common Voice Hindi** (CC0). Since Oct 2025 only on Mozilla Data Collective;
  the user must sign in there and download it. Blocked on the user.
- Both are measured before any training change; record source + licence in `data/SOURCES.md` (row for Antigravity).

## Steps 2-5
Each gets its own short plan when reached.

## Ledger
- 2026-12-03: user spoke English in the test recording; the model has only Hindi speech (English is out of domain).
- 2026-12-03: `pseudo_calls.py` refactored onto `zigard.eval.calls.score_calls`; a 9-call sample reproduces the earlier
  run exactly (36 scores, max diff 0.0).
- 2026-12-03: 40-clip sample (10 per source, uploads, v2): likely cloned kathbath 1/10, lahaja 1/10. Too small; full
  baseline running.
