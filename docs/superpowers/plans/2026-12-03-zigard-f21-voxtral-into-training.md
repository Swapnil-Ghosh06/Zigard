# Zigard F21: train on Voxtral, hold out OmniVoice (hindi_v4, v2 retrained)

**Goal:** make v2 catch `mlaad/Voxtral` without more false alarms on real calls, so the demo can switch from v1 to v2.
Short plan (user, 2026-12-03: approach decided, no long brainstorm). Branch `feat/f21`.

**Decided (user, 2026-12-03):**
- `mlaad/Voxtral` leaves the held-out list and is speaker-split train/val/test like the other seen MLAAD tools.
- `mlaad/OmniVoice` (802 clips) is held out instead. Probe (v2 recipe on v3, one tool left out each; scratchpad, not kept):
  never-seen EER clean/mulaw/opus OmniVoice 0.53/0.62/1.83 %, Ringg 0.09/0.55/0.64 %, Indri 0.00/0.02/0.57 %,
  Veena 0/0/0 %. mlaad xtts_v2 not eligible (xtts_v2 family still seen through IndicSynth).
- IndicF5 (`mlaad/IndicF5`, `indicf5_own`) stays held out. Held-out list v4:
  `freevc24 mlaad/IndicF5 mlaad/VoxCPM2 mlaad/OmniVoice mlaad/tts_models_multilingual_multi-dataset_bark indicf5_own`.

## Global constraints
AGENTS.md rules; daytime only; no single run > ~1 h; time a short sample and ask before each long run; `du` of the
project + HF cache before/after big steps; do not delete `xlsr300m_v3` without asking; `uv run pytest -q` before every
commit; don't push. Calibrate on val only; never tune on test.

## Review focus
1. **A row other than the two swapped tools changes split** in v4 → `split_changes` check (Task 1) must show only
   Voxtral and OmniVoice rows moved, and rebuilding v3 with the v3 held-out list must reproduce v3 exactly.
2. **A copied feature differs from a fresh encode** (cross-split reuse) → Task 2 re-encodes a sample of moved clips
   live and compares (max abs diff ≈ 0, fp16).
3. **Old heads look good on OmniVoice because they trained on it**: v1/old v2 saw OmniVoice train/val clips, which are
   now in v4 `test_unseen` → the fair overall `test_unseen` comparison excludes OmniVoice; OmniVoice is reported alone.
4. **Voxtral leaves `test_unseen`, so pseudo calls lose it** → fake calls also come from Voxtral's new `test` speakers.

## Tasks

### Task 1: hindi_v4 from hindi_v3 (no audio re-read)
- `zigard.data.build.resplit(manifest, heldout, seed=0)`: rebuild splits from an already-split manifest (drop the
  mirrored `test_unseen` reals, keep every speaker's split except speakers of systems whose held-out status changed,
  then `build_manifest`). `zigard.data.manifest.split_changes(old, new)`: per-path old vs new split.
- Tests (TDD): resplit with the same held-out list is the identity; swapping one tool moves only that tool's rows,
  the new held-out tool lands only in `test_unseen`, no speaker leaks.
- `scripts/resplit_manifest.py --manifest hindi_v3.csv --heldout ... --out hindi_v4.csv`: prints per-split/per-system
  counts old vs new and the split-change table; fails if any other row moved.
- Commit `feat(data): resplit manifest with a new held-out list (F21)`.

### Task 2: xlsr300m_v4 cache
- `cache_features.py --reuse-any-split`: copy noise-free features from any split of the old cache by path (a clip's
  noise-free features do not depend on its split: fixed onset crop, deterministic codec, rng unused).
- Test: cross-split reuse copies a clip cached under another split; noisy presets still refused.
- `scripts/check_reuse.py` (or `--verify N`): re-encode N moved clips and compare with the copied features.
- Run order train, val, test, test_unseen. Time a sample, estimate, ask, run. Commit the code first.

### Task 3: heads on v4
- `train_head.py` on v4 (3 presets, F13 defaults): `xlsr-head-v2-v4`, `--commercial-only` `xlsr-head-v2c-v4`,
  `--exclude-family mlaad/Voxtral` `xlsr-head-v2-v4-loto-voxtral` → `loto_table.py` → never-seen Voxtral number.

### Task 4: fair comparison
- `score_cached.py` v1, old v2, new v2, new v2c on v4 (val, test, test_unseen).
- `scripts/f21_compare.py`: EER and FPR@FNR5 per split × preset (overall `test_unseen` excludes OmniVoice), per
  system (Voxtral and OmniVoice called out with which heads saw them), per real source (`compare_runs.py`).

### Task 5: calibrate, pseudo calls, decision
- `calibrate.py --run <new head> --scores <its v4 score_cached run>` (val reals, phone presets; same as F13).
- `build_calls(..., fake_test_systems=["mlaad/Voxtral"])` + `pseudo_calls.py --fake-test-systems`; run v1, old v2,
  new v2, new v2c. Switch rule: new v2 "likely cloned" real calls ≤ v1's AND ≥ 95 % of fake calls "likely cloned".
- Ledger the decision and every ruling with its cost if wrong.

### Task 6: hand-off
- If it switches: `docs/TASKS.md` rows + paste-ready Antigravity prompt (demo default + results doc). `AGENTS.md`
  current-plan line. Final review, tests green, merge to main locally, show the result. No push.

## Ledger
(filled in as the work runs)
