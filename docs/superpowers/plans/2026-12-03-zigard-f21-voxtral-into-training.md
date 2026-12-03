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

## Ledger (2026-12-03)

**Runs:** manifest `data/manifests/hindi_v4.csv` (36,232 rows); cache `data/features/xlsr300m_v4` (built in ~90 s:
all clips copied from v3 except 89 OmniVoice ex-val clips × opus_nb, 0 failed); heads `runs/2026-12-03-xlsr-head-v2-v4`,
`-v2c-v4`, `-v2-v4-loto-voxtral`; LOTO `runs/2026-12-03-v2-v4-loto-voxtral`; scored on v4
`runs/2026-12-03-{v1,v2old,v2-v4,v2c-v4}-on-v4`; comparison `runs/2026-12-03-f21-compare` (overall/by_system/
by_real_source.csv); pseudo calls `runs/2026-12-03-f21-pseudo-calls`. Disk: project 22 → 32 GB, HF cache 4.2 GB.

**hindi_v4 vs v3:** Voxtral 928 test_unseen → train 644 / val 102 / test 182; OmniVoice train 562 / val 89 / test 151
→ test_unseen 802. Other 28,107 paths unchanged; v3 rebuilt with the v3 list reproduces v3 exactly; leak check passed.
Totals train 14,449 → 14,531, val 2,440 → 2,453, test 7,895 → 7,926, test_unseen 11,448 → 11,322.

**Results (EER %, clean / g711_mulaw / opus_nb):**
- Never-seen Voxtral (head trained without it, v4 test): 26.4 / 37.4 / 38.9 (FPR@FNR5 59 / 82 / 85).
- Voxtral test (seen tool, unseen text groups): v1 38.0 / 39.6 / 40.6; old v2 24.2 / 32.3 / 30.7; **new v2 0.00 / 0.07 / 0.52**.
- Fair test_unseen (excl. OmniVoice, 4,125 fakes): v1 11.8 / 12.9 / 13.6; old v2 3.9 / 4.7 / 5.8;
  **new v2 3.4 / 3.6 / 4.6, FPR@FNR5 2.0 / 2.3 / 4.2**; v2c 6.0 / 6.7 / 8.7.
- OmniVoice (never seen by new v2 only): new v2 0.47 / 0.63 / 1.12.
- Regression: indicf5_own old v2 5.7 / 5.9 / 6.8 → new v2 8.2 / 7.9 / 8.6 (seeds 1–2: 7.5–10.2).
- Seeds 0/1/2 of new v2 (scratch, not kept): fair test_unseen EER 3.25–4.99, Voxtral test ≤ 0.55: stable.
- Pseudo calls (90, g711_mulaw, ~60 s): real flagged "likely cloned" v1 0/20, old v2 1/20, **new v2 0/20**, v2c 0/20;
  fakes caught v1 68/70, old v2 66/70, **new v2 70/70**, v2c 65/70. New v2: worst real call 87.3 % (unsure ≥ 90),
  every fake call 100 %.

**Decision: switch the demo default to new v2** (`runs/2026-12-03-xlsr-head-v2-v4`). Rule met: 0 real calls flagged
(≤ v1's 0) and 70/70 = 100 % fakes caught (≥ 95 %). Cost if wrong: on 20 real calls, 0 flagged still allows a
call-level false-alarm rate up to ~14 % (95 % bound); same uncertainty for v1, so the switch is not worse on evidence.

**Rulings (cost if wrong):**
1. OmniVoice held out (user). If it is easier than a future unknown tool, v4 test_unseen flatters; the never-seen
   Voxtral row is the honest worst case and is reported next to it.
2. hindi_v4 re-split from v3 rows (no audio re-read) instead of rebuilding from parts. Proven equal by the identity
   rebuild; cost if wrong: none found.
3. Features copied across splits for moved clips. Live re-encode differs by the same tiny amount as unmoved clips
   (score diff ≤ 0.007). Cost if wrong: slightly stale scores; low.
4. Fair overall test_unseen excludes OmniVoice (v1/old v2 trained on 651 of its 802 clips). OmniVoice is reported on
   its own. Cost if wrong: none for new v2, whose number with OmniVoice is better still.
5. Voxtral's 0–0.5 % and 10/10 calls are "seen tool, unseen MLAAD text groups": MLAAD groups are not distinct human
   voices, so this measures memory of Voxtral, not generalisation. Cost if wrong: overclaiming; the never-seen
   26–39 % says a new tool like Voxtral would still slip through. Results doc must say this plainly.
6. v2c retrained on v4 is byte-identical to F13 v2c (commercial-only training never used MLAAD). Report it once;
   it still cannot learn Voxtral while MLAAD stays CC BY-NC.
7. Calibration as F13: val reals, g711_mulaw (val has no opus cache). No threshold tuned on test.
8. Pseudo calls take Voxtral from its test split (`--fake-test-systems`), not the clips F13 used.
9. `zigard.predict.DEFAULT_RUN` (CLI default) stays v1 for now: `demo/models.py` uses it as its "v1" entry, so
   changing it would mislabel the demo. The demo default changes in `demo/models.py` (Antigravity, A20).
   Cost: CLI users keep v1 until a small follow-up after A20.
10. Ran at ~22:30 with the user's OK; every run < 5 min. `xlsr300m_v3` (10 GB) kept pending the user's decision.
