# Zigard F13: more cloning tools and real voices (v2 + v2-commercial) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add IndicVoices + Lahaja reals and three commercially licensed generated fake tools (+ IndicF5 as a held-out test tool), then train and evaluate v2 (all data) and v2-commercial (sellable data only).

**Architecture:** Fetch scripts write unsplit part CSVs + speaker-split maps (as for FLEURS). A pure job planner (`zigard.data.generate`) decides every fake's reference voice, text and split before any audio exists; one isolated runner per tool (`scripts/gen/<tool>/`) turns jobs into WAVs, resumably. Manifest v3, re-cache, then heads trained by the unchanged recipe, with new manifest filters for commercial-only and leave-one-tool-out.

**Tech Stack:** Python 3.12 / uv, pandas, pyarrow, huggingface_hub, torch (MPS); generators in their own uv projects: `chatterbox-tts`, `parler-tts`, OpenVoice V2 tone-colour converter (`openvoice`), IndicF5 (`transformers` remote code).

**Spec:** `docs/superpowers/specs/2026-12-02-zigard-f13-more-tools-and-voices-design.md`

## Global Constraints

- `uv run ...` only; main-env packages via `uv add`; a generator whose deps conflict gets its own uv project in `scripts/gen/<tool>/` run with `uv run --project scripts/gen/<tool> ...` (never `pip install`).
- Model input: mono, 16 kHz, float32 in [-1, 1], max 10 s; clips < 1 s rejected; the manifest drops clips < 4 s (`build_manifest.py --min-seconds 4.0`).
- Labels 1 = fake, 0 = real. Manifest columns exactly `path,label,speaker,language,system,split,source`; reals `system = "bonafide"`.
- New `source` values: `indicvoices`, `lahaja`, `zigard_gen`. New `system` values: `chatterbox_mtl`, `indic_parler`, `openvoice_v2`, `indicf5_own`.
- Commercial sources: `kathbath`, `fleurs`, `indicvoices`, `lahaja`, `zigard_gen`. Non-commercial: `indicsynth`, `mlaad`.
- Held-out list = `freevc24 mlaad/IndicF5 mlaad/VoxCPM2 mlaad/Voxtral mlaad/tts_models_multilingual_multi-dataset_bark indicf5_own`.
- IndicVoices speaker key `indicvoices/<speaker_id>`, split 70/15/15 (`split_speakers(val_frac=0.15, test_frac=0.15, seed=0)`). Lahaja: test only (`lahaja/<speaker or clip id>` pinned to test).
- Parler speaker key `indic_parler/<voice>`; voices pinned ~70/15/15.
- Fakes: reference voice and text from the same split; text never the reference clip's own; ≤ 2 fakes per reference speaker per tool; references drawn ~equally from Kathbath and IndicVoices; IndicF5 references from test speakers only, rows in `test_unseen`.
- Every `hindi_v2` row keeps its split in `hindi_v3`. No audio committed; generated audio never shared.
- Chatterbox's PerTh watermark is kept (not removed).
- Keep the working tree clean during long runs (provenance).

## Review Focus

1. **A generator emits a broken file** (silence, garbage, < 4 s, crash mid-write): it must be dropped and counted, never trained on as a fake — Task 3 test `test_gen_part_drops_missing_and_short`.
2. **IndicVoices speaker ids collide with Kathbath's numeric ids** (`hi-329` vs `329`): prefixed keys keep them apart — Task 2 test `test_indicvoices_row_prefixes_speaker`.
3. **A held-out tool reaches training through the new filters** (`indicf5_own`, or a LOTO/commercial filter that re-adds rows): `check_no_leaks` and the filters only ever remove — Task 1 tests `test_commercial_only_drops_nc_and_keeps_heldout_out_of_train`, Task 8 verification.
4. **Generation resumed after a crash** leaves a partial WAV that is then skipped as "done": writes must be atomic — Task 3 test `test_runner_skips_only_complete_outputs`.
5. **Rebuilding the manifest moves a v2 row** to another split: Task 8 verification compares every `hindi_v2` row.

---

### Task 1: Source licence table and training filters

**Files:**
- Modify: `src/zigard/data/sources.py` (add table + helpers)
- Modify: `scripts/train_head.py` (flags)
- Test: `tests/data/test_sources_f13.py`

**Interfaces:**
- Produces: `COMMERCIAL_SOURCES: frozenset[str]`, `NONCOMMERCIAL_SOURCES: frozenset[str]`; `commercial_only(df) -> DataFrame` (raises `ValueError` on a source in neither set); `TOOL_FAMILIES: dict[str, str]` (system → family; `xtts_v2` and `mlaad/tts_models_multilingual_multi-dataset_xtts_v2` → `xtts_v2`; every other system → itself); `exclude_family(df, family) -> DataFrame` (drops that family's rows from train and val only). `train_head.py --commercial-only` and `--exclude-family <name>` apply these to the manifest before training.

- [ ] **Step 1: Write failing tests** — `test_commercial_only_drops_nc_and_keeps_heldout_out_of_train` (manifest with kathbath/mlaad/indicsynth/zigard_gen rows → only commercial rows left, no row changes split), `test_commercial_only_rejects_unknown_source`, `test_exclude_family_removes_train_val_only` (xtts family gone from train+val, test rows of it kept).
- [ ] **Step 2: Run** `uv run pytest -q tests/data/test_sources_f13.py` — Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** the table and helpers in `sources.py`; add the two flags to `train_head.py`, recorded in the run's config.
- [ ] **Step 4: Run** the tests, then `uv run pytest -q` — Expected: all pass.
- [ ] **Step 5: Commit** `feat(data): commercial source table, commercial-only and leave-one-family-out filters`.

### Task 2: Fetch IndicVoices Hindi and Lahaja; collect texts

**Files:**
- Modify: `src/zigard/data/sources.py` (`indicvoices_row`, `lahaja_row`, `cap_per_speaker`)
- Create: `scripts/fetch_indicvoices_hindi.py`, `scripts/fetch_lahaja.py`, `scripts/collect_texts.py`
- Test: `tests/data/test_sources_f13.py`

**Interfaces:**
- Produces: `indicvoices_row(record, audio_path) -> dict` (label 0, `speaker = indicvoices/<id>`, source `indicvoices`); `lahaja_row(record, audio_path) -> dict` (label 0, source `lahaja`); `cap_per_speaker(df, n, seed=0) -> DataFrame`. Files: `data/raw/indicvoices/hi/*.wav`, `data/manifests/parts/hindi_indicvoices.csv`, `data/manifests/speaker_split_indicvoices.json`; `data/raw/lahaja/*.wav`, `data/manifests/parts/hindi_lahaja.csv`, `data/manifests/speaker_split_lahaja.json` (all → test); `data/manifests/texts_hi.csv` with columns `path,split,source,text` (Kathbath, FLEURS, IndicVoices reals; split from the speaker maps).

- [ ] **Step 0: Inspect** one IndicVoices Hindi shard's and one Lahaja shard's schema (speaker id, text, duration, audio columns; task type for extempore/conversational). Record column names in the ledger. Needs HF access granted.
- [ ] **Step 1: Write failing tests** — `test_indicvoices_row_prefixes_speaker` (record `{"speaker_id": "329"}` → `indicvoices/329`, never equal to Kathbath's `hi-329`), `test_lahaja_row_is_real_lahaja`, `test_cap_per_speaker_limits_and_is_deterministic` (≤ n per speaker; same seed → same rows).
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement** helpers; fetch scripts follow `fetch_fleurs_hindi.py` (shard by shard, `write_atomic`, resumable, `drop_unloadable`, stop at 6,000 kept IndicVoices clips with ≤ 4 per speaker, preferring extempore/conversational); split map with `split_speakers(val_frac=0.15, test_frac=0.15, seed=0)`; `collect_texts.py` reads only text columns (Kathbath shards via `data/meta/kathbath_hindi_meta.parquet` row positions, FLEURS `transcription`, IndicVoices text).
- [ ] **Step 4: Run** tests + full suite — Expected: pass. Then run both fetches and `collect_texts.py`. Expected: ~6,000 IndicVoices rows from ≥ 1,500 speakers, Lahaja all rows, texts for every split.
- [ ] **Step 5: Commit** `feat(data): fetch IndicVoices Hindi and Lahaja, collect transcripts (F13)`.

### Task 3: Generation job planner and shared runner I/O

**Files:**
- Create: `src/zigard/data/generate.py`
- Test: `tests/data/test_generate.py`

**Interfaces:**
- Consumes: the speaker maps and `texts_hi.csv` from Task 2; `hindi_v2.csv`.
- Produces:
  - `JOB_COLUMNS = ["job_id", "tool", "split", "speaker", "ref_path", "src_path", "text", "out_path"]`
  - `plan_clone_jobs(reals, texts, tool, n, per_speaker=2, seed=0, splits=("train","val","test")) -> DataFrame` — reference = a real clip; `speaker` = its speaker; `text` from another clip of the same split; references alternate Kathbath / IndicVoices; `src_path` empty.
  - `plan_vc_jobs(reals, n, per_speaker=2, seed=0) -> DataFrame` — `ref_path` (target timbre) and `src_path` (content) from different speakers of the same split; `speaker` = target.
  - `plan_parler_jobs(voices, texts, n, seed=0) -> DataFrame` — voices pinned to splits ~70/15/15; `speaker = indic_parler/<voice>`; `ref_path`, `src_path` empty.
  - For `tool="indicf5_own"`: `plan_clone_jobs(..., splits=("test",))`, job split written as `test_unseen`.
  - `gen_part(jobs, min_seconds=4.0) -> tuple[DataFrame, DataFrame]` — manifest rows (label 1, `system = tool`, source `zigard_gen`) for outputs that exist, load and are ≥ min_seconds; second frame = dropped jobs with reason.
  - `run_jobs(jobs_csv, synth: Callable[[Series], tuple[np.ndarray, int]])` — skips jobs whose `out_path` exists, writes each WAV via a temp file + rename, logs failures to `<jobs_csv>.failures.csv` and continues.

- [ ] **Step 1: Write failing tests** — `test_clone_jobs_same_split_and_foreign_text`, `test_clone_jobs_cap_per_speaker` (≤ 2 per speaker per tool), `test_clone_jobs_balance_sources` (Kathbath vs IndicVoices references within ±10%), `test_indicf5_jobs_only_test_speakers_and_test_unseen`, `test_vc_jobs_two_speakers_same_split`, `test_parler_jobs_pin_voices`, `test_gen_part_drops_missing_and_short`, `test_runner_skips_only_complete_outputs` (a leftover temp file is not "done"; a synth exception is logged and the run continues).
- [ ] **Step 2: Run** `uv run pytest -q tests/data/test_generate.py` — Expected: FAIL.
- [ ] **Step 3: Implement** `generate.py`.
- [ ] **Step 4: Run** tests + full suite — Expected: pass.
- [ ] **Step 5: Commit** `feat(data): fake-generation job planner and resumable runner (F13)`.

### Tasks 4–7: One generator each (Chatterbox, Indic Parler-TTS, OpenVoice V2, IndicF5)

Same shape for each; one task and one commit per tool so a tool that will not run is dropped alone (ruling, per the spec's Risks: proceed with ≥ 2 training tools + IndicF5).

**Files (per tool `<t>` ∈ `chatterbox_mtl`, `indic_parler`, `openvoice_v2`, `indicf5_own`):**
- Create: `scripts/gen/<t>/pyproject.toml` (own uv project, only if deps conflict with the main env; else use the main env), `scripts/gen/<t>/run.py` (`synth(job) -> (wav, sr)` + `run_jobs`), `scripts/plan_jobs.py` (once, Task 4: `--tool <t> --n <N>` writes `data/gen/<t>/jobs.csv`).
- Test: `tests/data/test_generate.py` already covers planning/runner; each tool adds no unit test (its `synth` wraps a third-party model).

**Amounts:** `chatterbox_mtl` **500** (user, 2026-12-02: ~25 s/clip on MPS); `indic_parler` **1,000** (user, 2026-12-02: ~25 s/clip on CPU, MPS ~70 s; only 4 Hindi voices; runs on CPU side by side with Chatterbox on MPS); `openvoice_v2` 2,000; `indicf5_own` 1,000.

**Run rules (user, 2026-12-02):** daytime only, in chunks (`--limit`), never overnight. Before any full run, time the tool on a few clips and tell the user the expected hours; start only on their yes.

- [ ] **Step 1: Plan jobs** — `uv run python scripts/plan_jobs.py --tool <t> --n <N>`. Expected: job counts per split ≈ 70/15/15 (IndicF5: all `test_unseen`).
- [ ] **Step 2: Smoke** — run the tool on 3 jobs (`--limit 3`). Expected: 3 WAVs, 4–15 s, audibly Hindi speech; for clone tools, voice plausibly the reference's. Record time per clip and device (MPS or CPU) in the ledger.
- [ ] **Step 3: Full run in background** (`caffeinate -i`), resumable. Expected: < 5% failures in `jobs.csv.failures.csv`.
- [ ] **Step 4: Part** — `gen_part` → `data/manifests/parts/hindi_gen_<t>.csv`. Expected: ≥ 90% of jobs kept.
- [ ] **Step 5: Commit** `feat(gen): <t> generator (F13)` (code + pyproject/uv.lock of the tool project only).

### Task 8: Manifest v3

**Files:**
- Modify: `scripts/build_manifest.py` (`HELDOUT` += `indicf5_own`)

- [ ] **Step 1: Build** `uv run python scripts/build_manifest.py --parts <v2 parts> data/manifests/parts/hindi_indicvoices.csv data/manifests/parts/hindi_lahaja.csv data/manifests/parts/hindi_gen_*.csv --speaker-split data/manifests/speaker_split_hi.json data/manifests/speaker_split_fleurs.json data/manifests/speaker_split_indicvoices.json data/manifests/speaker_split_lahaja.json data/manifests/speaker_split_gen.json --out data/manifests/hindi_v3.csv` (Task 3's planner also writes `speaker_split_gen.json` for `indic_parler/<voice>` keys). Expected: leak check passes; table of system × split printed.
- [ ] **Step 2: Verify** — every `hindi_v2.csv` row appears in v3 with the same split (expected: "old rows identical: True"); no non-commercial source in `commercial_only(v3)`; `indicf5_own` and Lahaja appear only in test/test_unseen as specified.
- [ ] **Step 3: Commit** `feat(data): hindi_v3 manifest with IndicVoices, Lahaja and generated tools (F13)`; ledger the per-split counts.

### Task 9: Re-cache features (background, ~10 h)

- [ ] **Step 1:** `rm -rf data/features/xlsr300m` (user, 2026-12-02: delete the old cache, no backup; v1/v2 runs keep their scores.csv, so nothing downstream needs it); run `caffeinate -i uv run python scripts/cache_features.py --manifest data/manifests/hindi_v3.csv` in the background. Expected: every split × preset line "0 failed" (or failures listed in `<preset>.failures.csv`, < 0.5%).
- [ ] **Step 2:** Ledger the result. (No commit: data only.)

### Task 10: Train v2, v2-commercial and leave-one-family-out heads

- [ ] **Step 1:** `uv run python scripts/train_head.py --manifest data/manifests/hindi_v3.csv --run-name xlsr-head-v2`. Expected: history with val_loss; provenance clean.
- [ ] **Step 2:** same with `--commercial-only --run-name xlsr-head-v2c`. Expected: config records `commercial_only: true`; no `indicsynth`/`mlaad` rows used.
- [ ] **Step 3:** For each training family (from `TOOL_FAMILIES` over v3's train systems), `--exclude-family <f> --run-name xlsr-head-v2-loto-<f>`. Then `scripts/loto_table.py` (new, small): for each run, EER and FPR@FNR5 on the left-out family's `test` clips vs all `test` reals → `runs/<date>-v2-loto/loto.csv`.
- [ ] **Step 4:** Commit `feat(train): leave-one-family-out table script (F13)` (code only).

### Task 11: Live evaluation, comparison and demo-level check

**Files:**
- Create: `scripts/pseudo_calls.py` (the F17–F19 check as a script: builds ~60 s same-speaker real calls from test reals and ~60 s same-system fake calls from `test_unseen` fakes, up to 20 per system incl. `indicf5_own`; prints verdict counts per group)
- Test: `tests/test_pseudo_calls.py` — `test_build_calls_groups_by_speaker_and_length` (calls ≥ 45 s, one speaker or system per call)

- [ ] **Step 1: TDD** the call builder (test → fail → implement → pass).
- [ ] **Step 2: Runs** (background, clean tree): Run C′ = v1 head on `hindi_v3`; Run D = v2; Run E = v2c; each `evaluate.py --manifest data/manifests/hindi_v3.csv --splits val test test_unseen --presets clean g711_mulaw opus_nb`.
- [ ] **Step 3: Compare** `compare_runs.py --runs <C′> <D> <E> --labels v1 v2 v2c` and also `--runs runs/2026-12-02-zigard-v1-pp2 <D> <E>` (the ≤ 5% goal is FPR@FNR5 on `test_unseen` over rows all compared runs scored). Expected: 0 unexpected dropped rows.
- [ ] **Step 4: Calibrate** v2 and v2c (`scripts/calibrate.py --run <head> --scores <eval run>/scores.csv`), then `scripts/pseudo_calls.py` for v1, v2, v2c. Expected: verdict counts per group.
- [ ] **Step 5: Demo switch** — if v2 has fewer real calls "likely cloned" than v1 and ≥ 95% of fake calls "likely cloned", set `predict.DEFAULT_RUN` to the v2 head run (test updated first if any asserts the path); else keep v1. Ledger the decision.
- [ ] **Step 6: Commit** `feat(eval): pseudo-call check script; v2 results (F13)`.

### Task 12: Board and hand-off

- [ ] **Step 1:** `docs/TASKS.md`: F13 done (runs listed); add Antigravity rows: A14 `data/SOURCES.md` + `docs/licences.md` rows for IndicVoices, Lahaja (card says CC BY 4.0, tag says MIT), Chatterbox, Indic Parler-TTS, OpenVoice V2, IndicF5, with the watermark note; A15 results report (v1 vs v2 vs v2c, LOTO table, per real source, demo check). `AGENTS.md` current plan line → this plan.
- [ ] **Step 2:** `uv run pytest -q`; commit `docs: F13 done, A14/A15 rows`.
