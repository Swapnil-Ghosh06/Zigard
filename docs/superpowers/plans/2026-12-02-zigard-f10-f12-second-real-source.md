# Zigard F10 + F12: run hygiene and a second real-Hindi source — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make runs reproducible and robust (F10), then measure and remove Zigard's two suspected shortcuts — real-clip corpus and bit depth — with FLEURS Hindi as a second real source and a before/after table (F12).

**Architecture:** F10 adds run provenance, failure-tolerant caching, and val-loss early stopping. F12 adds a FLEURS part to the manifest (`hindi_v2.csv`), live Zigard scoring in `evaluate.py`, per-real-source metrics, and a 16-bit quantisation step in `load_clip`. Three live runs on the same clips (A: v0 + old preprocessing, B: v0 + 16-bit, C: retrained v1 + 16-bit) feed one comparison table.

**Tech Stack:** Python 3.12 via uv, PyTorch (MPS), soundfile, pyarrow + huggingface_hub, pandas, pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-zigard-voice-clone-detector-design.md`, section "v1.2 changes" (earlier sections are context).

## Global Constraints

- Python 3.12 via `uv`; run everything as `uv run ...`; add packages with `uv add`, never `pip install`.
- Model input: mono, 16 kHz, float32 in [-1, 1], max 10 s; clips shorter than 1 s are rejected.
- Labels: 1 = fake/cloned, 0 = real. Scores: higher = more likely fake.
- Manifest columns (exact): `path,label,speaker,language,system,split,source`. `system = "bonafide"` for real clips.
- Phone presets (exact names): `clean`, `g711_mulaw`, `g711_alaw`, `opus_nb`, `g722`, `g711_mulaw_noisy`.
- Never commit audio. `data/` and `runs/` are gitignored. Public datasets only; record each source in `data/SOURCES.md`.
- No speaker may appear in two splits. Held-out cloners appear only in `test_unseen`.
- Claude edits only `src/ tests/ configs/ scripts/ docs/superpowers/`; `docs/TASKS.md` is shared (small edits, commit right away).
- `uv run pytest -q` green before every commit; one task per commit (or a few small ones).
- FLEURS splits map one-to-one: FLEURS train → train, validation → val, test → test (and its reals into test_unseen as for Kathbath). Speaker key `fleurs/<fleurs split>/<id>`, `source = "fleurs"`.
- 16-bit quantisation is `round(x·32768)/32768`, clipped to `[-1, 32767/32768]`, no dither, applied right after reading, before resampling. `PREPROCESS_VERSION` goes 1 → 2 with it.
- Run A must be produced **before** the 16-bit commit lands.
- Before/after table uses only live runs A, B, C on the clips all three scored, presets `clean`, `g711_mulaw`, `opus_nb`, splits val/test/test_unseen.

## Review Focus

1. **A clip that fails to load during live evaluation** (corrupt FLEURS file, ffmpeg error): the run should record it and continue, not lose an hour of scoring — Task 4 test `test_score_clips_skips_failing_clip`.
2. **Per-preset cache subsets that differ** (a clip failed in `opus_nb` but not `clean`): training must use only clips present in every requested preset, with labels still aligned — Task 2 test `test_load_split_intersects_presets`.
3. **A run started from a dirty working tree**: provenance must say so, otherwise "which code made Run A" is a guess — Task 1 test `test_provenance_flags_dirty_tree`.
4. **Old runs' `head.pt` (v0) loading into the new live path**: v0's `config.json` predates F10, so `load_head` must work from `hidden`/`dropout` alone — Task 4 test `test_load_head_from_v0_style_config`.
5. **Rebuilding the manifest moves an existing clip to another split**: the before/after comparison and v0 itself would be invalid — Task 6 verification step compares every non-FLEURS row of `hindi_v2.csv` with `hindi_v1.csv`.

---

### Task 1: Run provenance and cache pinning (F10: M11 + M2)

**Files:**
- Create: `src/zigard/provenance.py`
- Modify: `src/zigard/data/audio.py` (add `PREPROCESS_VERSION = 1`), `src/zigard/channel/simulator.py` (add `presets_fingerprint`), `src/zigard/features/cache.py:31-43` (meta keys), `src/zigard/eval/harness.py:89-93` (`save_run`), `scripts/evaluate.py`, `scripts/train_head.py`
- Test: `tests/test_provenance.py`, `tests/features/test_cache.py`, `tests/channel/test_simulator.py`

**Interfaces:**
- Produces: `zigard.data.audio.PREPROCESS_VERSION: int`; `zigard.channel.simulator.presets_fingerprint() -> str` (sha256 hex of the sorted preset definitions); `zigard.provenance.run_provenance(store_meta: dict | None = None, repo: Path = Path(".")) -> dict` with keys `git_sha`, `git_dirty`, `preprocess_version`, `presets` (name → preset fields), `presets_fingerprint`, `feature_store` (the meta or `None`); `save_run(run_dir, results, config, store_meta: dict | None = None)` writes `config.json` = `{**config, "provenance": run_provenance(store_meta)}`. `FeatureStore.open` meta gains `preprocess_version` and `presets_fingerprint`, read at call time (module attribute, so a monkeypatch changes it).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_provenance.py
def test_provenance_has_git_and_preprocess(tmp_path):
    p = run_provenance()
    assert len(p["git_sha"]) == 40 and isinstance(p["git_dirty"], bool)
    assert p["preprocess_version"] == audio.PREPROCESS_VERSION
    assert set(p["presets"]) == set(PRESETS) and p["feature_store"] is None

def test_provenance_flags_dirty_tree(tmp_path):
    # init a throwaway repo in tmp_path, commit one file, then modify it
    assert run_provenance(repo=tmp_path)["git_dirty"] is True

def test_save_run_embeds_provenance(tmp_path):
    save_run(tmp_path, pd.DataFrame(columns=RESULT_COLUMNS), {"model": "x"}, store_meta={"encoder": "e"})
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["model"] == "x" and cfg["provenance"]["feature_store"] == {"encoder": "e"}

# tests/channel/test_simulator.py
def test_presets_fingerprint_changes_with_presets(monkeypatch):
    before = presets_fingerprint()
    monkeypatch.setitem(simulator.PRESETS, "clean", dataclasses.replace(simulator.PRESETS["clean"], noise_snr_db=10.0))
    assert presets_fingerprint() != before

# tests/features/test_cache.py
def test_store_rejects_other_preprocess_version(tmp_path, monkeypatch):
    _store(tmp_path)
    monkeypatch.setattr(audio, "PREPROCESS_VERSION", audio.PREPROCESS_VERSION + 1)
    with pytest.raises(StaleCacheError):
        _store(tmp_path)
```

(Use the real field name of `ChannelPreset` for the replaced field.)

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_provenance.py tests/channel/test_simulator.py tests/features/test_cache.py -q`
Expected: FAIL (ImportError for `zigard.provenance` / `presets_fingerprint`; the cache test does not raise).

- [ ] **Step 3: Implement** `PREPROCESS_VERSION = 1`, `presets_fingerprint`, `run_provenance` (git via `subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo)` and `git status --porcelain`; `None`/`True` if git is unavailable), the two new cache meta keys, and `save_run(..., store_meta=None)`. `scripts/train_head.py` passes `store.meta`; `scripts/evaluate.py` passes nothing.

- [ ] **Step 4: Run the whole suite**

Run: `uv run pytest -q`
Expected: all pass (106 + 5 new).

- [ ] **Step 5: Commit**

```bash
git add src/zigard/provenance.py src/zigard/data/audio.py src/zigard/channel/simulator.py src/zigard/features/cache.py src/zigard/eval/harness.py scripts/evaluate.py scripts/train_head.py tests/
git commit -m "feat(runs): record git sha, preprocessing version and presets in every run and cache"
```

---

### Task 2: Failure-tolerant feature caching (F10: M3 + M4)

**Files:**
- Create: `src/zigard/features/encode.py`
- Modify: `scripts/cache_features.py:52-71` (use `encode_split`), `src/zigard/features/cache.py` (failures file), `src/zigard/train/train_head.py:33-44,112-124` (`load_split`, `score_features`)
- Test: `tests/features/test_encode.py`, `tests/train/test_train_head.py`

**Interfaces:**
- Consumes: `FeatureStore` (Task 1 meta), `ClipDataset`.
- Produces:
  - `encode_split(ds: ClipDataset, encode: Callable[[torch.Tensor], torch.Tensor], batch_size: int = 8, workers: int = 4, progress: str = "", every: int = 1000) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]` → features **float16** (converted per batch), `idx` int64, failures frame with columns `idx, path, stage, error` (`stage` ∈ `load`, `encode`). A clip whose `ds[i]` raises is retried once, then recorded. A batch whose `encode` raises is re-encoded one clip at a time; clips that still fail are recorded.
  - `FeatureStore.write_failures(split, preset, failures: pd.DataFrame) -> None` → `<root>/<split>/<preset>.failures.csv` (written only when non-empty).
  - `load_split(store, manifest, split, presets) -> tuple[np.ndarray, np.ndarray, np.ndarray]` → `feats [P, N', L, F]`, `labels [N']`, `keep [N']` = sorted positions (into the split-filtered manifest) present in **every** preset. Raises `ValueError` if a cached idx is duplicated or ≥ the split size. Prints `"{split}: {missing} of {n} clips missing from the cache"` when `missing > 0`.
  - `train_head` and `score_features` use `keep` (score frame rows = `sub.iloc[keep]`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/features/test_encode.py  (use a tiny fake ClipDataset-like object and a lambda encoder)
def test_encode_split_returns_float16_in_order(): ...
    # assert feats.dtype == np.float16 and idx.tolist() == list(range(n)) and failures.empty

def test_encode_split_records_load_failure_and_continues():
    # ds[3] always raises -> idx excludes 3, failures has one row: idx 3, stage "load"

def test_encode_split_retries_flaky_load_once():
    # ds[3] raises only on the first call -> idx includes 3, failures empty

def test_encode_split_isolates_bad_clip_in_batch():
    # encode raises when the batch contains clip 5 -> others encoded, failures has idx 5, stage "encode"

# tests/train/test_train_head.py
def test_load_split_intersects_presets(tmp_path):
    # cache clean with all clips, opus_nb missing clip 2 -> keep excludes 2, labels == sub.label[keep]

def test_load_split_rejects_duplicate_idx(tmp_path):
    with pytest.raises(ValueError): ...
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/features/test_encode.py tests/train/test_train_head.py -q`
Expected: FAIL (no module `zigard.features.encode`; `load_split` returns 2 values / raises on a subset).

- [ ] **Step 3: Implement** `encode_split`, `write_failures`, new `load_split`, and the `train_head`/`score_features` changes. `cache_features.py` keeps its thread-pool behaviour (`torch.set_num_threads(1)`) by delegating to `encode_split`, writes features and failures, and prints the failure count per preset.

- [ ] **Step 4: Run the whole suite**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/zigard/features/ src/zigard/train/train_head.py scripts/cache_features.py tests/
git commit -m "fix(cache): one bad clip no longer loses a preset; load_split accepts cache subsets"
```

---

### Task 3: Early stopping on validation loss (F10: M5)

**Files:**
- Modify: `src/zigard/train/train_head.py:63-110`
- Test: `tests/train/test_train_head.py`

**Interfaces:**
- Produces: `train_head` history columns `epoch, train_loss, val_loss, val_eer`. Best epoch and early stopping use `val_loss` (mean over val presets of the same weighted `BCEWithLogitsLoss`), improvement threshold `1e-4`. `val_eer` is logged and may be NaN (single-class val) without crashing.

- [ ] **Step 1: Write the failing tests**

```python
def test_history_has_val_loss(tmp_path):
    _, hist = train_head(*_setup(tmp_path)[:2], HeadConfig(epochs=3, ...))
    assert list(hist.columns) == ["epoch", "train_loss", "val_loss", "val_eer"]

def test_saturated_val_eer_does_not_stop_training(tmp_path):
    # strongly separable data: val_eer is 0 from epoch 0; with patience=2 and epochs=8,
    # training must run more than 3 epochs because val_loss keeps falling
    assert len(hist) > 3

def test_single_class_val_does_not_crash(tmp_path):
    # val split with only reals -> trains, hist.val_eer is all NaN, head returned
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/train/test_train_head.py -q`
Expected: FAIL (no `val_loss` column; saturated run stops at 3 epochs; single-class val raises or `best` is None).

- [ ] **Step 3: Implement** `_val_loss(head, feats, labels, loss_fn) -> float` and switch the stopping rule. `_val_eer` returns NaN instead of raising when val has one class.

- [ ] **Step 4: Run the whole suite** — `uv run pytest -q` → all pass.

- [ ] **Step 5: Commit** — `git commit -m "fix(train): early stopping on val loss; saturated or single-class val no longer breaks training"`

---

### Task 4: Live Zigard scoring and progress in evaluate.py (F10 progress + F12 enabler)

**Files:**
- Modify: `src/zigard/models/head.py` (add `load_head`), `src/zigard/eval/harness.py:55-75` (`score_clips`), `scripts/evaluate.py`
- Test: `tests/models/test_head.py`, `tests/eval/test_harness.py`

**Interfaces:**
- Consumes: `LayerWeightedHead`, `XLSRDetector`, `SSLEncoder(DEFAULT_ENCODER)`.
- Produces:
  - `load_head(run_dir: Path) -> LayerWeightedHead` — reads `config.json` (`hidden`, `dropout`; defaults 256/0.2 if absent) and `head.pt`; returns the head in eval mode.
  - `score_clips(score_fn, manifest, presets, splits=("test", "test_unseen"), batch_size=16, workers=4, every=500) -> pd.DataFrame` — loads clips with a thread pool (like `cache_features`), prints `"{split}/{preset}: {k}/{N}, {rate:.1f} clips/s"` every `every` clips, skips clips whose load raises (retried once) and returns the skipped ones in `frame.attrs["failures"]` (columns `split, preset, idx, path, error`). Output rows keep all manifest columns, including `source`.
  - `evaluate.py`: `--model zigard --head <run dir>` (required with zigard), `--splits` (default `test test_unseen`); writes `failures.csv` when any; `scores.csv` gains a `source` column.

- [ ] **Step 1: Write the failing tests**

```python
# tests/models/test_head.py
def test_load_head_roundtrip(tmp_path):
    head = LayerWeightedHead(n_layers=3, feat_dim=4, hidden=8); head.set_normalization(torch.randn(3, 4), torch.rand(3, 4) + 0.5)
    torch.save(head.state_dict(), tmp_path / "head.pt"); (tmp_path / "config.json").write_text('{"hidden": 8, "dropout": 0.2}')
    x = torch.randn(2, 3, 4)
    assert torch.allclose(load_head(tmp_path)(x), head.eval()(x))

def test_load_head_from_v0_style_config(tmp_path):
    # config.json with the v0 keys only (model, encoder, manifest, epochs, lr, batch_size, patience, hidden, dropout, ...) loads

# tests/eval/test_harness.py
def test_score_clips_prints_progress(manifest, capsys):
    score_clips(lambda b: torch.zeros(len(b["wav"])), manifest, ["clean"], every=2)
    assert "test/clean: 2/" in capsys.readouterr().out

def test_score_clips_skips_failing_clip(manifest, tmp_path):
    # overwrite one test clip's file with garbage bytes
    frame = score_clips(...)
    assert len(frame.attrs["failures"]) == 1 and bad_path not in set(frame.path)

def test_score_clips_same_scores_with_threads(manifest):
    # workers=1 and workers=4 give identical frames (order and scores)
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/models/test_head.py tests/eval/test_harness.py -q`
Expected: FAIL (`load_head` missing; `score_clips` has no `every`/`workers`).

- [ ] **Step 3: Implement** `load_head`, the new `score_clips`, and the `evaluate.py` flags. The zigard model is `detector_score_fn(XLSRDetector(SSLEncoder(DEFAULT_ENCODER), load_head(args.head)))`.

- [ ] **Step 4: Run the whole suite** — `uv run pytest -q` → all pass.

- [ ] **Step 5: Smoke run on the real v0 head**

Run: `uv run python scripts/evaluate.py --manifest data/manifests/hindi_v1.csv --model zigard --head runs/2026-12-01-xlsr-head-v0 --splits test --presets clean --run-name smoke-zigard-live`
Expected: progress lines, then a test/clean EER within ±0.005 of v0's cached result (0.0070). Delete `runs/*-smoke-zigard-live` afterwards.

- [ ] **Step 6: Commit** — `git commit -m "feat(eval): live Zigard scoring from a run's head, thread-pool loading with progress and skipped-clip report"`

---

### Task 5: Per-real-source metrics and the before/after comparison

**Files:**
- Modify: `src/zigard/eval/harness.py` (add `summarize_by_real_source`), `scripts/evaluate.py` (write it)
- Create: `scripts/compare_runs.py`
- Test: `tests/eval/test_harness.py`, `tests/eval/test_compare.py`

**Interfaces:**
- Consumes: scored frames with `split, preset, label, source, score`.
- Produces:
  - `REAL_SOURCE_COLUMNS = ["split", "preset", "source", "n_real", "n_fake", "eer", "fpr_at_fnr5", "fpr_at_val_threshold"]`
  - `val_thresholds(frame, miss_rate=0.05) -> dict[str, float]` — per preset, `np.quantile(val fake scores, miss_rate)`.
  - `summarize_by_real_source(frame, miss_rate=0.05) -> pd.DataFrame` — for each split × preset × real `source`: that source's reals vs **all** fakes of the split × preset (EER, FPR@FNR5), plus `fpr_at_val_threshold` = share of that source's reals scoring ≥ the preset's val threshold (NaN when the frame has no val rows).
  - `evaluate.py` writes `metrics_by_real_source.csv` on every run.
  - `scripts/compare_runs.py --runs DIR [DIR ...] --labels L [L ...] --out DIR` — reads each run's `scores.csv`, keeps only `(split, preset, path)` keys present in **all** runs, prints how many rows were dropped per run, and writes `before_after.csv` = `summarize_by_real_source` of each run with a leading `model` column, plus `before_after_wide.csv` (rows split × preset × source, columns `eer_<label>` and `fpr_at_val_threshold_<label>`).

- [ ] **Step 1: Write the failing tests**

```python
def test_summarize_by_real_source_uses_all_fakes(): 
    # 2 sources of reals, 4 fakes; source "a" reals all score 0, source "b" reals all score 1, fakes 0.9
    # -> eer(a) == 0, eer(b) > 0.4, n_fake == 4 for both

def test_val_threshold_fpr():
    # val fakes scores 0..99 -> threshold = quantile 0.05; reals at 50 -> fpr_at_val_threshold == 1.0, reals at 1 -> 0.0

def test_no_val_rows_gives_nan(): ...

# tests/eval/test_compare.py
def test_compare_runs_intersects_clips(tmp_path):
    # run1 scores 10 clips, run2 the same minus one -> both summarised on 9 clips; before_after.csv has model column with both labels
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/eval -q` → FAIL (names missing).

- [ ] **Step 3: Implement** the functions, the CSV write in `evaluate.py`, and `compare_runs.py` (its core in a function `compare(runs: list[Path], labels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]` so the test calls it directly).

- [ ] **Step 4: Run the whole suite** — `uv run pytest -q` → all pass.

- [ ] **Step 5: Commit** — `git commit -m "feat(eval): per-real-source metrics, val-threshold false alarms, before/after comparison"`

---

### Task 6: FLEURS Hindi reals and `hindi_v2.csv`

**Files:**
- Modify: `src/zigard/data/sources.py` (add `fleurs_row`, `FLEURS_SPLITS`), `scripts/build_manifest.py` (`--speaker-split` takes several files)
- Create: `scripts/fetch_fleurs_hindi.py`
- Test: `tests/data/test_sources.py`, `tests/data/test_build.py`

**Interfaces:**
- Produces:
  - `FLEURS_SPLITS = {"train": "train", "validation": "val", "test": "test"}`
  - `fleurs_row(record: dict, audio_path: str, fleurs_split: str) -> dict` → manifest row: `label=0`, `system="bonafide"`, `source="fleurs"`, `language="hi"`, `speaker=f"fleurs/{fleurs_split}/{record['id']}"`.
  - `fetch_fleurs_hindi.py --data-dir data` — downloads the three `google/fleurs` `parquet-data/hi_in/*.parquet` files (ungated, ~2 GB), writes each row's audio bytes unchanged to `data/raw/fleurs/hi/<fleurs split>_<row:05d>.wav`, drops unloadable clips, writes `data/manifests/parts/hindi_fleurs.csv` and `data/manifests/speaker_split_fleurs.json` (each FLEURS speaker key → `FLEURS_SPLITS[split]`). Resumable: existing files are skipped.

- [ ] **Step 1: Write the failing tests**

```python
def test_fleurs_row():
    r = fleurs_row({"id": 1766, "gender": 0}, "x.wav", "validation")
    assert r == dict(path="x.wav", label=0, speaker="fleurs/validation/1766", language="hi",
                     system="bonafide", split="", source="fleurs")   # match _row's actual split placeholder

def test_build_keeps_fleurs_in_its_split(tmp_path):
    # existing-style part + a FLEURS part whose speakers are fixed to train/val/test
    out = build_manifest([part_a, fleurs_part], heldout=[...], fixed_split={**a_fixed, **fleurs_fixed})
    # every fleurs/train/* row is in train, fleurs/validation/* in val, fleurs/test/* in test and test_unseen

def test_build_unchanged_for_existing_rows_when_fleurs_added(tmp_path):
    # build with [part_a] and with [part_a, fleurs_part]: part_a's (path, split) pairs are identical
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/data -q` → FAIL (`fleurs_row` missing).

- [ ] **Step 3: Implement** `fleurs_row`, the fetch script, and multi-file `--speaker-split` (merged dicts; error on a key that maps to two splits).

- [ ] **Step 4: Run the whole suite** — `uv run pytest -q` → all pass. Commit:

```bash
git commit -m "feat(data): FLEURS Hindi reals as a second real source"
```

- [ ] **Step 5: Real run: fetch and build**

```bash
uv run python scripts/fetch_fleurs_hindi.py
uv run python scripts/build_manifest.py \
  --parts data/manifests/parts/hindi_indicsynth_kathbath.csv data/manifests/parts/hindi_mlaad.csv data/manifests/parts/hindi_fleurs.csv \
  --speaker-split data/manifests/speaker_split_hi.json data/manifests/speaker_split_fleurs.json \
  --out data/manifests/hindi_v2.csv
```
Expected: FLEURS part ≈ 2,777 rows; `hindi_v2.csv` written; "leak check passed".

- [ ] **Step 6: Verify existing clips kept their split**

Run:
```bash
uv run python -c "
import pandas as pd
a=pd.read_csv('data/manifests/hindi_v1.csv'); b=pd.read_csv('data/manifests/hindi_v2.csv'); b=b[b.source!='fleurs']
k=['path','split','label','speaker','system']
print('old rows identical:', a[k].sort_values(k).reset_index(drop=True).equals(b[k].sort_values(k).reset_index(drop=True)))
print(pd.read_csv('data/manifests/hindi_v2.csv').groupby(['split','source']).size().unstack(fill_value=0))"
```
Expected: `old rows identical: True`; fleurs counts in train/val/test/test_unseen, test and test_unseen equal. If `False`, stop and debug (the before/after table is invalid otherwise).

- [ ] **Step 7: Record the source** — append a FLEURS row to `data/SOURCES.md` (URL `https://huggingface.co/datasets/google/fleurs`, CC BY 4.0, date, `hi_in` all splits, field mapping above; note "no speaker ids; relies on FLEURS's train vs dev/test speaker separation"; native format 16 kHz float WAV). Add a TASKS.md row for Antigravity: "A12 `docs/licences.md`: add FLEURS (CC BY 4.0)". Commit TASKS.md.

---

### Task 7: Run A — v0, preprocessing v1 (the "before")

**Precondition:** Tasks 1–6 committed; `PREPROCESS_VERSION == 1`; working tree clean (`git status --porcelain` empty).

- [ ] **Step 1: Run**

```bash
uv run python scripts/evaluate.py --manifest data/manifests/hindi_v2.csv --model zigard \
  --head runs/2026-12-01-xlsr-head-v0 --splits val test test_unseen \
  --presets clean g711_mulaw opus_nb --run-name zigard-v0-pp1
```
Expected: about 27k clip scorings (~1 h); `runs/<date>-zigard-v0-pp1/` with `metrics.csv`, `metrics_by_real_source.csv`, `scores.csv`; `config.json` provenance shows `preprocess_version: 1`, `git_dirty: false`.

- [ ] **Step 2: Sanity check** — Kathbath rows of `metrics_by_real_source.csv` for test/clean should be close to v0's cached test/clean EER (0.0070). Record both FLEURS and Kathbath EER per split × preset in the ledger.

---

### Task 8: 16-bit quantisation (PREPROCESS_VERSION 2) and Run B

**Files:**
- Modify: `src/zigard/data/audio.py` (`quantize_16bit`, call it in `load_clip`, `PREPROCESS_VERSION = 2`)
- Test: `tests/data/test_audio.py`

**Interfaces:**
- Produces: `quantize_16bit(wav: np.ndarray) -> np.ndarray` (float32); `load_clip` applies it right after `_read`, before resampling.

- [ ] **Step 1: Write the failing tests**

```python
def test_quantize_leaves_pcm16_unchanged():
    k = np.arange(-32768, 32768, 7, dtype=np.int32)
    x = (k / 32768).astype(np.float32)
    assert np.array_equal(quantize_16bit(x), x)

def test_quantize_clips_to_int16_range():
    assert quantize_16bit(np.array([1.0, -1.5], np.float32)).tolist() == [32767 / 32768, -1.0]

def test_load_clip_same_for_24bit_and_its_16bit_version(tmp_path):
    # int16 speech-like signal written as PCM_16; the same samples plus sub-half-LSB offsets written as PCM_24
    assert np.array_equal(load_clip(p24), load_clip(p16))

def test_preprocess_version_is_2():
    assert audio.PREPROCESS_VERSION == 2
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/data/test_audio.py -q` → FAIL (`quantize_16bit` missing).

- [ ] **Step 3: Implement** `quantize_16bit` (`np.clip(np.round(x * 32768), -32768, 32767) / 32768`) and wire it in.

- [ ] **Step 4: Run the whole suite** — `uv run pytest -q` → all pass. Commit: `git commit -m "feat(audio): quantise every clip to 16-bit (removes the 24-bit-real vs 16-bit-fake cue)"`

- [ ] **Step 5: Run B**

```bash
uv run python scripts/evaluate.py --manifest data/manifests/hindi_v2.csv --model zigard \
  --head runs/2026-12-01-xlsr-head-v0 --splits val test test_unseen \
  --presets clean g711_mulaw opus_nb --run-name zigard-v0-pp2
```
Expected: ~1 h; provenance `preprocess_version: 2`, `git_dirty: false`. Record per-source EERs in the ledger next to Run A's.

---

### Task 9: Retrain v1, Run C, controls and the before/after table

- [ ] **Step 1: Rebuild the feature cache** (the Task 1 meta makes the old cache stale, so move it aside first)

```bash
rm -rf data/features/xlsr300m
uv run python scripts/cache_features.py --manifest data/manifests/hindi_v2.csv
```
Expected: ~3.5 h; per-preset failure counts printed (expected 0).

- [ ] **Step 2: Train v1** — `uv run python scripts/train_head.py --manifest data/manifests/hindi_v2.csv --run-name xlsr-head-v1`
Expected: `history.csv` with `val_loss`; training runs past epoch 6 or stops on a real val-loss plateau; `config.json` provenance includes the feature store meta.

- [ ] **Step 3: Run C**

```bash
uv run python scripts/evaluate.py --manifest data/manifests/hindi_v2.csv --model zigard \
  --head runs/<date>-xlsr-head-v1 --splits val test test_unseen \
  --presets clean g711_mulaw opus_nb --run-name zigard-v1-pp2
```

- [ ] **Step 4: Duration control on v2**

```bash
uv run python -c "
from zigard.data.manifest import read_manifest; from zigard.eval.controls import duration_only_eer
r = duration_only_eer(read_manifest('data/manifests/hindi_v2.csv')); print(r.to_string(index=False)); r.to_csv('data/manifests/duration_control_v2.csv', index=False)"
```

- [ ] **Step 5: Before/after table**

```bash
uv run python scripts/compare_runs.py --runs runs/<A> runs/<B> runs/<C> --labels v0-pp1 v0-pp2 v1-pp2 --out runs/<date>-v12-before-after
```
Expected: dropped-row counts printed (expected 0); `before_after.csv` and `before_after_wide.csv`.

- [ ] **Step 6: Board** — mark F10 and F12 done in `docs/TASKS.md`; add Antigravity row "A13 results report: before/after table from `runs/<date>-v12-before-after/before_after_wide.csv` (A → B = bit depth; B → C = FLEURS training + 16-bit cache + val-loss stopping, not separated; FLEURS is a seen source for v1) and v1 all-presets numbers from `runs/<date>-xlsr-head-v1/`". Commit.
