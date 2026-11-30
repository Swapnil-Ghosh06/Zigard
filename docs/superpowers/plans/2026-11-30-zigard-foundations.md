# Zigard Foundations Implementation Plan (weeks 1–2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the tested groundwork every later experiment depends on: project setup, clip loading, the phone-channel simulator, anti-spoofing metrics, leak-free data splits, a PyTorch dataset, and the evaluation harness. Then plug in the first real dataset.

**Architecture:** A `src/zigard` Python package with small modules (`data`, `channel`, `eval`). A CSV manifest is the single contract between data, training and evaluation. Models come in the next plan (weeks 3–4), once the real data has been inspected.

**Tech Stack:** Python 3.12, uv, PyTorch (MPS), torchaudio, soundfile, numpy, pandas, scikit-learn (ROC), Hugging Face `datasets`, ffmpeg (subprocess), pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-zigard-voice-clone-detector-design.md`

## Global Constraints

- Python 3.12 via `uv`; run everything as `uv run ...`.
- Model input: **mono, 16 kHz, float32 in [-1, 1]**, at most **10 s**; anything shorter than **1 s** is rejected.
- Label convention: **1 = fake/cloned, 0 = real**. Scores: **higher = more likely fake**.
- Manifest columns (exact): `path,label,speaker,language,system,split,source`. `system` = `"bonafide"` for real clips, otherwise the cloning-system name.
- Phone presets (exact names): `clean`, `g711_mulaw`, `g711_alaw`, `opus_nb`, `g722`, `g711_mulaw_noisy`.
- `data/` and `runs/` are gitignored; never commit audio.
- No self-recorded audio; public datasets only. Record each source's licence in `data/SOURCES.md`.
- Claude Code owns `src/`, `tests/`, `configs/`, `scripts/`, `docs/superpowers/`. Antigravity owns `notebooks/`, `demo/`, other `docs/`.

## Review Focus

1. **Real-world file formats** (stereo, 44.1/48 kHz, MP3/FLAC): should load as mono 16 kHz, not crash. Test in Task 2.
2. **Silent or near-silent clips:** normalisation must not divide by zero or produce NaN. Test in Task 2.
3. **ffmpeg missing or failing on a clip:** clear error naming the preset and file, not a silent empty array. Test in Task 3.
4. **Speaker leakage across splits:** a split helper must make it impossible for a speaker to be in train and test. Test in Task 5.
5. **Held-out cloner leaking into training:** the held-out system must appear only in `test_unseen`. Test in Task 5.

---

### Task 1: Project setup and shared agent rules

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/zigard/__init__.py`, `tests/test_smoke.py`
- Create: `AGENTS.md` (rules for both Claude Code and Antigravity), `CLAUDE.md` (one line: `@AGENTS.md`), `docs/TASKS.md` (task board: Task | Owner | Status), `data/SOURCES.md` template (kept out of git; template copied to `docs/data-sources-template.md`)

**Interfaces:**
- Produces: importable package `zigard` with `__version__ = "0.1.0"`.

- [ ] **Step 1:** `uv init --package --name zigard --python 3.12`, then `uv add torch torchaudio soundfile numpy pandas scikit-learn datasets` and `uv add --dev pytest`.
- [ ] **Step 2: Failing test** `tests/test_smoke.py::test_version` asserting `zigard.__version__ == "0.1.0"`.
- [ ] **Step 3:** Set the version; add `.gitignore` covering `data/`, `runs/`, `.venv/`, `__pycache__/`, `*.wav`, `*.flac`, `*.mp3`, `.DS_Store`.
- [ ] **Step 4:** Write `AGENTS.md`: project one-liner, the Global Constraints above, folder ownership, "run `uv run pytest` before committing", "small commits, one task per commit".
- [ ] **Step 5:** `uv run pytest -q` → 1 passed. Also `uv run python -c "import torch; print(torch.backends.mps.is_available())"` → `True`.
- [ ] **Step 6: Commit** `chore: project setup and shared agent rules`.

### Task 2: Clip loading and normalisation

**Files:** Create `src/zigard/data/audio.py`, `tests/data/test_audio.py`

**Interfaces:**
- Produces: `load_clip(path: str | Path, target_sr: int = 16000, max_seconds: float = 10.0, min_seconds: float = 1.0) -> np.ndarray` (1-D float32 at 16 kHz, peak-normalised to 0.95; raises `ClipTooShortError` below `min_seconds`).
- Produces: `normalize(wav: np.ndarray) -> np.ndarray` (silent input returns zeros, never NaN).

- [ ] **Step 1: Failing tests** (generate fixtures in `tmp_path` with soundfile):
  - `test_stereo_48k_becomes_mono_16k`: 2 s stereo 48 kHz sine → `out.ndim == 1`, `len(out) == 32000`.
  - `test_truncates_to_max_seconds`: 15 s input → `len(out) == 160000`.
  - `test_rejects_short_clip`: 0.5 s → raises `ClipTooShortError`.
  - `test_peak_normalised`: `np.isclose(np.abs(out).max(), 0.95, atol=1e-3)`.
  - `test_silent_clip_no_nan`: all-zeros 2 s → `not np.isnan(out).any()` and `out.max() == 0`.
  - `test_mp3_loads`: write a WAV, convert to MP3 with ffmpeg in the test, load → 1-D, 16 kHz length ±1%.
- [ ] **Step 2:** `uv run pytest tests/data/test_audio.py -v` → FAIL (module missing).
- [ ] **Step 3:** Implement with `torchaudio.load` (falls back to an ffmpeg decode for formats it can't read) + `torchaudio.functional.resample`; average channels for mono.
- [ ] **Step 4:** Tests → PASS.
- [ ] **Step 5: Commit** `feat(data): clip loading and normalisation`.

### Task 3: Phone-channel simulator

**Files:** Create `src/zigard/channel/simulator.py`, `tests/channel/test_simulator.py`

**Interfaces:**
- Consumes: 16 kHz float32 arrays from Task 2.
- Produces: `PRESETS: dict[str, ChannelPreset]` with the six exact names from Global Constraints; `ChannelPreset(codec: str | None, sample_rate: int, bitrate: str | None, snr_db: float | None)`.
- Produces: `apply_channel(wav: np.ndarray, preset: str, rng: np.random.Generator | None = None) -> np.ndarray` (returns 16 kHz float32, same length ±1 % as input).
- Produces: `random_channel(wav: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]` (picks a preset uniformly, returns the name used).
- Produces: `ChannelError(Exception)` carrying preset name and ffmpeg stderr.

Preset values: `g711_mulaw` = pcm_mulaw @ 8 kHz; `g711_alaw` = pcm_alaw @ 8 kHz; `opus_nb` = libopus @ 8 kHz, `12k` bitrate; `g722` = g722 @ 16 kHz; `g711_mulaw_noisy` = g711_mulaw + white noise at 15 dB SNR; `clean` = passthrough. 8 kHz presets resample back to 16 kHz after decoding.

- [ ] **Step 1: Failing tests:**
  - `test_all_presets_exist`: `set(PRESETS) == {"clean","g711_mulaw","g711_alaw","opus_nb","g722","g711_mulaw_noisy"}`.
  - `test_clean_is_identity`: `np.allclose(apply_channel(w,"clean"), w)`.
  - `test_length_preserved[preset]` (parametrised over all presets): `abs(len(out)-len(w)) <= 0.01*len(w)`.
  - `test_narrowband_removes_high_freq`: 6 kHz sine through `g711_mulaw` → energy at 6 kHz falls by ≥ 20 dB.
  - `test_noisy_is_seeded`: same `rng` seed → identical output; different seeds → different.
  - `test_unknown_preset_raises`: `KeyError` for `"amr"`.
  - `test_ffmpeg_failure_raises_channel_error`: monkeypatch the ffmpeg binary path to a missing file → `ChannelError` whose message contains the preset name.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement with `subprocess.run(["ffmpeg", ...])` piping raw float32 in and out (encode to the codec in a temp file, then decode). Keep the ffmpeg path in a module-level `FFMPEG = "ffmpeg"` so tests can patch it.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat(channel): phone-channel simulator presets`.

### Task 4: Anti-spoofing metrics

**Files:** Create `src/zigard/eval/metrics.py`, `tests/eval/test_metrics.py`

**Interfaces:**
- Produces: `compute_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]` → `(eer, threshold)`.
- Produces: `fpr_at_fnr(scores: np.ndarray, labels: np.ndarray, target_fnr: float = 0.05) -> float` (false alarms on real clips when at most 5 % of fakes are missed).

- [ ] **Step 1: Failing tests:**
  - `test_perfect_separation`: fakes scored 0.9, reals 0.1 → `eer == 0.0`.
  - `test_inverted_scores`: swap → `eer == 1.0` (± 1e-6).
  - `test_random_scores_near_half`: 20 000 uniform-random scores, random labels, seed 0 → `abs(eer-0.5) < 0.02`.
  - `test_fpr_at_fnr_perfect`: perfect separation → `0.0`.
  - `test_single_class_raises`: all labels 1 → `ValueError`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement from `sklearn.metrics.roc_curve`; EER at the point where `|fnr - fpr|` is smallest, reported as their mean.
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat(eval): EER and FPR@FNR metrics`.

### Task 5: Manifest and leak-free splits

**Files:** Create `src/zigard/data/manifest.py`, `tests/data/test_manifest.py`

**Interfaces:**
- Produces: `MANIFEST_COLUMNS = ["path","label","speaker","language","system","split","source"]`.
- Produces: `read_manifest(path) -> pd.DataFrame` (validates columns, label ∈ {0,1}, `system == "bonafide"` iff label 0).
- Produces: `assign_splits(df, heldout_systems: list[str], val_frac=0.1, test_frac=0.2, seed=0) -> pd.DataFrame` writing `split ∈ {"train","val","test","test_unseen"}`.
- Produces: `check_no_leaks(df) -> None` (raises `LeakError`).

Split rule: split **speakers** (not clips) into train/val/test. Fake clips from `heldout_systems` go only to `test_unseen`, along with the test speakers' real clips (duplicated rows are fine; `test_unseen` is a separate evaluation set).

- [ ] **Step 1: Failing tests** on a synthetic 40-speaker, 3-system DataFrame:
  - `test_no_speaker_in_two_splits`: for train/val/test, the speaker sets are pairwise disjoint.
  - `test_heldout_system_only_in_unseen`: `df[df.system=="sysC"].split.unique() == ["test_unseen"]`.
  - `test_unseen_has_real_clips`: `test_unseen` contains label 0 rows.
  - `test_check_no_leaks_catches_speaker_leak`: manually move one train row's speaker into test → `LeakError`.
  - `test_read_manifest_rejects_bad_label`: label 2 → `ValueError`.
  - `test_split_is_deterministic`: same seed → identical `split` column.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5: Commit** `feat(data): manifest schema and leak-free splits`.

### Task 6: PyTorch dataset

**Files:** Create `src/zigard/data/dataset.py`, `tests/data/test_dataset.py`

**Interfaces:**
- Consumes: `load_clip` (Task 2), `apply_channel` / `random_channel` (Task 3), manifest (Task 5).
- Produces: `ClipDataset(manifest: pd.DataFrame, split: str, channel: str = "random", clip_seconds: float = 4.0, seed: int = 0)`; `__getitem__ -> dict(wav: torch.FloatTensor[clip_seconds*16000], label: int, preset: str, idx: int)`. Clips are random-cropped (train) or centre-cropped (others), and zero-padded if short. `channel` is `"random"` or one preset name.

- [ ] **Step 1: Failing tests** using 6 tiny WAVs written to `tmp_path`:
  - `test_fixed_length_output`: every `item["wav"].shape == (64000,)`.
  - `test_filters_by_split`: `len(ClipDataset(df,"val")) == (df.split=="val").sum()`.
  - `test_fixed_preset_reported`: `channel="g711_mulaw"` → `item["preset"] == "g711_mulaw"`.
  - `test_eval_split_deterministic`: two reads of the same `idx` in `"test"` are equal.
  - `test_works_with_dataloader`: `DataLoader(ds, batch_size=2)` batch `wav.shape == (2, 64000)`.
- [ ] **Steps 2–4:** fail → implement → pass.
- [ ] **Step 5: Commit** `feat(data): ClipDataset with channel simulation`.

### Task 7: Evaluation harness

**Files:** Create `src/zigard/eval/harness.py`, `scripts/evaluate.py`, `tests/eval/test_harness.py`

**Interfaces:**
- Consumes: `ClipDataset`, `compute_eer`, `fpr_at_fnr`.
- Produces: `evaluate(score_fn: Callable[[torch.Tensor], torch.Tensor], manifest: pd.DataFrame, presets: list[str], splits=("test","test_unseen"), batch_size=16) -> pd.DataFrame` with columns `split, preset, language, n_real, n_fake, eer, fpr_at_fnr5`. One row per split × preset × language, plus `language == "all"` rows.
- Produces: `save_run(run_dir: Path, results: pd.DataFrame, config: dict) -> None` writing `metrics.csv` and `config.json`.

- [ ] **Step 1: Failing tests:**
  - `test_oracle_scorer_gets_zero_eer`: a `score_fn` that returns the true label (pass labels via a lookup on `idx`) → all `eer == 0`.
  - `test_rows_cover_grid`: 2 presets × 2 splits × (languages + "all") rows.
  - `test_save_run_writes_files`: both files exist; `config.json` round-trips.
- [ ] **Steps 2–4:** fail → implement → pass. `scripts/evaluate.py` is a thin CLI (`--manifest --presets --run-name`) using a constant-score dummy model until the models plan lands.
- [ ] **Step 5: Commit** `feat(eval): evaluation harness and run saving`.

### Task 8: First real dataset into the manifest (IndicSynth, Hindi)

Needs from the owner first: a Hugging Face account, `hf auth login`, and the dataset's access terms accepted on its page.

**Files:** Create `scripts/fetch_indicsynth.py`, `tests/data/test_fetch_indicsynth.py`; append to `data/SOURCES.md`.

**Interfaces:**
- Consumes: `MANIFEST_COLUMNS`, `assign_splits`, `check_no_leaks`.
- Produces: `data/raw/indicsynth/hi/*.wav` and `data/manifests/indicsynth_hi.csv` passing `read_manifest` and `check_no_leaks`.
- Produces: `rows_from_record(record: dict, audio_path: str) -> dict` (maps one dataset record to a manifest row).

- [ ] **Step 1:** Inspect the dataset card and a few records with streaming (`load_dataset(..., streaming=True)`) to find its speaker, language, system and label fields. Record the field mapping and licence (CC BY-NC 4.0) in `data/SOURCES.md`.
- [ ] **Step 2: Failing test** `test_rows_from_record` built from one real record's field names (copied from Step 1): asserts label, system and speaker map correctly and `system == "bonafide"` for real clips.
- [ ] **Step 3:** Implement `rows_from_record` and the download loop (Hindi only; `--limit` flag, default 5 000 clips). Hold out at least one cloning system for `test_unseen`; pick it from the systems found in Step 1 and record it in `SOURCES.md`.
- [ ] **Step 4:** Run the test → PASS. Then `uv run python scripts/fetch_indicsynth.py --limit 200` → manifest written, `check_no_leaks` passes, printed per-split/label counts.
- [ ] **Step 5:** `uv run python scripts/evaluate.py --manifest data/manifests/indicsynth_hi.csv --presets clean g711_mulaw --run-name dummy-baseline` → `runs/*-dummy-baseline/metrics.csv` with EER ≈ 0.5 (constant scorer).
- [ ] **Step 6: Commit** `feat(data): IndicSynth Hindi manifest` (scripts and tests only; no audio).

---

**Next plan (weeks 3–4):** reproduce the AASIST baseline on ASVspoof 2019 LA, then fine-tune the XLS-R/wav2vec2 + head model, using this harness for every number.

**Antigravity side tasks for weeks 1–2** (listed on `docs/TASKS.md`; they don't block the above):
- `notebooks/01_explore_indicsynth.ipynb`: clip duration, speaker and system counts, spectrograms of real vs. fake.
- `notebooks/02_channel_listening.ipynb`: play each channel preset on the same clip (after Task 3 lands).
- `docs/licences.md`: confirm the licence of Svarah, MLAAD, HAV-DF and ASVspoof 2019 LA from their official pages.
