# Zigard: MLAAD + First Models Implementation Plan (weeks 3–4)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put MLAAD Hindi into the manifest. Then produce the first real numbers: the published AASIST detector evaluated zero-shot, and Zigard v0 (frozen XLS-R features + a trained head), both scored per split × phone preset.

**Architecture:** Dataset fetchers write unsplit **part** CSVs. One builder merges them and assigns splits from a saved speaker split. Models implement one interface, `Detector.forward(wav[B,T]) -> fake_logit[B]`. For the SSL model, encoder features are cached once per clip × preset, so the head trains in minutes on the Mac. Evaluation goes through one shared `summarize()`, whether scores come from raw audio or cached features.

**Tech Stack:** existing stack + `transformers` (XLS-R), vendored AASIST model code (MIT), PyTorch MPS.

**Spec:** `docs/superpowers/specs/2026-11-30-zigard-voice-clone-detector-design.md` (incl. "v1.1 changes")

## Global Constraints

- All foundations-plan constraints still hold: 16 kHz mono float32, label 1 = fake, higher score = more fake, exact manifest columns, exact preset names, never commit audio, data/runs/weights gitignored.
- Held-out systems (exact): `freevc24`, `mlaad/IndicF5`, `mlaad/VoxCPM2`, `mlaad/Voxtral`, `mlaad/tts_models_multilingual_multi-dataset_bark`.
- Training systems (exact): `xtts_v2`, `mlaad/tts_models_multilingual_multi-dataset_xtts_v2`, `mlaad/Indri-TTS-0.1`, `mlaad/OmniVoice`, `mlaad/Ringg Squirrel TTS v1.0`, `mlaad/Veena`.
- MLAAD system names are `mlaad/<folder name>`; MLAAD speakers are `mlaad/<folder name>/g<k>` with k = `crc32(original_file) % 10`.
- Encoder: `facebook/wav2vec2-xls-r-300m`, frozen, `eval()`, run on MPS when available.
- Models never see labels: every model is scored through `detector_score_fn`, which passes only `batch["wav"]`.
- AASIST's output class 1 is **bona fide**, so Zigard's fake logit = `out[:, 0] - out[:, 1]`.
- Model weights live in `data/weights/` (gitignored), never in git.

## Review Focus

1. **Score direction for AASIST:** a sign error makes the baseline look worse than chance and the comparison meaningless. Pinned in Task 3 by `test_fake_logit_is_class0_minus_class1`, plus the EER > 0.6 sanity check in Step 6.
2. **Train/eval feature mismatch:** the head trains on cached features but could be served raw audio at demo time. The cached-features path and the raw-audio path must give the same score for the same clip and preset. Pinned in Task 5.
3. **A cache that goes stale silently:** features cached from an older manifest or different preprocessing. The cache stores the manifest hash + encoder name and refuses to load on mismatch. Pinned in Task 4.
4. **A system name typo in `--heldout` / training lists:** the builder must reject names not present in the parts (already enforced by `assign_splits`). Pinned in Task 1 via the CLI.
5. **Out-of-memory on the 24 GB Mac** during feature extraction: batch size defaults to 8 and is configurable. Extraction is resumable per (split, preset) file.

---

### Task 1: Parts + builder (refactor fetch to unsplit parts; merge with saved speaker split)

**Files:**
- Modify: `scripts/fetch_hindi.py` (write `data/manifests/parts/hindi_indicsynth_kathbath.csv` with empty `split`, and `data/manifests/speaker_split_hi.json` (= `mapping`); stop writing `hindi_v1.csv`)
- Create: `src/zigard/data/build.py`, `scripts/build_manifest.py`, `tests/data/test_build.py`
- Modify: `pyproject.toml` (`uv add transformers pyarrow huggingface_hub`, `uv add --dev scipy`; closes deferred M9)

**Interfaces:**
- Consumes: `split_speakers`, `assign_splits(..., speaker_split=)`, `check_no_leaks(df, heldout)`.
- Produces: `build_manifest(parts: list[pd.DataFrame], heldout: list[str], fixed_split: dict[str, str], seed: int = 0) -> pd.DataFrame`. Speakers in `fixed_split` keep their split. Every other speaker is split with `split_speakers` **within its own `source`**, so each MLAAD system's groups spread over train/val/test.
- Produces CLI: `scripts/build_manifest.py --parts P1 P2 ... --speaker-split F --heldout ... --out data/manifests/hindi_v1.csv`.

- [ ] **Step 1: Failing tests** (`tests/data/test_build.py`, toy parts built in-test):
  - `test_fixed_speakers_keep_split`: a `hi-*` speaker given `"val"` in `fixed_split` ends up only in `val`.
  - `test_mlaad_groups_spread_over_splits`: 10 groups × 2 seen MLAAD systems → each system appears in train, val and test.
  - `test_heldout_mlaad_only_unseen`: rows of `mlaad/IndicF5` appear only in `test_unseen`.
  - `test_build_rejects_unknown_heldout`: `heldout=["mlaad/indicf5"]` (wrong case) → `ValueError`.
  - `test_build_passes_leak_check`: output passes `check_no_leaks(df, heldout)`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS; full suite green.
- [ ] **Step 5: Commit** `feat(data): manifest parts + builder with saved speaker split`.

### Task 2: MLAAD Hindi fetch

Needs from the owner first: accept MLAAD's terms at https://huggingface.co/datasets/mueller91/MLAAD.

**Files:** Modify `src/zigard/data/sources.py`; create `scripts/fetch_mlaad_hindi.py`; extend `tests/data/test_sources.py`; append to `data/SOURCES.md`.

**Interfaces:**
- Produces: `mlaad_row(meta: dict, audio_path: str, system_folder: str, lang: str = "hi") -> dict`. label 1, system `mlaad/<folder>`, speaker `mlaad/<folder>/g<crc32(meta["original_file"]) % 10>`, source `mlaad`.
- Produces: `data/raw/mlaad/hi/<folder>/*.wav` (via `huggingface_hub.snapshot_download(allow_patterns=["fake/hi/<folder>/*"])`) and `data/manifests/parts/hindi_mlaad.csv` (unsplit; unloadable clips dropped with `drop_unloadable`).

- [ ] **Step 1:** Download one `meta.csv` and read its real column names (expected `path|original_file|...`). If `original_file` is absent, use the column that identifies the source text. Record this as a ruling.
- [ ] **Step 2: Failing tests:** `test_mlaad_row_fields` (label/system/speaker/source exact values); `test_mlaad_group_is_stable` (same `original_file` → same group across calls); `test_mlaad_groups_cover_0_to_9` over 1,000 synthetic file names.
- [ ] **Step 3:** Run → FAIL. **Step 4:** Implement `mlaad_row` + script (`--systems` default = all 9 folders, `--per-system` default 1000). **Step 5:** Run → PASS.
- [ ] **Step 6:** Run the script for all 9 systems. Expected: about 9,000 rows, and the audit shows the native sample rate per system.
- [ ] **Step 7:** `uv run python scripts/build_manifest.py --parts data/manifests/parts/*.csv --speaker-split data/manifests/speaker_split_hi.json --heldout freevc24 mlaad/IndicF5 mlaad/VoxCPM2 mlaad/Voxtral mlaad/tts_models_multilingual_multi-dataset_bark --out data/manifests/hindi_v1.csv`. Expected: a printed split × system table, and `check_no_leaks` passes. *(Needs the Kathbath part. If it's still blocked, stop here and ledger it; Tasks 3–5 proceed on unit tests and fakes-only smoke runs.)*
- [ ] **Step 8: Commit** `feat(data): MLAAD Hindi fetch`.

### Task 3: Detector interface + AASIST baseline

**Files:** Create `src/zigard/models/__init__.py`, `src/zigard/models/base.py`, `src/zigard/models/aasist.py` (vendored from clovaai/aasist `models/AASIST.py`, MIT header kept), `scripts/download_weights.py`, `tests/models/test_aasist.py`. Modify `scripts/evaluate.py` (add `--model aasist`).

**Interfaces:**
- Produces: `class Detector(nn.Module)`: `forward(wav: Tensor[B, T]) -> Tensor[B]` (fake logit).
- Produces: `detector_score_fn(model: Detector, device: str) -> ScoreFn` (moves only `batch["wav"]` to device; `model.eval()`; no grad).
- Produces: `AASISTDetector(weights: Path | None)` with the published config (`first_conv 128`, `filts [70,[1,32],[32,32],[32,64],[64,64]]`, `gat_dims [64,32]`, `pool_ratios [0.5,0.7,0.5,0.5]`, `temperatures [2.0,2.0,100.0,100.0]`); fake logit = `out[:,0] - out[:,1]`.
- Produces: `scripts/download_weights.py aasist` → `data/weights/AASIST.pth` (from the clovaai GitHub raw URL; print its sha256).

- [ ] **Step 1:** Fetch `models/AASIST.py` into the scratchpad and read all of it before vendoring (downloaded code). Copy it with its licence header, unchanged except for imports.
- [ ] **Step 2: Failing tests:**
  - `test_output_shape`: random-init `AASISTDetector(None)` on `torch.randn(2, 64000)` → shape `(2,)`.
  - `test_score_fn_hides_labels`: a stub Detector that records `forward`'s args; calling `detector_score_fn(stub, "cpu")` on a batch dict → stub saw exactly one tensor, never `label`.
  - `test_published_weights_load_strict` (skipped if the weights file is absent): `load_state_dict(strict=True)` succeeds.
  - `test_fake_logit_is_class0_minus_class1`: for the same input, the wrapper's logit equals `out[:,0] - out[:,1]` of the raw vendored model.
- [ ] **Step 3:** Run → FAIL. **Step 4:** Implement. **Step 5:** Run → PASS (with weights downloaded: all 4).
- [ ] **Step 6:** Smoke run: `uv run python scripts/evaluate.py --manifest data/manifests/hindi_v1.csv --model aasist --presets clean g711_mulaw opus_nb --run-name aasist-zeroshot`. Expected: `runs/*-aasist-zeroshot/metrics.csv` with finite EERs. If `clean` EER is above 0.6, the sign is probably flipped: re-check the class order before going on.
- [ ] **Step 7: Commit** `feat(models): detector interface and AASIST baseline`.

### Task 4: XLS-R feature cache

**Files:** Create `src/zigard/models/ssl.py`, `src/zigard/features/cache.py`, `scripts/cache_features.py`, `tests/features/test_cache.py`.

**Interfaces:**
- Produces: `SSLEncoder(name: str = "facebook/wav2vec2-xls-r-300m", device: str | None = None)`; `encode(wav: Tensor[B,T]) -> Tensor[B, L, 2*D]` (for each hidden state incl. the CNN output: concat of time-mean and time-std; L = 25, D = 1024 for XLS-R 300M). Always `eval()` + `no_grad`.
- Produces: `FeatureStore(root: Path)`: `write(split, preset, feats: np.ndarray[N, L, 2D] float16, idx: np.ndarray[N])`, `read(split, preset) -> (feats, idx)`, `has(split, preset) -> bool`. Plus `meta.json` = `{encoder, manifest_sha256, clip_seconds}`. `FeatureStore.open(root, encoder, manifest_path)` raises `StaleCacheError` if the stored meta doesn't match.
- Produces CLI: `scripts/cache_features.py --manifest M --splits train val test test_unseen --presets <all 6> --batch-size 8` writes `data/features/xlsr300m/<split>/<preset>.npz`. It skips (split, preset) pairs already present (resumable) and prints clips/s.
- Rows come from `ClipDataset(manifest, split, channel=preset)` (centre crop on every split, fixed per (seed, idx)). Ruling to record: train features use one crop per clip; augmentation diversity = 6 presets.

- [ ] **Step 1: Failing tests** (use a tiny randomly initialised `Wav2Vec2Model` from a small `Wav2Vec2Config`, so tests need no download): `test_encode_shape` (`(B, n_layers+1, 2*hidden)`); `test_encode_deterministic`; `test_store_roundtrip` (float16, idx order kept); `test_store_rejects_stale_manifest` (different manifest hash → `StaleCacheError`); `test_store_has`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement (`SSLEncoder` accepts an injected model for tests). **Step 4:** Run → PASS.
- [ ] **Step 5:** Real run on the manifest. Expected: all (split, preset) files written; report clips/s and total minutes in the ledger.
- [ ] **Step 6: Commit** `feat(features): XLS-R feature cache`.

### Task 5: Head model, training, and scoring from features

**Files:** Create `src/zigard/models/head.py`, `src/zigard/train/train_head.py`, `scripts/train_head.py`, `tests/models/test_head.py`, `tests/train/test_train_head.py`. Modify `src/zigard/eval/harness.py` (extract `summarize`; add `evaluate_features`), `src/zigard/eval/metrics.py` (finite threshold; closes deferred M10).

**Interfaces:**
- Produces: `LayerWeightedHead(n_layers: int = 25, feat_dim: int = 2048, hidden: int = 256, dropout: float = 0.2)`: softmax-weighted sum over layers → MLP → fake logit `[B]`.
- Produces: `XLSRDetector(Detector)` = `SSLEncoder` + head; `forward(wav)` gives the same score as head-on-cached-features for the same clip and preset (Review Focus 2).
- Produces: `train_head(store: FeatureStore, cfg: HeadConfig) -> tuple[LayerWeightedHead, pd.DataFrame]`. `HeadConfig(epochs=30, lr=1e-3, batch_size=64, weight_decay=1e-4, patience=5, seed=0)`. Each epoch samples a random preset per train clip (seeded by `seed`, epoch). BCEWithLogits with class weights for imbalance. Early stopping on val EER (val features: `clean` + `g711_mulaw` averaged). History columns: `epoch, train_loss, val_eer`.
- Produces: `summarize(frame: pd.DataFrame) -> pd.DataFrame` (the columns `split, preset, language, label, score` → the existing `RESULT_COLUMNS` table). `evaluate()` is refactored to call it. `evaluate_features(head, store, manifest, presets, splits) -> pd.DataFrame`.
- Produces CLI: `scripts/train_head.py --features data/features/xlsr300m --manifest M --run-name xlsr-head-v0` → `runs/<date>-<name>/{head.pt, history.csv, config.json, metrics.csv}`.

- [ ] **Step 1: Failing tests:**
  - `test_head_output_shape`; `test_layer_weights_sum_to_one`.
  - `test_train_head_separable`: synthetic store where fakes have +1 in layer 5 → val EER < 0.05 within 10 epochs.
  - `test_train_head_reproducible`: same seed → identical history.
  - `test_summarize_matches_evaluate`: on the existing harness fixture, `summarize` of the oracle frame equals `evaluate`'s table.
  - `test_detector_matches_cached_head`: tiny random encoder + head; `XLSRDetector.forward(wav)` equals `head(encoder.encode(wav))` to 1e-5.
  - `test_eer_threshold_finite`: constant scorer → finite threshold.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS; full suite green.
- [ ] **Step 5:** Real run: `uv run python scripts/train_head.py --features data/features/xlsr300m --manifest data/manifests/hindi_v1.csv --run-name xlsr-head-v0`. Expected: `metrics.csv` for test + test_unseen × 6 presets, and a training curve in `history.csv`.
- [ ] **Step 6: Commit** `feat(models): XLS-R head training and feature-based evaluation`.

---

**Antigravity side tasks** (go on `docs/TASKS.md`):
- A5: `notebooks/03_first_results.ipynb`: read both runs' `metrics.csv`, plot EER per preset (seen vs unseen, AASIST vs Zigard v0), and plot the head's learned layer weights.
- A6: `docs/results/first-results.md`: a 1-page write-up of those numbers, including the known source-confound limitation from spec v1.1.

**Next plan (weeks 5–6):** fine-tune the top encoder layers, distil to a small model, export to CoreML, and build the demo.
