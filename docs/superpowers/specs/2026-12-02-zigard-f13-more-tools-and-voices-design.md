# Zigard F13: more cloning tools and more real voices (v2 + v2-commercial): design

Status: draft for approval, 2026-12-02. Builds on the v1 design (`2026-11-30-zigard-voice-clone-detector-design.md`,
sections v1.1 and v1.2) and the predict demo (`2026-12-02-zigard-predict-demo-design.md`).

## Why

The demo check showed v1 flags **12% of 60 s real calls** from unfamiliar voices as "likely cloned", and lets 10–13%
of real clips through only by missing fakes (10–13% false alarms at 95% catch on unseen tools). A bank pilot needs
about 1%. Two causes, both data:

1. **Too few real voices.** Unseen real speakers score higher than the val reals the demo is calibrated on
   (val q99 flags 2.5% of test reals per window, not 1%). Training has two real corpora (Kathbath, FLEURS).
2. **Too few cloning tools.** v1 trains on a handful of tools and learns them, not cloning in general.

And every fake we train on today is **non-commercial** (IndicSynth and MLAAD, both CC BY-NC 4.0), so no model we
have can be sold. The user wants Zigard to become a product for banks and call centres.

## Goals

- **v2** (all data, research and demo): on `test_unseen`, real false alarms at 95% fakes caught go from 10–13%
  (v1) to **≤ 5%**, per phone preset, on `clean`, `g711_mulaw`, `opus_nb`.
- **Demo-level check:** on 60 s real pseudo-calls from test speakers (the F17–F19 check, rebuilt from v3 test reals),
  "likely cloned" goes from 12% (v1) to **≤ 5%**, while unseen-tool fake calls stay ≥ 95% "likely cloned".
- **v2-commercial** (sellable data only): trained with no CC BY-NC data at all. Reported on the same tests. Target:
  no worse than v1 on `test_unseen` (it has fewer tools, so matching v1 sellably is the bar).
- A **leave-one-tool-out** table over v2's training tools, so "it generalises" is measured, not hoped.

## Non-goals

- Fine-tuning XLS-R (F15), stronger noise (F14), Indian English (F16), other languages.
- Changing predict, the demo, the model architecture or the training recipe (only data changes, plus recalibration).
- Publishing or sharing any generated audio. Fakes stay in `data/` (gitignored), used for training and tests only.

## Anti-goals (it fails if any of these are true, even if numbers improve)

- A held-out tool leaks into training (any `test_unseen` system appears in train/val, including through our own
  generation).
- The model learns "IndicVoices = real" or "generated = Kathbath speaker": every new real corpus used in training
  must also be a reference source for fakes.
- v2-commercial contains any non-commercial clip, directly or as a reference voice for a fake.
- Gains come only from FLEURS/IndicVoices reals being easy: results must be broken down by real source (as in F12).

## Approaches considered

- **A. Two models from one data build (chosen, user: "A").** v2 on everything; v2-commercial on sellable sources
  only. Generation and the feature cache are shared; the second head costs minutes. Also tells us what the
  non-commercial data is worth.
- **B. Commercial-only.** Simpler, one model, but loses the comparison and probably accuracy for the demo.
- **C. More non-commercial tools only** (more MLAAD/IndicSynth systems). Quickest accuracy gain, but nothing sellable
  and does not fix the real-voice cause. Rejected.

## Data

Licences checked 2026-12-02 (sources in the conversation; to be copied into `data/SOURCES.md` and
`docs/licences.md` via an Antigravity row).

### New real voices

| Source | Licence | Use | Amount |
|---|---|---|---|
| **IndicVoices** Hindi (`ai4bharat/IndicVoices`, gated) | CC BY 4.0 | train / val / test, split by speaker | ~6,000 clips, ≤ 4 per speaker (~1,500+ speakers), extempore + conversational preferred |
| **Lahaja** (`ai4bharat/Lahaja`, gated) | MIT | **test only, unseen real corpus** (in `test` and `test_unseen`) | all (~12.5 h, multi-accent) |

### New fakes (we generate them, Mac M3, MPS)

| Tool | Kind | Licence | Role | Amount |
|---|---|---|---|---|
| **Chatterbox Multilingual** (`ResembleAI/chatterbox`) | zero-shot cloning TTS | MIT | train / val / test | ~2,000 |
| **Indic Parler-TTS** (`ai4bharat/indic-parler-tts`, gated) | description-conditioned TTS (no cloning) | Apache 2.0 | train / val / test | ~2,000 |
| **OpenVoice V2** (`myshell-ai/OpenVoiceV2`) tone-colour converter | voice conversion (real Hindi utterance → another speaker's timbre) | MIT | train / val / test | ~2,000 |
| **IndicF5** (`ai4bharat/IndicF5`, gated) | zero-shot cloning TTS | MIT | **`test_unseen` only** (it is already a held-out system via MLAAD) | ~1,000 |

Rules for generation:
- **Reference voices and texts come from the same split.** A fake whose reference speaker is a train speaker is a
  train clip; its `speaker` is that reference (target) speaker. For OpenVoice, source utterance and target timbre are
  both from the same split; `speaker` = target.
- **References are drawn from Kathbath and IndicVoices about equally** (and FLEURS where useful), so no real corpus
  is "the one without fakes". Texts: transcripts of *other* clips of the same split (not the reference's own text).
- IndicF5 fakes use **test speakers only** and appear only in `test_unseen`.
- Chatterbox outputs carry Resemble's PerTh watermark. We **keep it** (it is their provenance mark). Risk: the model
  learns the watermark instead of cloning cues; the leave-Chatterbox-out run measures this.
- Fakes are at the tool's native rate, written unchanged; `load_clip` does all preprocessing (as for FLEURS).

### Manifest `hindi_v3.csv`

- Columns unchanged. New `source` values: `indicvoices`, `lahaja`, `zigard_gen`. New `system` values:
  `chatterbox_mtl`, `indic_parler`, `openvoice_v2`, `indicf5_own`.
- **Every `hindi_v2` row keeps its split** (same check as F12): v1/v2 comparisons stay valid.
- Held-out list for `test_unseen` = v1.1's list + `indicf5_own`.
- A code-level table marks sources as commercial or not: commercial = `kathbath`, `fleurs`, `indicvoices`,
  `lahaja`, `zigard_gen`; non-commercial = `indicsynth`, `mlaad`.

## How it works

1. **Fetch** IndicVoices Hindi (partial download: enough shards for the target count) and Lahaja, like
   `fetch_fleurs_hindi.py` (resumable, unsplit part CSV + speaker split mapping).
2. **Generate** with one script per tool (or one script with a `--tool` flag), resumable per clip, writing part CSVs.
   Each tool runs in the background; about 8–10 h of generation in total, mostly unattended.
3. **Build** `hindi_v3.csv` with `build_manifest.py` (new parts, held-out list + `indicf5_own`).
4. **Re-cache** XLS-R features (the manifest hash changes, so the whole cache rebuilds: ~10 h, resumable).
5. **Train** heads, same recipe as v1 (`train_head.py`, val-loss stopping):
   - `xlsr-head-v2` on everything;
   - `xlsr-head-v2c` on commercial sources only (new `--commercial-only` flag that filters the manifest by the source
     table before training);
   - leave-one-tool-out: one v2 head per training tool removed (Chatterbox, Parler, OpenVoice and each existing
     training tool), evaluated on that tool only. Cached features, minutes each.
6. **Evaluate** live (Run D = v2, Run E = v2c) on val, test, test_unseen × `clean`, `g711_mulaw`, `opus_nb`;
   `compare_runs.py` with v1-pp2, v2, v2c (only rows all runs scored, broken down by real source).
7. **Recalibrate** the demo for v2 (`scripts/calibrate.py`), rerun the 60 s pseudo-call check, then switch
   `predict.DEFAULT_RUN` to v2 once the goals are met.

## Timing

Roughly 1.5–2 days wall-clock, mostly unattended: ~2 h of code, ~8–10 h generation, ~10 h re-cache, ~1 h of head
training, ~2–3 h live evaluation. Disk: ~15–20 GB more (335 GB free). RAM: 24 GB is enough for every tool listed.

## Needs from the user (before the build starts)

- Accept the terms on Hugging Face (logged in) for `ai4bharat/IndicVoices`, `ai4bharat/Lahaja`,
  `ai4bharat/IndicF5`, `ai4bharat/indic-parler-tts`.

## Left to the builder

- Exact IndicVoices shards and the per-speaker cap; text selection details; generation hyper-parameters (keep each
  tool's defaults, fixed seeds, record them in the part CSV or a sidecar JSON).
- How OpenVoice gets its Hindi source utterances (any real clip of the same split).
- Whether Lahaja has speaker ids (if not, pin it whole to test like FLEURS).
- Dependency isolation if a tool's packages conflict with the main env (e.g. a separate `uv` project under
  `scripts/gen/` run with `uv run --project`).

## Decisions from the builder check (Claude's calls, 2026-12-02; the user can override)

1. **Indic Parler-TTS speakers:** it has named preset voices, not references. `speaker = indic_parler/<voice>`;
   voices are pinned to train/val/test (~70/15/15 by voice, like MLAAD groups); texts come from the same split.
2. **IndicVoices speakers:** `speaker = indicvoices/<speaker_id>`, split 70/15/15 by speaker with the existing seeded
   speaker splitter. The split map (`data/manifests/speaker_split_indicvoices.json`) is written by the fetch script,
   **before** generation, because each fake takes its reference speaker's split.
3. **The ≤ 5% goal** is FPR@FNR5 on `test_unseen`, per preset, on the rows every compared run scored (so the same
   Kathbath + FLEURS reals and v1's held-out fakes as v1's 10–13%). Added: **Run C′** = v1 evaluated on `hindi_v3`,
   so the new reals (IndicVoices, Lahaja) and `indicf5_own` get v1 numbers too. All tables broken down by real
   source; `fpr_at_val_threshold` reported alongside.
4. **Leave-one-tool-out** (v2 only): tools grouped by underlying model (IndicSynth `xtts_v2` + MLAAD `xtts_v2` are
   one family). Each left-out family is scored on its `test` clips against all `test` reals: EER and FPR@FNR5.
5. **Demo switch:** `predict.DEFAULT_RUN` moves to v2 if v2 is better than v1 on both demo checks (fewer real calls
   "likely cloned", fake calls still ≥ 95% caught), even if ≤ 5% is missed; otherwise v1 stays. Either way reported.
6. **Demo-level fake calls:** ~60 s stitched from `test_unseen` fakes of one system each, every held-out system
   including `indicf5_own`, up to 20 calls per system; real calls rebuilt the same way from v3 test reals.
7. **v2-commercial with a missing tool:** it still trains with ≥ 2 of its 3 tools; its "no worse than v1" target
   becomes report-only, recorded as a ruling.
8. **Fakes per speaker:** references spread across speakers, ≤ 2 fakes per reference speaker per tool. The reference
   clip stays in the manifest as a real clip (as with IndicSynth/Kathbath).

## Risks

- A tool will not install or run on MPS → fall back to CPU (slower) or drop it, recorded as a ruling. Two working
  training tools plus IndicF5 is the minimum to proceed.
- IndicVoices download size: fetch shard by shard, stop at the target count.
- The ≤ 5% goal may not be reached by data alone; if so, report the gap honestly and propose F15 (fine-tuning).
