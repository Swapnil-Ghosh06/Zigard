# Larger Model & Follow-Up Rounds (`F43`–`F48`)

**Status:** Research preview only. **None of `F43`–`F48` has been published.** The current public licence-clean release remains **Zigard 2.2 Open** (`v2c2`, pre-release `v0.3.0`). **Zigard 2.2 Open Large** (`v2c2l`, `F47`) is an **unpublished release candidate** waiting for the author's approval.  
**Sources for every number below:** `docs/TASKS.md` rows `F43`–`F48` and the plan files they name:
- `docs/superpowers/plans/2026-12-22-zigard-next-steps.md` (`F43`)
- `docs/superpowers/plans/2026-12-25-zigard-f44-copies.md` (`F44`)
- `docs/superpowers/plans/2026-12-25-zigard-f45-final-exam.md` (`F45`)
- `docs/superpowers/plans/2026-12-25-zigard-f46-large.md` (`F46`)
- `docs/superpowers/plans/2026-12-25-zigard-f48-mistakes.md` (`F48`)
- `docs/TASKS.md` row `F47` (no separate plan file)

**Related reports:** [faster-better.md](faster-better.md) · [one-class.md](one-class.md) · **Model card:** [model-card.md](../model-card.md) · **Per-tool notebook (`F46` vs. `F48`):** [07_f48_per_tool.ipynb](../../notebooks/07_f48_per_tool.ipynb)

---

## Plain-English Summary

All results here are from a **research preview**; no claims are made beyond the reported numbers. Test sets include non-commercial datasets (`IndicSynth`, `MLAAD`), so these are **research results only**, not commercial claims.

- **`F43` — Longer/later SWA windows (`300M`, no arm passes):** Four 9-seed SWA variants (plus a free `swa` + `half-swa` average) were all worse than Zigard 2.2 Open on all three `test` conditions (all `test` CIs crossed `0`). **Zigard 2.2 Open stays.**
- **Correction on `test` naming (2026-12-22):** Calling `test` "seen tools" is wrong for the Open models. They train on `4` of the `9` tool families in `test` (`577` of `1,632` fakes: OpenVoice, Indic Parler, Kokoro, Chatterbox); the other `1,055` fakes (XTTS v2, Voxtral, Indri, Veena, Ringg) are new to them too.
- **`F44` — Machine-touched copies (`300M`, no arm passes):** Adding real clips passed through codecs/vocoders as fake training examples (plus a sham copy labelled real) was judged on a new `practice` exam of the `5` non-commercial tools Open models never train on. Neither `copies`, `codecs`, nor `vocoders` passed (`copies` and `vocoders` were clearly worse; `codecs` crossed `0` on every CI with `5` of `9` seeds better). **Zigard 2.2 Open stays.**
- **`F46` — Larger second model (`XLS-R 1B` + SWA, 9 seeds; passes its checks, not released):** Frozen `facebook/wav2vec2-xls-r-1b` (`Apache-2.0`) under Zigard 2.2 Open's recipe with SWA (`epochs 8-19`, `9` seeds z-averaged) passed the pre-set rules on `test_unseen`, `test`, and `practice` as a slower post-call model (2.2 Open stays the fast live-call model).
- **`F45` — One-time final exam (`5` unused tools; larger model passes, not released):** On `993` Hindi fakes from `5` cloning tools appearing nowhere in the project (against the `6,395` old `test_unseen` reals), the `F46` larger model beat Zigard 2.2 Open across all three conditions with every CI below `0`. `MOSS-TTS` was the weak spot for both models. This exam is now used and cannot decide another release as if new.
- **`F47` — Packed release candidate `Zigard 2.2 Open Large` (`v2c2l`, not published):** Packed `F46`'s nine heads into one calibrated `EnsembleHead` (`32`-bit weights), checked from audio on Kaggle (`40` WAV files), and prepared a candidate zip and notes for `v0.4.0` in `build/release/`. **Waits for the author's OK; not published.**
- **`F48` — Learning from the larger model's mistakes (`Libra TTS` + `Audio8`, passes `practice` and main tests):** Retraining `F46`'s recipe with `500` `Libra TTS` clips (`500` kept) and `500` `Audio8` clips (`496` kept) passed `practice`, `test`, and `test_unseen` rules, driven mainly by `Voxtral` and `VoxCPM2`. `IndicF5` got worse, along with small rises for `FreeVC` and most tools already near `0`. Because the gain concentrates on the two tools pointed out by the mistakes list, it is not evidence for new tools in general; `F47` remains the candidate pending a fresh exam.

---

## 1. Correction: What `test` Measures for the Open Models

*Source:* `docs/superpowers/plans/2026-12-22-zigard-next-steps.md` (Correction, 2026-12-22)

For the Open models, calling `test` "seen tools" is inaccurate:
- **Tools they trained on (`577` of `1,632` fakes, `4` of `9` families):** OpenVoice, Indic Parler, Kokoro, Chatterbox.
- **Tools they never trained on (`1,055` of `1,632` fakes, `5` of `9` families):** XTTS v2, Voxtral, Indri, Veena, Ringg.

EER % on `test` (`clean / g711_mulaw / opus_nb`):

| Fakes in `test` | Zigard 2.2 Open | `F42` `swa`, 9 seeds | `F42` `half-swa`, 9 seeds |
|---|---|---|---|
| Tools trained on (`577`) | `0.04 / 0.13 / 0.32` | `0.00 / 0.02 / 0.18` | `0.00 / 0.00 / 0.13` |
| Tools never trained on (`1,055`) | `4.55 / 6.73 / 6.16` | `5.30 / 7.21 / 7.49` | `5.41 / 7.96 / 8.24` |

The `F42` models were not worse on known tools; they were better on one group of new tools (`test_unseen`) and worse on another (`test`).

---

## 2. `F43`: Longer and Later SWA Windows (**No Arm Passes; 2.2 Open Stays**)

*Sources:* `docs/TASKS.md` row `F43`; `docs/superpowers/plans/2026-12-22-zigard-next-steps.md` (Step 2, Result)  
*CIs folder:* `runs/2026-12-22-bootstrap-ci-f43`

**Setup:** One last training round on Kaggle CPU over cached 300M features (`9` seeds each, full and half size): a longer SWA window (`epochs 8-29`) and a later window (`epochs 18-29`), plus a no-training z-average of `F42` `swa` and `half-swa` (which still requires the full encoder).  
**Pre-set rule:** Pass only if none of the six EERs (`test` and `test_unseen`, `clean / g711_mulaw / opus_nb`) is higher than Zigard 2.2 Open's.

**Result (`2026-12-22`):** EER %, `clean / g711_mulaw / opus_nb`; `test_unseen` excludes `mlaad/OmniVoice`:

| Model (9-seed average) | `test` | `test_unseen` | `test`, tools trained on (`577`) | `test`, tools not trained on (`1,055`) |
|---|---|---|---|---|
| Zigard 2.2 Open | `3.42 / 5.02 / 4.84` | `3.54 / 3.91 / 5.05` | `0.04 / 0.13 / 0.32` | `4.55 / 6.73 / 6.16` |
| Full, epochs `8-29` | `3.99 / 5.27 / 5.46` | `3.56 / 3.76 / 4.53` | `0.00 / 0.00 / 0.17` | `5.30 / 7.21 / 7.49` |
| Full, epochs `18-29` | `3.92 / 5.27 / 5.39` | `3.61 / 3.85 / 4.75` | `0.00 / 0.01 / 0.17` | `5.12 / 7.19 / 7.21` |
| Half, epochs `8-29` | `4.53 / 5.88 / 5.82` | `3.08 / 3.61 / 4.29` | `0.00 / 0.00 / 0.03` | `5.69 / 8.05 / 8.34` |
| Half, epochs `18-29` | `4.78 / 5.87 / 5.94` | `3.22 / 3.95 / 4.51` | `0.00 / 0.00 / 0.03` | `5.88 / 8.15 / 8.24` |
| `F42` `swa` + `half-swa` (free) | `4.05 / 5.46 / 5.76` | `3.16 / 3.49 / 4.19` | not computed | not computed |

- **Verdict:** **None passes; Zigard 2.2 Open stays.** Every `F43` arm is higher than 2.2 Open on all three `test` conditions, though each of those `test` CIs crosses `0`.
- For the best unseen arm (half-size, epochs `8-29`), only `Opus` has its `test_unseen` CI below `0` (`docs/TASKS.md` row `F43`).
- The loss on `test` is entirely on tools the models never trained on. No more training rounds were run on these test sets.

---

## 3. `F44`: Machine-Touched Real Copies (**Negative; 2.2 Open Stays**)

*Sources:* `docs/TASKS.md` row `F44`; `docs/superpowers/plans/2026-12-25-zigard-f44-copies.md`  
*CIs folders:* `runs/2026-12-25-bootstrap-ci-f44-{copies,codecs,vocoders}`

**Setup:** To avoid reusing `test` and `test_unseen`, arms were judged on a new **`practice` exam**: fakes from the `5` non-commercial tools the Open models never train on (XTTS v2, Voxtral, Indri, Veena, Ringg; `hindi_v5` train/val rows, separate clips/speaker groups from `test`) against the `1,453` validation reals.  
Real training clips (`400` each from Kathbath, FLEURS, IndicVoices) were passed through:
- **Codecs:** SNAC (`MIT`), Mimi (`CC BY 4.0`) — labelled fake
- **Vocoders:** BigVGAN v2 (`MIT`), SpeechT5 HiFi-GAN (`MIT`) — labelled fake
- **Sham:** same resampling, padding and band-limit without a model — labelled real

Vocos was left out because F5-TTS-style tools such as IndicF5 (`test_unseen`) use it. SNAC is also Veena's codec, so Veena in `practice` is not fully new to `copies` and `codecs`.  
Four arms (`300M`, 2.2 Open recipe with SWA epochs `8-19`, `9` seeds each, z-averaged): `base` (no copies, no sham), `copies` (all four + sham), `codecs` (SNAC, Mimi + sham), `vocoders` (BigVGAN, HiFi-GAN + sham).

**Pre-set rule:** Beat `base` on `practice` in all three conditions, paired 95 % CI below `0` in at least two conditions, and at least `7` of `9` seeds below the `base` seed mean.

**Result (`2026-12-25`):** `practice` exam, 9-seed averages, EER % (change vs. `base` in pp `[95 % CI]`):

| Arm | `clean` | `g711_mulaw` | `opus_nb` | Seeds below `base` seed mean | Passes |
|---|---|---|---|---|---|
| `base` | `4.96` | `7.00` | `7.09` | — | — |
| `copies` | `8.47` (`+3.51 [+1.68, +5.39]`) | `10.65` (`+3.65 [+1.36, +6.23]`) | `10.17` (`+3.09 [+1.01, +6.39]`) | `0` of `9` | no |
| `codecs` | `4.89` (`-0.07 [-1.01, +0.46]`) | `6.55` (`-0.46 [-1.31, +0.26]`) | `6.68` (`-0.41 [-1.40, +0.84]`) | `5` of `9` | no |
| `vocoders` | `9.29` (`+4.33 [+1.87, +6.70]`) | `10.61` (`+3.60 [+1.37, +6.47]`) | `10.17` (`+3.09 [+1.00, +6.78]`) | `0` of `9` | no |

- **Voxtral alone (`clean / g711_mulaw / opus_nb`):** `base` `9.78 / 16.33 / 16.88`, `copies` `19.86 / 32.19 / 29.47`, `codecs` `9.10 / 14.23 / 15.04`, `vocoders` `21.97 / 31.10 / 28.96`.
- Veena alone is at most `0.33 %` in every arm; the other tools stay at or below `1.2 %` in every arm.
- **Verdict:** **No arm passes; Zigard 2.2 Open stays.** `codecs` CIs all cross `0` (could be chance) and only `5` of `9` seeds improved. Both arms containing vocoder copies were clearly worse; `codecs` had the same sham copies and was not worse, so sham alone does not explain the drop. Why vocoder copies hurt was not tested.
- Every fake `base` misses at its EER threshold on `practice` is Voxtral. `test` and `test_unseen` were not scored.

---

## 4. `F46`: Larger Post-Call Model (`XLS-R 1B` + SWA, 9 Seeds; **Passes Rules, Not Released**)

*Sources:* `docs/TASKS.md` row `F46`; `docs/superpowers/plans/2026-12-25-zigard-f46-large.md`  
*Runs:* `runs/2026-12-25-f46-*`, `runs/2026-12-25-bootstrap-ci-f46-{test,test_unseen,practice}`

**Setup:** Two-model plan chosen on 2026-12-25: **Zigard 2.2 Open (`300M`)** stays the fast model for live calls; a larger model (**frozen `facebook/wav2vec2-xls-r-1b`**, `Apache-2.0`) checks recordings after the call. One fixed candidate: Zigard 2.2 Open's data and one-class head (`hindi_v5`, `--commercial-only`), SWA over epochs `8-19`, `9` seeds z-averaged.  
**Pre-set rule:** vs. Zigard 2.2 Open (paired speaker-cluster bootstrap, OmniVoice left out of `test_unseen`): (1) `test_unseen` lower in all three conditions with CI below `0` in at least two; (2) `test` no condition CI wholly above `0`; (3) `practice` no condition CI wholly above `0`.

**Result (`2026-12-25`):** 9-seed average, EER % (`clean / g711_mulaw / opus_nb`), change vs. Zigard 2.2 Open in pp `[95 % CI]`:

| Exam | Zigard 2.2 Open | Large (`F46`) | Change (pp) `[95 % CI]` |
|---|---|---|---|
| `test_unseen` *(excl. OmniVoice)* | `3.54 / 3.91 / 5.05` | `2.79 / 3.19 / 3.74` | `-0.75 [-1.37, -0.19]` / `-0.71 [-1.44, -0.14]` / `-1.31 [-2.10, -0.55]` |
| `test` | `3.42 / 5.02 / 4.84` | `3.25 / 4.66 / 4.05` | `-0.17 [-0.72, +0.11]` / `-0.36 [-0.93, +0.13]` / `-0.80 [-1.44, -0.14]` |
| `practice` | `3.92 / 6.00 / 5.38` | `3.66 / 5.65 / 4.74` | `-0.26 [-0.99, +0.37]` / `-0.35 [-1.02, +0.52]` / `-0.64 [-1.93, +0.17]` |

- **Verdict:** **Passes all three checks; not released.** On `test_unseen`, all three CIs are below `0`. On `test`, `clean` and `g711_mulaw` CIs cross `0`; on `practice`, all three CIs cross `0` (could be chance).
- Compared with `F40`'s 3-seed average (`2.38 / 2.84 / 3.76 %`), the `test_unseen` gain is smaller. Single seeds still vary (`2.33-4.90 %` on clean `test_unseen`).
- **Hard tools barely moved:** Voxtral (`test`: `9.89 / 15.93 / 14.97` → `9.28 / 13.76 / 11.48`; `practice`: `8.05 / 12.97 / 12.36` → `7.64 / 12.60 / 10.42`). VoxCPM2 did not improve (`4.70 / 5.96 / 6.50` → `5.11 / 6.07 / 6.18`).
- **Speed (`4` Kaggle CPU cores, measured with the three `F40` heads):** `3.55 s` per `4 s` window, `2.42 s` with 8-bit weights (vs. `300M`: `1.61 s` and `1.13 s` from `F41`). On `500` clean `test_unseen` clips, 8-bit weights kept the ranking (`Spearman 0.996`; EER `2.0` vs. `1.6 %`).
- **Caveat:** `test` and `test_unseen` were reused across many rounds, so `F46` was a confirmation, not fresh evidence. `F45` provided the fresh exam.

---

## 5. `F45`: One-Time Final Exam on 5 Unused Tools (**Larger Model Passes; Not Released**)

*Sources:* `docs/TASKS.md` row `F45`; `docs/superpowers/plans/2026-12-25-zigard-f45-final-exam.md`  
*Runs & manifest:* `runs/2026-12-25-f45-*`, `runs/2026-12-25-bootstrap-ci-f45-exam`, `data/manifests/f45_exam.csv`

**Setup:** `200` Hindi clips targeted per tool from `5` voice-cloning tools appearing nowhere else in the project (references: real `test` clips from Kathbath, IndicVoices, FLEURS, Lahaja; texts: `texts_hi.csv` `test` rows, `70-160` characters). Private research only; never published or trained on.

| Tool | Licence (model card) | Speech decoder |
|---|---|---|
| MOSS-TTS-Local-Transformer v1.5 | `Apache-2.0` | MOSS-Audio-Tokenizer v2 |
| ZONOS3-Mini | `Apache-2.0` | its own codec |
| Indic-Mio | `Apache-2.0` | MioCodec (`MIT`) |
| Pocket TTS Hindi | `CC BY 4.0` | small Mimi-style decoder |
| Maya 2 Native | `Apache-2.0` | Mimi |

Mimi was used only in `F44`'s rejected copies, not in Zigard 2.2 Open or the larger model. Reals were the `6,395` old `test_unseen` reals, so **only the fake side is new**.  
**Clip checks (fixed before scoring):** keep if `>= 4 s` after trimming and not silent; drop a whole tool only if median Whisper (`large-v3-turbo`) character error rate `>= 0.5`. All five passed (`0.07-0.10`); `993` of `999` fakes kept (`Pocket TTS` lost `1`, `ZONOS3` lost `5`).  
**Pre-set rule:** `F46` larger model vs. Zigard 2.2 Open (all tools pooled, paired speaker-cluster bootstrap): lower EER in at least two of the three conditions, and no condition with its 95 % CI wholly above `0`.

**Result (`2026-12-25`):** A first scoring kernel stopped at startup due to a branch bug and scored nothing; the second scored the set once. EER % (`clean / g711_mulaw / opus_nb`):

| | Zigard 2.2 Open | Large (`F46`) | Change (pp) `[95 % CI]` |
|---|---|---|---|
| **All tools (`993` fakes)** | `5.74 / 6.14 / 7.35` | **`3.83 / 4.74 / 5.52`** | **`-1.91 [-2.70, -1.14]` / `-1.41 [-2.35, -0.69]` / `-1.83 [-2.83, -1.09]`** |
| MOSS-TTS | `14.50 / 15.50 / 17.43` | `7.98 / 10.00 / 11.10` | — |
| Indic-Mio | `3.00 / 3.11 / 4.50` | `1.50 / 1.50 / 2.00` | — |
| ZONOS3-Mini | `1.67 / 3.09 / 4.09` | `1.03 / 2.06 / 1.55` | — |
| Maya 2 Native | `1.50 / 2.00 / 4.92` | `0.50 / 0.95 / 2.48` | — |
| Pocket TTS Hindi | `1.00 / 1.13 / 1.52` | `0.07 / 0.44 / 0.96` | — |

- **Verdict:** **Passes; not released.** Lower in all three conditions with every CI below `0`. Publishing waits for the author's OK.
- **Weak spot:** `MOSS-TTS` is the hardest tool for both models. Per-tool numbers rest on about `200` clips each and have **no confidence intervals**.
- **Limits:** Reals are the reused `test_unseen` reals; fakes are clean studio-style TTS output, not real scam calls; whether clip length alone separates reals from fakes was not measured (which would affect both models' absolute numbers).
- **The `F45` set is now used.** It may show weaknesses, never decide another release as if new.

---

## 6. `F47`: Release Candidate **Zigard 2.2 Open Large** (`v2c2l`, **Not Published**)

*Source:* `docs/TASKS.md` row `F47` (no separate plan file)  
*Run:* `runs/2026-12-25-xlsr1b-head-v2c2l-oc-ens9`

- **Packaging:** `F46`'s nine heads packed into one `EnsembleHead`, packed and calibrated on Kaggle (`zigard-v2c2l-pack`, `1,453` validation reals, `g711_mulaw`), and added to the service. Release zip and notes for `v0.4.0` prepared in `build/release/`.
- **Weights precision:** Ships **`32`-bit** weights (8-bit math differs between chips and the cut-offs sit close together).
- **From-audio check on Kaggle (`40` WAV files):**
  - `20/20` fakes called `likely cloned`.
  - Reals: `19` `likely real`, `1` `unsure`.
  - Median score difference to the cached run: `0.0001`.
  - Speed: about `4.3 s` per `4 s` file on CPU.
- **Single `4 s` window verdicts (`clean / g711_mulaw / opus_nb`):**
  - Real clips called cloned: `1.1 / 1.3 / 2.4 %` (Zigard 2.2 Open: `0.8 / 0.9 / 1.4 %`).
  - `F45` exam fakes called real: `1.6 / 2.0 / 1.7 %` (Zigard 2.2 Open: `3.8 / 3.3 / 4.0 %`).
- **Status:** **Done `2026-12-25`, NOT published** — waits for the author's OK.

---

## 7. `F48`: Learning from the Larger Model's Mistakes (**Passes `practice` and Main Tests; Fresh Exam Needed**)

*Sources:* `docs/TASKS.md` row `F48`; `docs/superpowers/plans/2026-12-25-zigard-f48-mistakes.md`  
*Per-tool chart notebook:* [07_f48_per_tool.ipynb](../../notebooks/07_f48_per_tool.ipynb)

**Mistakes identified on the packed `F47` model (single `4 s` windows, fakes called `likely real`, `clean / g711_mulaw / opus_nb`):**
- `Voxtral` (`test`, `182` clips): `9.3 / 23.1 / 6.6 %`.
- `VoxCPM2` (`test_unseen`, `939` clips): `1.6 / 1.8 / 1.4 %`.
- Every other tool in `test` and `test_unseen`: at most `0.2 %`.
- On the `F45` exam, `MOSS-TTS` was the weak spot (`7.98 / 10.00 / 11.10 %` EER).

**New training tools added to `train` only (`val`, z-scoring, and calibration data unchanged; `500` clips targeted each, `train` texts `70-110` characters):**

| Tool | Licence (model card) | Kept clips | Median Whisper CER | Note |
|---|---|---:|---:|---|
| Libra TTS (`Ekam/Libra-TTS`, `8` preset voices) | `Apache-2.0` | `500` of `500` | `0.059` | Language model + Qwen3-TTS codec at `12.5` frames/s; expected close to Voxtral's kind of decoder, not verified |
| Audio8 Realistic Air (`Edge0/Audio8-TTS-Realistic-Air`) | `Apache-2.0` | `496` of `500` | `0.086` | Two-stage language model + its own `44.1 kHz` codec; `4 s` crops of real `train` clips as references (`402` `train` voices in `hindi_v5`) |

Excluded: `Voxtral` (non-commercial), `VoxCPM2` (`Apache-2.0`, held-out test tool), `VibeVoice Hindi` (`MIT`, card limits to research), and the five `F45` exam tools and their clips.

**Arm & pre-set rule:** `F46`'s exact recipe (`frozen XLS-R 1B`, one-class head, SWA epochs `8-19`, `9` seeds z-averaged) on `hindi_v5` + the new clips, vs. the nine `F46` heads.
1. `practice`: lower EER in all three conditions, paired 95 % CI below `0` in at least two.
2. Only if (1) holds, score `test` and `test_unseen` once: no condition with 95 % CI wholly above `0`.
3. Report `Voxtral` and `VoxCPM2` separately.
Both passing still requires a **fresh exam** from unused tools before replacing `F47`.

**Result (`2026-12-25`):** EER %, 9-seed average, `F46` Large → `F48` retrained, difference `[95 % CI]`:

| Split | `clean` | `g711_mulaw` | `opus_nb` |
|---|---|---|---|
| `practice` | `3.66` → `0.62`, `-3.04 [-4.08, -1.87]` | `5.65` → `1.03`, `-4.62 [-6.46, -2.59]` | `4.74` → `0.89`, `-3.85 [-5.00, -2.15]` |
| `test` | `3.25` → `1.03`, `-2.22 [-3.74, +0.10]` | `4.66` → `1.72`, `-2.94 [-5.55, +0.13]` | `4.05` → `1.36`, `-2.69 [-4.47, +0.28]` |
| `test_unseen` *(excl. OmniVoice)* | `2.79` → `1.99`, `-0.80 [-1.36, -0.19]` | `3.19` → `2.50`, `-0.70 [-1.24, -0.01]` | `3.74` → `3.00`, `-0.73 [-1.25, -0.24]` |

- **Rule 3, per-tool EER % (`clean / g711_mulaw / opus_nb`):**
  - `Voxtral` (`practice`): `7.64 / 12.60 / 10.42` → `1.22 / 2.04 / 1.73`.
  - `Voxtral` (`test`): `9.28 / 13.76 / 11.48` → `2.20 / 3.85 / 3.30`.
  - `VoxCPM2` (`test_unseen`): `5.11 / 6.07 / 6.18` → `3.11 / 3.52 / 4.15`.
- **What got worse:**
  - Own `IndicF5` clips (`indicf5_own`): `1.59 / 1.59 / 3.41` → `2.50 / 3.16 / 4.36`.
  - `MLAAD IndicF5`: `0.43 / 0.75 / 1.08` → `0.43 / 0.99 / 1.39`.
  - Small rises for `FreeVC` and most tools already near `0`.
- **Limits & status:** On `test`, all three confidence intervals cross `0` (could be chance). The `practice` exam is mostly `Voxtral`, and the gain comes mainly from `Voxtral` and `VoxCPM2` — the two tools the mistakes list pointed at — so this is **not evidence for new tools in general**. **`F47` stays the unpublished candidate** pending a fresh exam from unused tools.

---

## Limits Across `F43`–`F48`

- **Reused test sets:** `test` and `test_unseen` have been evaluated across many rounds, so improvements there are confirmations rather than fresh tests. Even the `F45` exam reuses the `test_unseen` reals and is now spent after its one-time run.
- **Studio-style TTS vs. real scam calls:** The `F45` fakes are clean TTS outputs, not live telephony scam calls. Clip-length confounding was not measured on `F45`.
- **Non-commercial evaluation sets:** Numbers on `test`, `test_unseen`, `practice`, and `F45` involve non-commercial data (`IndicSynth`, `MLAAD`, or research-only exam clips) and are **research preview results only**.
- **Unpublished status:** Neither `F47` (`Zigard 2.2 Open Large`, `v2c2l`) nor `F48` has been released. The public licence-clean model remains **Zigard 2.2 Open** (`v2c2`, pre-release `v0.3.0`).
