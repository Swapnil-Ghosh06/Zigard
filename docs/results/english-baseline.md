# Indian English baseline: Zigard 2 and Zigard 2 Open as they are (F26)

**Date:** 2026-12-04 (`opus_nb` added 2026-12-05) · **Task:** F26 in [`docs/TASKS.md`](../TASKS.md) · **Evaluation only: no model was trained or changed.**
**Runs:** `runs/2026-12-05-en-baseline-v2`, `runs/2026-12-05-en-baseline-v2c`, `runs/2026-12-05-en-baseline-compare`
(all three presets; `clean` and `g711_mulaw` identical to the 2026-12-04 runs), `runs/2026-12-04-en-baseline-calls` · **Manifest:** `data/manifests/english_eval_v1.csv` · **Same metrics as**
[f21-results.md](f21-results.md).

Written by Claude Code at the user's request (`docs/results/` is normally Antigravity's).

## Summary

- **Spotting English clones works almost as well as Hindi.** On 2,981 English clones from 15 tools neither model trained
  on, against 5,395 real Indian English clips, **Zigard 2** scores **3.22 % EER** (`clean`), **4.67 %**
  (`g711_mulaw`) and **6.34 %** (`opus_nb`). Its Hindi never-seen-tools numbers are 3.39 % / 3.64 % / 4.63 %
  ([F21](f21-results.md)). **Zigard 2 Open**: **5.13 % / 6.47 % / 7.45 %** (Hindi: 6.01 % / 6.74 % / 8.68 %). `opus_nb`
  costs Zigard 2 more in English (+1.7 points over G.711) than in Hindi (+1.0).
- **The Hindi clip threshold doesn't carry over.** At the threshold set on Hindi `val` (5 % of Hindi clones missed), Zigard 2
  wrongly flags almost no English reals (0.04 % / 0.00 %) but **misses 61 % / 64 % of English clones**. Zigard 2 Open
  goes the other way: it misses 1.7 % / 1.1 % of clones but **wrongly flags 15.4 % / 27.1 % of real English clips**.
  The scores still separate English real from cloned well, as the EERs above show, but at a different point than Hindi. A threshold for English is needed (F16).
- **App verdicts on ~60 s G.711 calls** (each model's own `calibration.json`, as the website uses): **150 / 150**
  English clone calls (10 per tool) come back "likely cloned" for both models. Of 10 real English calls, Zigard 2 says
  **0 likely cloned, 1 unsure, 9 likely real**; Zigard 2 Open **2 likely cloned, 0 unsure, 8 likely real**. Ten real
  calls is a very small sample.
- **Licence: research results only.** Every clone here comes from MLAAD (CC BY-NC 4.0), which forbids commercial use, evaluation included. That covers the **Zigard 2 Open** numbers too: its training data allows commercial use, but these numbers are research results and must not be quoted in commercial or pilot material. A commercial claim needs a re-test on commercially usable English clones ([licences](../licences.md), A29).
- **Caveat: accent.** Most MLAAD English voices are not Indian-accented, while every real clip is. Part of the separation
  may come from accent, so these numbers are probably optimistic for Indian-accented clones. Indian-accented clones
  (F5-TTS with Svarah voices) are the next check; see "Not done yet".
- **Not done yet:** the Indian-accented clones.

## Data

| Side | Source | Clips | Licence | Notes |
|---|---|---:|---|---|
| Real | **Svarah** (AI4Bharat), Indian-accented English | 5,395 (115 speakers) | CC BY 4.0 | All clips >= 1 s; never trained on |
| Fake | **MLAAD** `fake/en`, 15 tools | 2,981 (~200 per tool; 19 unreadable or < 1 s dropped) | CC BY-NC 4.0 | 933 MB |
| Threshold only | `hindi_v4` `val` (unchanged) | 1,453 real / 1,000 fake | as in F21 | For the Hindi threshold |

**Tools chosen:** none of them is in either model's training data, and no tool family either. Excluded: Chatterbox, OpenVoice,
XTTS, Parler, Indri, Ringg, Veena, Voxtral. `english_eval_manifest` also refuses any fake system that appears in
`hindi_v4` `train`. Six are commercial voices (ElevenLabs v3 and Turbo v2.5, Cartesia Sonic-3, OpenAI TTS-1 HD,
MiniMax 2.8 Turbo, Gemini 3.1 Flash TTS). OmniVoice, VoxCPM2 and Bark are also never-seen tools in the Hindi
`test_unseen`, so the two languages can be compared on them.

**F16 speaker split, fixed now:** `data/manifests/speaker_split_svarah.json` (70 / 15 / 15, seed 0: 81 / 17 / 17
speakers). On the 17 F16 test speakers only (1,019 reals, same fakes): Zigard 2 **2.77 % / 4.32 %** EER, Zigard 2 Open
**4.42 % / 5.40 %**. These are the numbers to compare with after F16.

## Overall (`runs/2026-12-05-en-baseline-compare/overall.csv`)

| Preset | `n_real / n_fake` | Zigard 2 EER (%) | Zigard 2 Open EER (%) | Zigard 2 FPR@5%FNR (%) | Zigard 2 Open FPR@5%FNR (%) |
|---|---:|---:|---:|---:|---:|
| `clean` | 5,395 / 2,981 | **3.22** | 5.13 | **2.06** | 5.25 |
| `g711_mulaw` | 5,395 / 2,981 | **4.67** | 6.47 | **4.36** | 7.51 |
| `opus_nb` | 5,395 / 2,981 | **6.34** | 7.45 | **8.30** | 10.70 |

**At the Hindi `val` threshold** (each model's 5 %-FNR threshold on Hindi `val` fakes, as F21's `FPR@val_thr`):

| Preset | Zigard 2: reals flagged / clones missed (%) | Zigard 2 Open: reals flagged / clones missed (%) |
|---|---|---|
| `clean` | 0.04 / **60.99** | **15.44** / 1.68 |
| `g711_mulaw` | 0.00 / **64.48** | **27.08** / 1.11 |

There is no `opus_nb` row here: Hindi `val` has no `opus_nb` features cached (as in F21), so there is no Hindi
threshold for that preset.

## Per tool (`runs/2026-12-05-en-baseline-compare/by_system.csv`), hardest first for Zigard 2 on `g711_mulaw`

| Tool | Kind | `n_fake` | Zigard 2 EER % (`clean` / `g711_mulaw` / `opus_nb`) | Zigard 2 Open EER % (`clean` / `g711_mulaw` / `opus_nb`) | Zigard 2 FPR@5%FNR % (`g711_mulaw`) | Zigard 2 Open FPR@5%FNR % (`g711_mulaw`) |
|---|---|---:|---:|---:|---:|---:|
| `VoxCPM2` | open | 200 | 6.40 / 7.50 / 10.38 | 10.50 / 11.00 / 12.94 | 10.32 | 21.74 |
| `Spark-TTS-0.5B` | open | 199 | 3.52 / 6.58 / 9.59 | 4.46 / 6.53 / 8.04 | 7.25 | 10.71 |
| `Gemini-3.1-Flash-TTS` | commercial | 199 | 5.02 / 6.03 / 7.54 | 7.97 / 9.57 / 9.55 | 6.90 | 14.37 |
| `Microsoft VibeVoice Large` | open | 196 | 4.59 / 5.20 / 7.03 | 6.25 / 8.16 / 9.69 | 5.56 | 17.78 |
| `suno_bark` | open | 200 | 3.46 / 5.01 / 8.00 | 7.97 / 8.50 / 11.50 | 5.02 | 15.96 |
| `ElevenLabs-v3` | commercial | 196 | 4.08 / 4.71 / 6.63 | 6.53 / 7.65 / 8.67 | 4.82 | 11.62 |
| `Qwen3-TTS-12Hz-1.7B-Base` | open | 199 | 2.52 / 4.52 / 8.04 | 3.05 / 5.53 / 6.57 | 3.84 | 6.78 |
| `OmniVoice` | open | 199 | 2.02 / 4.02 / 5.02 | 2.01 / 3.47 / 4.02 | 2.43 | 2.54 |
| `MiniMax-Speech-2.8-Turbo` | commercial | 200 | 3.07 / 4.00 / 4.96 | 4.50 / 5.50 / 6.11 | 2.65 | 5.54 |
| `Cartesia.ai (Sonic-3)` | commercial | 199 | 2.01 / 3.08 / 4.52 | 2.52 / 4.02 / 5.02 | 1.95 | 3.56 |
| `Fish-S2-Pro` | open | 199 | 1.98 / 3.02 / 5.57 | 2.06 / 3.92 / 5.02 | 2.09 | 3.34 |
| `kokoro` | open | 200 | 1.50 / 3.00 / 3.00 | 2.04 / 4.01 / 4.09 | 1.74 | 3.48 |
| `ElevenLabs-Turbo-v2.5` | commercial | 199 | 3.47 / 2.45 / 4.52 | 5.53 / 6.63 / 8.97 | 2.04 | 7.45 |
| `f5-tts` | open | 197 | 2.00 / 2.08 / 3.04 | 1.56 / 2.03 / 2.54 | 1.19 | 1.04 |
| `OpenAI TTS-1 HD` | commercial | 199 | 0.92 / 0.92 / 1.50 | 1.02 / 1.54 / 1.52 | 0.28 | 0.59 |

The hardest tools are VoxCPM2 (also among the hardest in Hindi, 3.18 % on G.711), Spark-TTS, Gemini 3.1 Flash TTS and
VibeVoice Large. Of the commercial voices, Gemini and ElevenLabs v3 are hardest; OpenAI TTS-1 HD is easiest. On `opus_nb`
the order shifts a little: VoxCPM2 (10.38 %), Spark-TTS (9.59 %), Qwen3-TTS and Bark (8.0 %) are hardest for Zigard 2;
Bark (11.50 %) and VoxCPM2 (12.94 %) for Zigard 2 Open. (The per-tool `opus_nb` column in
[benchmark-external.md](benchmark-external.md) comes from a 1,000-real sample, so its values differ from these.)

## Calls (`runs/2026-12-04-en-baseline-calls/verdicts.csv`)

~60 s pseudo calls through `g711_mulaw`, scored the way the app scores an upload (4 s windows, worst window,
`calibration.json`): 10 real Svarah calls (one speaker each) and 10 calls per tool.

| Model | Real calls: likely cloned / unsure / likely real | Clone calls: likely cloned / unsure / likely real | Score range (real calls) |
|---|---|---|---|
| Zigard 2 | 0 / 1 / 9 | **150 / 0 / 0** | 2.2 %–95.2 % |
| Zigard 2 Open | **2** / 0 / 8 | **150 / 0 / 0** | 10.7 %–100 % |

The earlier F22 check (100 Svarah calls, uploads, Zigard 2) gave 2 % likely cloned and 14 % unsure, in line with this.

## Cost

Download 933 MB (about 7 min); XLS-R features for 8,376 clips at `clean` (27 min, 5.1 clips/s) and `g711_mulaw`
(36 min, 3.9 clips/s) and `opus_nb` (38 min, 3.7 clips/s, 2026-12-05), 2.9 GB in `data/features/xlsr300m_en1`; scoring and calls about 5 min. Project folder:
23 GB before, 26 GB after (`opus_nb` added about 0.8 GB).

## Next

1. Indian-accented clones: time F5-TTS (English) on 5 Svarah voices; if it is fast enough, about 500 clones, reported as
   a separate row.
2. F16: English in training, with a threshold that works for both languages.
