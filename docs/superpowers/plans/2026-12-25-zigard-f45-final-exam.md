# Zigard: F45 plan, final exam for the larger model (2026-12-25)

F46's larger model passed on test sets that earlier rounds have used many times. This exam uses cloning tools that appear nowhere in the project, and it is scored once.

## Fakes
200 Hindi clips from each of 5 voice-cloning tools, none used before in any split:

| Tool | Licence (model card) | Speech decoder |
|---|---|---|
| MOSS-TTS-Local-Transformer v1.5 | Apache-2.0 | MOSS-Audio-Tokenizer v2 |
| ZONOS3-Mini | Apache-2.0 | its own codec |
| Indic-Mio | Apache-2.0 | MioCodec (MIT) |
| Pocket TTS Hindi | CC BY 4.0 | small Mimi-style decoder |
| Maya 2 Native | Apache-2.0 | Mimi |

Mimi was used only in F44's rejected copies, not in Zigard 2.2 Open or the larger model. Reference voices: real `test` clips (Kathbath, IndicVoices, FLEURS, Lahaja), one clip per job. Texts: `texts_hi.csv`, `test` rows, 70-160 characters. For private research only; the clips stay in private Kaggle outputs and are never published or trained on.

## Reals
The real clips of `test_unseen`. They have been used before, so only the fake side is new.

## Checks before scoring
A clip is kept if it is at least 4 s after trimming and not silent. Whisper transcripts are compared with the text to catch tools that did not speak Hindi. A tool is dropped only for failing to run or failing these checks, decided before any score is seen, and that is reported. Fixed before the check ran: a tool is dropped if its median Whisper (large-v3-turbo) character error rate is 0.5 or more; single clips are not dropped for their transcript.

## Rule (written before any clip exists)
Larger model vs Zigard 2.2 Open, all tools pooled, paired speaker-cluster bootstrap. It passes if its EER is lower in at least two of the three conditions (clean, G.711, Opus) and no condition has its 95 % CI wholly above 0. EER per tool is reported too, whatever it shows.
- Pass: prepare a release of the larger model (nothing is published without the author's OK).
- Fail: no release; report.
- After scoring, this set is no longer a final exam. It may be used to find weaknesses, never for another release decision as if new.

## Where it runs
Kaggle only, private: `zigard-f45-gen` (GPU; a 3-clip trial per tool first), then features for both encoders and scoring.

## Result (2026-12-25): the larger model passes
All five tools passed the clip checks (median Whisper character error rate 0.07-0.10); 993 of 999 fakes kept (Pocket TTS lost 1, ZONOS3 lost 5), against 6,395 reals. A first scoring kernel stopped at startup because of a branch bug and scored nothing; the second scored the set once.

EER % (clean / G.711 / Opus), 9-seed average of the larger model vs Zigard 2.2 Open, change in points with the paired 95 % CI:

| | 2.2 Open | Large | Change |
|---|---|---|---|
| All tools | 5.74 / 6.14 / 7.35 | 3.83 / 4.74 / 5.52 | -1.91 [-2.70, -1.14] / -1.41 [-2.35, -0.69] / -1.83 [-2.83, -1.09] |
| MOSS-TTS | 14.50 / 15.50 / 17.43 | 7.98 / 10.00 / 11.10 | |
| Indic-Mio | 3.00 / 3.11 / 4.50 | 1.50 / 1.50 / 2.00 | |
| ZONOS3-Mini | 1.67 / 3.09 / 4.09 | 1.03 / 2.06 / 1.55 | |
| Maya 2 Native | 1.50 / 2.00 / 4.92 | 0.50 / 0.95 / 2.48 | |
| Pocket TTS Hindi | 1.00 / 1.13 / 1.52 | 0.07 / 0.44 / 0.96 | |

- Lower in all three conditions, every CI below 0. By the rule: prepare a release; publishing waits for the author's OK.
- MOSS-TTS is the weak spot of both models. Per-tool numbers rest on about 200 clips each and have no CI.
- Limits: the reals are the old `test_unseen` reals; clean studio-style TTS output, not real scam calls; whether clip length alone separates reals from fakes was not measured (it would affect both models' absolute numbers).
- The set is now used. It may show weaknesses, never decide another release as if new.
- Runs: `runs/2026-12-25-f45-*`, `runs/2026-12-25-bootstrap-ci-f45-exam`; manifest `data/manifests/f45_exam.csv`.
