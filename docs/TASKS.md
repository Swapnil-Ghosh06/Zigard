# Task board

| # | Task | Owner | Status |
|---|---|---|---|
| F1 | Project setup + agent rules | Claude Code | done |
| F2 | Clip loading and normalisation | Claude Code | done |
| F3 | Phone-channel simulator | Claude Code | done |
| F4 | Anti-spoofing metrics (EER) | Claude Code | done |
| F5 | Manifest + leak-free splits | Claude Code | done |
| F6 | PyTorch ClipDataset | Claude Code | done |
| F7 | Evaluation harness | Claude Code | done |
| F8 | Hindi manifest: IndicSynth fakes + Kathbath reals | Claude Code | done (part written; merged in F9) |
| A1 | `docs/licences.md`: confirm licences of Svarah, MLAAD, HAV-DF, ASVspoof 2019 LA, with links | Antigravity | done |
| A2 | `notebooks/01_explore_indicsynth.ipynb`: durations, speaker/system counts, real vs fake spectrograms | Antigravity | done |
| A3 | `notebooks/02_channel_listening.ipynb`: same clip through every phone preset | Antigravity | done |
| A4 | Notebooks: manifest is now `data/manifests/hindi_v1.csv`, script is `scripts/fetch_hindi.py`, `check_no_leaks(df, ["freevc24"])` takes the held-out list; audit cell should read native sample rate with `sf.info`, not report `SR` for the ffmpeg fallback | Antigravity | done |
| A5 | `notebooks/03_first_results.ipynb`: EER per preset (seen vs unseen, AASIST vs Zigard v0), EER per unseen system from `metrics_by_system.csv`, training curve (`history.csv`) and learned layer weights (`layer_weights.json`) | Antigravity | done |
| A6 | `docs/results/first-results.md`: 1-page write-up of first results incl. source-confound limitation and 16-bit fakes vs 24-bit reals (Kathbath PCM_24, IndicSynth PCM_16) | Antigravity | done |
| F9 | MLAAD Hindi + manifest builder, AASIST baseline, XLS-R feature cache, Zigard v0 head (plan 2026-12-01) | Claude Code | done (runs/2026-12-01-xlsr-head-v0, runs/2026-12-02-aasist-zeroshot) |

## Backlog (not started; the next plan picks from here)

Suggested order: F10 → F12 → F17 + F18 + A9 → F14 → F16 → F15.

**Current-plan gaps**

| # | Task | Owner | Status |
|---|---|---|---|
| F10 | Deferred minors that matter: M11 + M2 (record git sha, feature-store meta and preprocessing version in every run / cache), M3 (one bad clip must not lose a whole preset), M5 (train_head must not crash when no epoch gives a finite val EER); also print progress in `evaluate.py` | Claude Code | done |
| A7 | Results report: add the AASIST raw-input control and the duration-only control (`data/manifests/duration_control.csv`) | Antigravity | done |

**Better model**

| # | Task | Owner | Status |
|---|---|---|---|
| F12 | Second source of real Hindi clips (FLEURS `hi_in` or IndicSUPERB). Tests whether seen-tool EER is real or "Kathbath vs not", and the 24-bit reals vs 16-bit fakes confound | Claude Code | done (runs/2026-12-02-xlsr-head-v1, runs/2026-12-02-v12-before-after) |
| F13 | More cloning tools in training, **Hindi only** (other Hindi tools, or our own fakes from Kathbath with permissively licensed open TTS, which also starts a commercially usable set). Keep Voxtral and bark held out. No other languages: all-Hindi reals would teach "not Hindi = fake" | Claude Code | done (runs/2026-12-03-xlsr-head-v2, -v2c, -v2-loto-*; runs/2026-12-03-{v1,v2,v2c}-on-v3-cached; runs/2026-12-03-f13-v1-v2-v2c; runs/2026-12-03-v2-loto; runs/2026-12-03-pseudo-calls; demo stays on v1) |
| F13-docs | `data/SOURCES.md`: record the F13 sources/tools (`IndicVoices`, `Lahaja`, `Indic Parler-TTS`, `Chatterbox Multilingual`, `IndicF5`, `OpenVoice V2`) matching `docs/f13-sources.md` | Claude Code | backlog |
| F13-demo | `demo/models.py`: set `_V2_RUN_DIR = runs/2026-12-03-xlsr-head-v2` and `_V2C_RUN_DIR = runs/2026-12-03-xlsr-head-v2c` (both calibrated); keep v1 the default (F13 demo check: v2 flags 1/20 real calls, catches 55/60 fakes; v1 0/20, 57/60) | Antigravity | done (`demo/models.py`) |
| F13-gen-qa | Check ~1.5% F13 prompts containing raw `<tag>` tokens (e.g. `<unintelligible>` in `indic_parler` 14/1,000, `chatterbox_mtl` 10/500, `indicf5_own` 7/558 — spoken aloud in `indic_parler_train_00521`) and `indic_parler` mean silence (`37.2% < -40 dBFS`, worst 5 clips `61%–64%`); format/mono/16-bit/Hindi audio OK | Claude Code | done for tags (`strip_tags` in `collect_texts.py` / `build_bundle.py`, future generation only; 28 tagged kept fakes left in v3, ruling); Parler silence not handled |
| F21 | Train on `mlaad/Voxtral` (speaker-split like other seen MLAAD tools), hold out `mlaad/OmniVoice` instead: `hindi_v4`, cache `xlsr300m_v4`, v2 retrained, never-seen-Voxtral LOTO, fair 4-head comparison, pseudo calls (plan `docs/superpowers/plans/2026-12-03-zigard-f21-voxtral-into-training.md`, ledger there) | Claude Code | done (runs/2026-12-03-xlsr-head-v2-v4, -v2c-v4, -v2-v4-loto-voxtral; runs/2026-12-03-f21-compare; runs/2026-12-03-f21-pseudo-calls; demo switch rule passed) |
| A20 | `demo/models.py`: make new v2 (`runs/2026-12-03-xlsr-head-v2-v4`, calibrated) the default; keep v1 (`runs/2026-12-02-xlsr-head-v1`) and v2c selectable; drop or relabel old v2 (`runs/2026-12-03-xlsr-head-v2`). Pin v1 by its own path, not `zigard.predict.DEFAULT_RUN` (Claude will switch that to new v2 afterwards) | Antigravity | done (`demo/models.py`) |
| A21 | `docs/results/f21-results.md` (+ model card known-failures line): F21 results from the plan ledger, `runs/2026-12-03-f21-compare/*.csv`, `runs/2026-12-03-v2-v4-loto-voxtral/loto.csv`, `runs/2026-12-03-f21-pseudo-calls/verdicts.csv`; must state that v4 `test_unseen` is easier than v3's (Voxtral left it) and that Voxtral's ~0 % is a seen-tool number (never seen: 26–39 % EER) | Antigravity | done (`docs/results/f21-results.md`, `docs/model-card.md`) |
| F21-cli | After A20: set `zigard.predict.DEFAULT_RUN` to `runs/2026-12-03-xlsr-head-v2-v4` | Claude Code | done (`scripts/predict.py` default is F21 v2) |
| F22 | Real-world recordings: measure false alarms on real people's recordings (Svarah English; Hindi test reals under simulated browser / phone-memo recording conditions), then retrain with those conditions; plus the HTTP service and the web-app design spec (plan `docs/superpowers/plans/2026-12-03-zigard-f22-real-world-recordings.md`) | Claude Code | done: steps 1-3 (measured, service `src/zigard/service.py`, spec `docs/superpowers/specs/2026-12-04-zigard-web-app-design.md`); step 4 = A22. Step 5 moved to F22-aug |
| F22-aug | Retrain with everyday-recording augmentation (`zigard.channel.recording`, noise suppression first; F22 step 5) | Claude Code | backlog (deferred for deadline; English and browser recordings remain a known limit) |
| A22 | Build the new web app in `web/` (Vite + React + TS) from `docs/superpowers/specs/2026-12-04-zigard-web-app-design.md` against the service (`uv run uvicorn zigard.service:app --port 8000`): landing page + result page + error states, English + Hindi lines (native-speaker check), screenshots desktop + 375 px. Keep `demo/` until reviewed | Antigravity | done (`web/`, pending native Hindi review) |
| A23 | `data/SOURCES.md`: add Svarah (ai4bharat/Svarah, CC BY 4.0, gated, accessed 2026-12-03, test-only in F22, 5,395 clips >= 1 s, speaker key = metadata hash) and note the simulated recording conditions (`zigard.channel.recording`, no new data) | Antigravity | done (`data/SOURCES.md`) |
| F23 | Service fixes from the 2026-12-04 web-app review (`src/zigard/service.py`, `src/zigard/predict.py`): (1) **window times are measured after leading silence is trimmed**, so bands and "Play this part" are early by the trimmed lead (1.06 s on the user's MP3; more on calls that start with ringing): report times in original-file seconds; (2) clip each timeline segment to start at the previous segment's end so the overlapping final window can't paint "real" over a flagged part; (3) reason text when the verdict is unsure/cloned but no single window is flagged; (4) speech length = union of windows (short-recording note); (5) missing ffprobe -> structured 503, not a bare 500; (6) `GET /samples/{real,cloned}`: serve two curated **test-split** public clips from `data/raw` (audio is never committed) so samples work outside `vite dev`; the cloned one must not be a training clip | Claude Code | done (merged to `main` af6754a) |
| A24 | Web-app fixes from the 2026-12-04 review (branch `feat/web-app`), see the paste-ready prompt in the review: Back/URL bug (`replaceState` re-runs when models load), cancel an in-flight sample fetch, non-network errors shown as "unreachable", hidden file input is the first Tab stop, samples via the API (after F23), F22 link to `main`, favicon, and the top 5 visual fixes (verdict lockup + mobile wrap, bigger call strip + better landing example, section spacing, scam-help as an actionable line, error page with file name + drop zone) | Antigravity | done (`web/`, pending F23 `/samples` + native Hindi review) |
| A25 | `docs/pitch/one-pager.md` is v1-era (quotes "12% of real calls flagged", no contact): refresh to F21/F22 numbers, v2 vs v2c licence split, English/browser limits, and a real contact line; the web app's "Pilot summary and contact" links to it | Antigravity | done (`docs/pitch/one-pager.md`) |
| A26 | Follow-up to A24/A25 (review 2026-12-04, `feat/web-app`): (1) samples: stop the HEAD probe (the service answered 405, so API samples were never used); call `GET /samples`, show a button per `available: true` entry, fetch its `url` with GET, show its `credit` under the result; delete the `DEV_SAMPLES` middleware (it serves an IndicSynth **training** clip); (2) landing example: don't show a real FLEURS speaker labelled "sounds machine-made"; analyse the API's `cloned` sample live on first load (cache in memory), caption it as an AI voice (Indic Parler-TTS); static fallback only when the API is down, regenerated from the post-F23 API (no overlapping windows); (3) ErrorView: `role="alert"` on the message only, not the drop zone; (4) `docs/pitch/one-pager.md`: v2c never saw OmniVoice (drop "saw 651"); v2 noise suppression is 4.1 % cloned / **10.0 %** unsure and browser_mp3 3.6 % / **9.6 %** (15.0 and 17.0 are v1's cloned rates); same OmniVoice fix in `docs/results/f21-results.md`; confirm with the user that the personal email should be public. Retake the 12 screenshots | Antigravity | done |
| A27 | Model display names (Option 4; keep internal IDs `v1`/`v2`/`v2c` and run folders unchanged): `v1` = **Zigard 1**, `v2 (F13)` = **Zigard 2 Preview**, `v2 (current)` = **Zigard 2**, `v2c` = **Zigard 2 Open** (future: **Zigard 2.5**, **Zigard 3**). Update `demo/models.py`, add naming note in `docs/model-card.md`, update `README.md` labels | Antigravity | done |
| F24 | Model display names in backend & web UI (keep internal IDs `v1`/`v2`/`v2c` and run folders unchanged): update `MODELS` labels in `src/zigard/service.py` (`v2` -> `"Zigard 2"`, `v2c` -> `"Zigard 2 Open"`, `v1` -> `"Zigard 1"`) with a test in `tests/test_service.py`, plus `web/` fallback labels (`web/src/lib/copy.ts`) / model picker | Claude Code | done (`feat/web-v2`) |
| A28 | After web v2 (merged 2026-12-04), paste-ready prompt in `docs/superpowers/2026-12-04-antigravity-handover-web-v2.md`: retire `demo/` (+ `uv remove gradio`, demo screenshots, README/AGENTS lines), tidy the last 4 untracked files in `docs/results/assets/`, model card for Zigard 2 / Zigard 2 Open, settle IndicF5 + Lahaja licences, one-pager product names + GitHub contact (no personal email), product names in results docs and notebooks | Antigravity | todo (site approved; all parts can start) |
| F25 | README: Lahaja licence is **CC BY 4.0** (settled from dataset card `## License` & badge; HF YAML tag says `mit`); update the `⏳` in the Data and licences table | Claude Code | todo |
| F14 | Stronger channel noise: street, crowd, low signal, packet loss | Claude Code | backlog |
| F15 | Fine-tune XLS-R's top layers (Mac first, small batches; Colab only if too slow) | Claude Code | backlog |
| F16 | Indian English: Svarah reals (on disk) + English fakes (own generation + MLAAD `fake/en` subset); proposal in the F22 plan | Claude Code | backlog (deferred for deadline; English and browser recordings remain a known limit) |
| F20 | In-the-wild sanity check: score 20–50 publicly posted deepfake-call clips (licence recorded in `data/SOURCES.md`) | Claude Code | backlog |
| A12 | `docs/licences.md`: add FLEURS Hindi (`google/fleurs`, CC BY 4.0, ungated); no speaker ids, relies on FLEURS's train vs dev/test speaker separation | Antigravity | done |
| A8 | Voxtral error analysis: listen to the missed clips, compare length and loudness with caught ones | Antigravity | done |
| A15 | `notebooks/04_false_alarms.ipynb`: which real recordings v1 wrongly flags. Score test + test_unseen reals with `zigard.predict.Predictor.from_run("runs/2026-12-02-xlsr-head-v1")` (single clips and ~60 s same-speaker joins), then break down "likely cloned"/"unsure" by real source (Kathbath/FLEURS), gender, duration, loudness and noise; listen to the top 20 and note patterns | Antigravity | done |
| A16 | `docs/pitch/one-pager.md`: one-page brief for a bank / call-centre pilot: problem, what Zigard does, current honest numbers (v1 + demo check: 12% of 60 s real calls flagged, 100% of unseen-tool fake calls caught), known limits, what F13 changes, data licences (commercial path via v2-commercial). No claims beyond `docs/results/` | Antigravity | done |
| A13 | Results report: before/after table from `runs/2026-12-02-v12-before-after/before_after_wide.csv` (A → B = bit depth; B → C = FLEURS training + 16-bit cache + val-loss stopping, not separated; FLEURS is a seen source for v1) and v1 all-presets numbers from `runs/2026-12-02-xlsr-head-v1/`. Add duration-only control v2 (`data/manifests/duration_control_v2.csv`: test 0.485, test_unseen 0.373). README.md joins the AGENTS.md shared row for this task | Antigravity | done |
| A14 | `docs/licences.md`: write up F13 licence findings (IndicVoices, Lahaja, Chatterbox Multilingual, Indic Parler-TTS, OpenVoice V2, IndicF5), rejected tools, and `v2` / `v2-commercial` + watermark notes | Antigravity | done |

**Product**

| # | Task | Owner | Status |
|---|---|---|---|
| F17 | `zigard.predict(path)`: load the model, return a score | Claude Code | done (`from zigard.predict import predict`; `scripts/predict.py`) |
| F18 | Calibrated output: percentage + verdict (likely real / unsure / likely cloned), thresholds chosen on val | Claude Code | done (`scripts/calibrate.py` → `<run>/calibration.json`, val reals q99/q90) |
| F19 | Long recordings: score 4 s windows, report which parts look fake | Claude Code | done (4 s windows, last window = final 4 s, score = max) |
| A9 | Gradio demo: upload a clip → verdict, score bar, per-chunk timeline | Antigravity | done (`demo/app.py`) |
| A18 | `docs/results/f13-results.md`: F13 results — v1 vs v2 vs v2c on `test_unseen` (clean/g711_mulaw/opus_nb) from `runs/2026-12-03-f13-v1-v2-v2c` and `runs/2026-12-03-{v1,v2,v2c}-on-v3-cached/metrics.csv`, per real source (`metrics_by_real_source.csv`), leave-one-family-out (`runs/2026-12-03-v2-loto/loto.csv`), pseudo-call verdicts (`runs/2026-12-03-pseudo-calls/verdicts.csv`), demo decision (v1 kept). Note: scores come from the feature cache (identical to live evaluate.py, max diff 0.002); heads train on 3 presets | Antigravity | done (`docs/results/f13-results.md`) |
| A19 | `notebooks/f13_compare.ipynb`: point v2/v2c cells at `runs/2026-12-03-xlsr-head-v2` / `-v2c` and the `*-on-v3-cached` runs; add LOTO table and pseudo-call verdict chart | Antigravity | done (`notebooks/f13_compare.ipynb`) |
| A17 | Gradio demo: score-coloured 4 s call timeline (green→red, grey for skipped non-speech) + top 3 most suspicious time ranges (`m:ss–m:ss`) | Antigravity | done (`demo/app.py`) |
| A10 | Model card: training data, known failures (Voxtral, noisy calls), licence limits (CC BY-NC: not for paid use) | Antigravity | done (`v1`) |
| A11 | README with results chart and demo GIF | Antigravity | done (`zigard_v1_results.png` + `zigard_demo.gif`) |

**Later (startup path):** commercially usable training data (IndicSynth and MLAAD are non-commercial); AMR codec (needs an ffmpeg with opencore-amr); live-call scoring; an API for banks and call centres; more Indian languages.
