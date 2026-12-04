# Zigard F21 Results (**Zigard 2** `v2` — Voxtral into Training, OmniVoice Held Out — `hindi_v4`)

**Runs:** [Zigard 2 (`v2new`) head](../../runs/2026-12-03-xlsr-head-v2-v4) · [Zigard 2 Open (`v2c`) head (`v4`)](../../runs/2026-12-03-xlsr-head-v2c-v4) · [Zigard 2 Open (`v2c`) head (`v3`, byte-identical weights)](../../runs/2026-12-03-xlsr-head-v2c) · [never-seen Voxtral LOTO](../../runs/2026-12-03-v2-v4-loto-voxtral/loto.csv) · [fair 4-head comparison](../../runs/2026-12-03-f21-compare) · [pseudo calls](../../runs/2026-12-03-f21-pseudo-calls)  
**Plan & Ledger:** [2026-12-03-zigard-f21-voxtral-into-training.md](../superpowers/plans/2026-12-03-zigard-f21-voxtral-into-training.md) · **Previous report (`F13`):** [f13-results.md](f13-results.md) · **Model card:** [model-card.md](../model-card.md)

---

## Executive Summary & Plain Caveats

- **`v4` `test_unseen` is easier than `v3`'s (do not compare `v3` and `v4` unseen numbers directly):** Moving `mlaad/Voxtral` (the hardest held-out tool) out of `test_unseen` and replacing it with `mlaad/OmniVoice` (`0.47%–1.12%` EER when never seen) lowers `test_unseen` difficulty (**Zigard 1** `v1`: `17.22%–18.54%` on `v3` vs. `10.86%–12.48%` on `v4`). Fair cross-head `test_unseen` numbers exclude `mlaad/OmniVoice` (`4,125` fakes) because **Zigard 1** (`v1`) and **Zigard 2 Preview** (`v2old`, F13) trained on `651` of its `802` clips (**Zigard 2 Open** `v2c` excludes MLAAD entirely); `mlaad/OmniVoice` is reported separately.
- **Voxtral's `~0%` EER is for a tool Zigard 2 (`v2new`) trained on:** On `v4` `test`, **Zigard 2** (`v2new`) achieves **`0.00% / 0.07% / 0.52%`** EER and **`10/10`** pseudo-call catches on `mlaad/Voxtral` across unseen MLAAD text groups (which are not distinct human speakers, so this measures recognition of Voxtral rather than generalisation to unknown tools). When `mlaad/Voxtral` is **never seen** ([runs/2026-12-03-v2-v4-loto-voxtral/loto.csv](../../runs/2026-12-03-v2-v4-loto-voxtral/loto.csv)), EER is still **`26%–39%`** (**`26.38% / 37.36% / 38.93%`**, `FPR@5%FNR` `59.09% / 82.46% / 84.83%`) — new tools like Voxtral would still slip through.
- **Known regression on `indicf5_own`:** Held-out `indicf5_own` EER rises from `5.67%–6.82%` (Zigard 2 Preview `v2old`) to **`7.94%–8.63%`** (Zigard 2 `v2new`, `8.20% / 7.94% / 8.63%`; `FPR@5%FNR` `12.43% / 10.02% / 11.79%`; across seeds `1–2`: `7.5%–10.2%`), though all **`10/10` pseudo fake calls** on `indicf5_own` are still caught.
- **Demo switch rule passed (switched to Zigard 2 `v2new`):** On `90` `~60 s` `g711_mulaw` pseudo calls, Zigard 2 (`v2new`) flags **`0/20`** real calls as `likely cloned` (and `0/20` `unsure`; worst real call `87.31%`) while catching **`70/70` (`100%`)** fake calls, meeting both criteria (`<=` Zigard 1's `0/20` false alarms and `>= 95%` fake catches). **Sample-size caveat:** only `20` real calls were tested, so `0/20` false alarms still allows up to `~14%` false-alarm rate at the call level (95% upper bound, matching `v1`). The Gradio demo default in `demo/models.py` switches to **Zigard 2** (`runs/2026-12-03-xlsr-head-v2-v4`) (the Gradio demo was retired on 2026-12-04; use the website: run the API with `uv run uvicorn zigard.service:app --port 8000` and the website with `cd web && npm install && npm run dev`, then open http://localhost:5173).
- **Zigard 2 Open (`v2c`) is unchanged (still cannot learn Voxtral):** Retraining `v2c` on `v4` produced byte-identical weights (`head.pt` SHA-256 `26278283ce2f...`) because `--commercial-only` excludes MLAAD; Zigard 2 Open cannot learn Voxtral while MLAAD stays `CC BY-NC`. Evaluation scores come from frozen XLS-R features (`data/features/xlsr300m_v4`; moved clips copied cross-split from `xlsr300m_v3`, live re-encode diff `<= 0.007`), on `3` presets (`clean`, `g711_mulaw`, `opus_nb`; `val` uses `clean`, `g711_mulaw`).

---

## 1. Dataset & Cache Changes (`hindi_v3` → `hindi_v4`)

`data/manifests/hindi_v4.csv` (`36,232` rows, `3,748` speakers, leak check passed) was resplit deterministically from `hindi_v3.csv` by swapping only two MLAAD systems (`28,107` other paths unchanged; resplitting with the `v3` held-out list reproduces `hindi_v3.csv` identically):

| System | Role change (`v3` → `v4`) | `train` | `val` | `test` | `test_unseen` | Total |
|---|---|---:|---:|---:|---:|---:|
| `mlaad/Voxtral` | Held out → **Seen (speaker/group-split)** | `644` | `102` | `182` | `0` *(was 928)* | `928` |
| `mlaad/OmniVoice` | Seen → **Held out** | `0` *(was 562)* | `0` *(was 89)* | `0` *(was 151)* | `802` | `802` |
| **All rows (`hindi_v4`)** | Real + Fake totals | `14,531` (`8,605 / 5,926`) | `2,453` (`1,453 / 1,000`) | `7,926` (`6,395 / 1,531`) | `11,322` (`6,395 / 4,927`) | `36,232` |

- `data/features/xlsr300m_v4` was built in ~`90 s` by copying cached noise-free features from `xlsr300m_v3` across splits and freshly encoding only `89` `mlaad/OmniVoice` ex-`val` clips for `opus_nb` (`0` failed).
- **Calibration (`runs/2026-12-03-xlsr-head-v2-v4/calibration.json`):** Fitted strictly on `val` reals (`1,453` clips, `g711_mulaw` only): `window_cloned_threshold = -3.6289`, `window_unsure_threshold = -10.9305`.

---

## 2. Fair 4-Head Comparison (`runs/2026-12-03-f21-compare/overall.csv`)

![Zigard F21 fair 4-head comparison and per-tool G.711 μ-law EER breakdown](assets/zigard_v2_results.png)

Models compared on `data/manifests/hindi_v4.csv`:
- **Zigard 1 (`v1`):** `runs/2026-12-02-xlsr-head-v1` (trained on `hindi_v2`)
- **Zigard 2 Preview (`v2old`, F13):** `runs/2026-12-03-xlsr-head-v2` (trained on `hindi_v3` without Voxtral, saw `OmniVoice`)
- **Zigard 2 (`v2new`, F21 default):** `runs/2026-12-03-xlsr-head-v2-v4` (trained on `hindi_v4` with Voxtral, never saw `OmniVoice`)
- **Zigard 2 Open (`v2c`):** `runs/2026-12-03-xlsr-head-v2c-v4` (commercial-only; `head.pt` byte-identical to F13 `v2c`)

| Split (`subset`) | Preset | `n_real / n_fake` | `v1` EER (%) | `v2old` EER (%) | `v2new` EER (%) | `v2c` EER (%) | `v2new` FPR@5%FNR (%) | `v2old` FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `val` (`all`) | `clean` | `1,453 / 1,000` | 10.19 | 4.81 | **0.20** | 5.30 | **0.00** | 2.20 |
| `val` (`all`) | `g711_mulaw` | `1,453 / 1,000` | 10.60 | 5.18 | **0.29** | 5.91 | **0.00** | 6.06 |
| `test` (`all`, incl. Voxtral) | `clean` | `6,395 / 1,531` | 10.06 | 6.07 | **0.07** | 6.27 | **0.00** | 12.59 |
| `test` (`all`, incl. Voxtral) | `g711_mulaw` | `6,395 / 1,531` | 10.71 | 6.79 | **0.14** | 7.25 | **0.00** | 22.44 |
| `test` (`all`, incl. Voxtral) | `opus_nb` | `6,395 / 1,531` | 10.83 | 6.66 | **0.39** | 7.25 | **0.00** | 20.47 |
| **`test_unseen` (`excl. OmniVoice`)** | `clean` | `6,395 / 4,125` | 11.81 | 3.91 | **3.39** | 6.01 | **2.00** | 2.78 |
| **`test_unseen` (`excl. OmniVoice`)** | `g711_mulaw` | `6,395 / 4,125` | 12.85 | 4.70 | **3.64** | 6.74 | **2.33** | 4.11 |
| **`test_unseen` (`excl. OmniVoice`)** | `opus_nb` | `6,395 / 4,125` | 13.60 | 5.82 | **4.63** | 8.68 | **4.22** | 7.05 |
| `test_unseen` (`all`, incl. OmniVoice) | `clean` | `6,395 / 4,927` | 10.86 | 3.51 | **3.02** | 5.30 | **1.59** | 2.33 |
| `test_unseen` (`all`, incl. OmniVoice) | `g711_mulaw` | `6,395 / 4,927` | 11.77 | 4.16 | **3.27** | 6.11 | **2.00** | 3.00 |
| `test_unseen` (`all`, incl. OmniVoice) | `opus_nb` | `6,395 / 4,927` | 12.48 | 5.30 | **4.22** | 7.96 | **3.25** | 5.71 |

Across 3 training seeds (`0 / 1 / 2`, scratch check noted in the plan ledger), `v2new` fair `test_unseen` EER ranged `3.25%–4.99%` and Voxtral `test` stayed `<= 0.55%`.

---

## 3. Never-Seen Voxtral (LOTO) & Per-System Breakdown

From [runs/2026-12-03-v2-v4-loto-voxtral/loto.csv](../../runs/2026-12-03-v2-v4-loto-voxtral/loto.csv) and [runs/2026-12-03-f21-compare/by_system.csv](../../runs/2026-12-03-f21-compare/by_system.csv) (`clean / g711_mulaw / opus_nb`):

| System | Split & Seen Status | `n_fake` | `v1` EER (%) | `v2old` EER (%) | `v2new` EER (%) | `v2c` EER (%) |
|---|---|---:|---:|---:|---:|---:|
| **`mlaad/Voxtral` (LOTO, never seen)** | `test` (head trained on `hindi_v4` excl. Voxtral) | `182` | — | — | **`26.38 / 37.36 / 38.93`** *(FPR@FNR5: 59.09 / 82.46 / 84.83)* | — |
| **`mlaad/Voxtral` (main heads)** | `test` (**seen by `v2new` only**; unseen by others) | `182` | `38.02 / 39.60 / 40.63` | `24.18 / 32.29 / 30.74` | **`0.00 / 0.07 / 0.52`** | `25.82 / 34.60 / 33.04` |
| **`mlaad/OmniVoice`** | `test_unseen` (unseen by `v2new` and `v2c`; seen by `v1` and `v2old`) | `802` | `1.52 / 1.88 / 2.86` | `0.24 / 0.23 / 0.37` | **`0.47 / 0.63 / 1.12`** | `1.37 / 2.00 / 2.87` |
| `freevc24` | `test_unseen` (unseen by all) | `928` | `12.39 / 10.90 / 15.31` | `0.99 / 0.74 / 0.86` | `0.54 / 0.43 / 0.64` | **`0.46`** `/ 0.64 / 0.76` |
| `mlaad/IndicF5` | `test_unseen` (unseen by all) | `927` | `5.18 / 5.93 / 7.01` | `0.88 / 1.51 / 1.61` | **`0.76 / 1.07 / 1.39`** | `1.30 / 1.83 / 2.27` |
| **`indicf5_own` *(regression)*** | `test_unseen` (unseen by all) | `440` | `25.68 / 25.03 / 24.29` | **`5.67 / 5.88 / 6.82`** | `8.20 / 7.94 / 8.63` | `9.80 / 9.77 / 11.18` |
| `mlaad/VoxCPM2` | `test_unseen` (unseen by all) | `939` | `5.42 / 10.00 / 6.83` | `3.28 / 3.42 / 5.43` | **`2.44 / 3.18 / 4.14`** | `8.73 / 8.84 / 10.65` |
| `mlaad/bark` | `test_unseen` (unseen by all) | `891` | `14.04 / 16.18 / 16.82` | `6.97 / 9.76 / 11.42` | **`4.04 / 4.83 / 6.85`** | `8.52 / 10.43 / 14.26` |

- **Other `test` (seen) tools on `v2new`:** `chatterbox_mtl` (`64` clips) gets `0.08% / 0.06% / 1.47%` EER, `openvoice_v2` (`294`) `0.00% / 0.34% / 0.39%`, `xtts_v2` (`192`) `0.00% / 0.07% / 0.52%`, and all other seen systems (`indic_parler`, `mlaad/Indri-TTS-0.1`, `mlaad/Ringg Squirrel TTS v1.0`, `mlaad/Veena`, `mlaad/xtts_v2`) are `<= 0.03%` across all 3 presets.
- **Why `indicf5_own` regressed while `mlaad/IndicF5` improved:** Unknown; across extra `v2new` seeds (`1` and `2`), `indicf5_own` sits at `7.5%–10.2%` EER (`FPR@5%FNR` on seed `0`: `12.43% / 10.02% / 11.79%`).

---

## 4. Per Real Source (`runs/2026-12-03-f21-compare/by_real_source.csv`)

Each source's `test_unseen` real clips paired against the `4,125` fair `test_unseen` fake clips (`excl. mlaad/OmniVoice`; `FPR@val_thr` uses each model's `val` 5%-FNR threshold, missing for `opus_nb` because `val` has no `opus_nb` cache):

| Preset | Real Source (`n_real`) | `v1` EER (%) | `v2old` EER (%) | `v2new` EER (%) | `v2c` EER (%) | `v1 / v2old / v2new / v2c` FPR@val_thr (%) |
|---|---|---:|---:|---:|---:|---:|
| `clean` | `fleurs` (`413`) | 7.72 | 4.14 | **3.88** | 6.27 | `4.12 / 5.57 / 0.00 / 6.78` |
| `clean` | `indicvoices` (`885`) | 16.27 | **2.83** | 2.84 | 5.11 | `36.38 / 2.15 / 0.00 / 4.07` |
| `clean` | `kathbath` (`699`) | 3.59 | 4.44 | **3.41** | 5.89 | `3.29 / 5.29 / 0.00 / 5.87` |
| `clean` | `lahaja` (`4,398`) | 12.41 | 4.02 | **3.41** | 6.16 | `34.04 / 5.18 / 0.00 / 6.55` |
| `g711_mulaw` | `fleurs` (`413`) | **3.63** | 4.78 | 3.89 | 6.30 | `3.15 / 10.17 / 0.00 / 7.99` |
| `g711_mulaw` | `indicvoices` (`885`) | 17.30 | 3.38 | **2.94** | 5.96 | `39.10 / 5.08 / 0.00 / 9.15` |
| `g711_mulaw` | `kathbath` (`699`) | 3.86 | 3.71 | **3.16** | 6.00 | `3.58 / 5.87 / 0.00 / 11.73` |
| `g711_mulaw` | `lahaja` (`4,398`) | 13.46 | 4.97 | **3.78** | 6.98 | `36.63 / 12.05 / 0.00 / 13.60` |
| `opus_nb` | `fleurs` (`413`) | **4.12** | 6.06 | 5.09 | 7.27 | `—` |
| `opus_nb` | `indicvoices` (`885`) | 18.87 | 4.29 | **3.84** | 7.46 | `—` |
| `opus_nb` | `kathbath` (`699`) | **4.13** | 4.58 | 4.29 | 8.73 | `—` |
| `opus_nb` | `lahaja` (`4,398`) | 14.06 | 6.30 | **4.75** | 9.07 | `—` |

Notice `v2new` achieves `0.00%` `FPR@val_thr` across all four real sources (including unseen `lahaja`) at its `val` 5%-FNR threshold under both `clean` and `g711_mulaw`.

---

## 5. Pseudo-Call Demo Check (`runs/2026-12-03-f21-pseudo-calls/verdicts.csv`)

`90` speaker/system-consistent `~60 s` calls passed through `g711_mulaw` (`10` calls per group across `2` real corpora and `7` fake systems, taking `mlaad/Voxtral` from its `v4` `test` split):

| Model | Real Calls (`20` total) `cloned / unsure / real` | Real Breakdown (`kathbath` / `lahaja`) | Fake Calls (`70` total) `cloned / unsure / real` | Fake Misses / Unsure Breakdown |
|---|---|---|---|---|
| `v1` | `0 / 9 / 11` *(max 98.45%)* | `kathbath`: `0/4/6` · `lahaja`: `0/5/5` | `68 / 2 / 0` | `mlaad/Voxtral`: `8` cloned, `2` unsure (`60/60` other 6 tools) |
| `v2old` (F13) | `1 / 2 / 17` *(max 99.96%)* | `kathbath`: `0/1/9` · `lahaja`: `1/1/8` | `66 / 3 / 1` | `mlaad/Voxtral`: `6` cloned, `3` unsure, `1` real (`60/60` other 6 tools) |
| `v2c` | **`0 / 0 / 20`** *(max 88.91%)* | `kathbath`: `0/0/10` · `lahaja`: `0/0/10` | `65 / 3 / 2` | `mlaad/Voxtral`: `5` cloned, `3` unsure, `2` real (`60/60` other 6 tools) |
| **`v2new` (F21)** | **`0 / 0 / 20`** *(max 87.31%)* | `kathbath`: `0/0/10` · `lahaja`: `0/0/10` | **`70 / 0 / 0`** *(min 100.0%)* | **`0` misses / `0` unsures** (`10/10` on `mlaad/Voxtral` and all 6 held-out tools) |

### Demo Switch Decision

The F21 switch rule (`new v2` `likely cloned` real calls `<= v1`'s and `>= 95%` of fake calls caught as `likely cloned`) passed (`0/20` real false alarms vs. `0/20` for Zigard 1 `v1`, and `70/70 = 100%` fake catches). `demo/models.py` switches the default demo model to **Zigard 2** (`v2new`, `runs/2026-12-03-xlsr-head-v2-v4`), keeping **Zigard 2 Open** (`v2c`), **Zigard 1** (`v1`), and **Zigard 2 Preview** (`v2` F13) selectable (the Gradio demo was retired on 2026-12-04; use the website: run the API with `uv run uvicorn zigard.service:app --port 8000` and the website with `cd web && npm install && npm run dev`, then open http://localhost:5173). Note that observing `0/20` false alarms on `20` real calls still allows a call-level false-alarm rate up to `~14%` (95% upper bound, matching `v1`'s sample uncertainty).
