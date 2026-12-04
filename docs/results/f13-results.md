# Zigard F13 Results (**Zigard 1** `v1` vs **Zigard 2 Preview** `v2` vs **Zigard 2 Open** `v2c`)

**Runs:** [v1 on v3](../../runs/2026-12-03-v1-on-v3-cached) · [v2 on v3](../../runs/2026-12-03-v2-on-v3-cached) · [v2c on v3](../../runs/2026-12-03-v2c-on-v3-cached) · [v2 head](../../runs/2026-12-03-xlsr-head-v2) · [v2c head](../../runs/2026-12-03-xlsr-head-v2c) · [before/after per source](../../runs/2026-12-03-f13-v1-v2-v2c) · [v2 LOTO](../../runs/2026-12-03-v2-loto) · [pseudo calls](../../runs/2026-12-03-pseudo-calls)  
**Previous report (`v1`):** [v1-results.md](v1-results.md) · **Comparison notebook:** [f13_compare.ipynb](../../notebooks/f13_compare.ipynb) · **Licences:** [licences.md](../licences.md)

---

## Executive Summary & Plain Caveats

- **Evaluation source:** Scores come from the frozen XLS-R feature cache (`scripts/score_cached.py` on `data/features/xlsr300m_v3`), verified against live `scripts/evaluate.py` (`max diff 0.002`).
- **Preset scope:** **Zigard 2 Preview** (`v2`, F13) and **Zigard 2 Open** (`v2c`) train and score on **3 channel presets** (`clean`, `g711_mulaw`, `opus_nb`; `val` uses `clean` and `g711_mulaw`).
- **Kept tagged prompts:** **28** generated fake clips in `hindi_v3` contain a spoken `"<unintelligible>"` transcript tag (left in `hindi_v3`; tag stripping applies only to future generation).
- **Target check (`FPR@5%FNR` goal NOT met):** `v2` achieves **`25.11%–38.76%`** `FPR@5%FNR` on `test_unseen` (`v2c`: **`32.53%–46.27%`**), missing the **`<= 5%`** target (primarily due to `mlaad/Voxtral` and conservative calibration across Lahaja accents).
- **Headline gain on `hindi_v3`:** `v2` reduces overall `test_unseen` EER by **`6.39–7.28 pp`** vs. `v1` (`17.22%–18.54%` -> **`9.93%–12.15%`**), cuts held-out `indicf5_own` EER ~4× (`24.29%–25.68%` -> **`5.67%–6.82%`**), and cuts EER on unseen real corpora (`indicvoices` / `lahaja`) from `17.83%–23.51%` (`v1`) to **`7.78%–12.51%`**.
- **Demo decision (Zigard 1 `v1` kept as default):** On `80` `~60 s` `g711_mulaw` pseudo calls, **Zigard 1** (`v1`) flags **`0/20`** real calls (`likely cloned`) and catches **`57/60`** fake calls, whereas **Zigard 2 Preview** (`v2`) flags **`1/20`** real calls (Lahaja) and catches **`55/60`** fake calls (every missed/unsure fake across all models is `mlaad/Voxtral`). Zigard 1 (`v1`) therefore remained the F13 demo default, with Zigard 2 Preview (`v2`) and Zigard 2 Open (`v2c`) selectable.

---

## 1. Dataset (`data/manifests/hindi_v3.csv`)

- **Total:** `36,232` manifest rows (`3,748` speakers), leak check passed; all `16,958` rows from `hindi_v2.csv` retain their original splits.
- **New real corpora:** `indicvoices` (`5,943` kept >= 4 s: `4,152` train, `906` val, `885` test; test mirrored to `test_unseen`) and `lahaja` (`4,398` kept >= 4 s, **`test` / `test_unseen` only**).
- **Split totals (`v2` cached eval):** `train` / `val` (`1,453` real, `987` fake) / `test` (`6,395` real, `1,500` fake) / `test_unseen` (`6,395` mirrored reals, `5,053` held-out fakes).

### Self-Generated Fake Tools (`zigard_gen`)

`0` jobs failed across all four tools; every dropped clip was discarded under the `>= 4 s` post-trim floor.

| Tool | Role | Splits | Generated -> Kept (>= 4 s) | Keep Rate | Licence |
|---|---|---|---:|---:|---|
| `indic_parler` | Description TTS (4 Hindi voices) | `train` / `val` / `test` | `1,000 -> 835` | `83.5%` | Apache-2.0 |
| `chatterbox_mtl` | Zero-shot voice clone (PerTh watermark kept) | `train` / `val` / `test` | `500 -> 423` | `84.6%` | MIT |
| `openvoice_v2` | Tone-colour conversion (`wavmark` watermark kept) | `train` / `val` / `test` | `2,000 -> 1,952` | `97.6%` | MIT |
| `indicf5_own` | Zero-shot voice clone (**HELD OUT**) | `test_unseen` only | `558 -> 440` | `78.9%` | CHECK ([licences.md](../licences.md)) |

---

## 2. `v1` vs. `v2` vs. `v2c` on `hindi_v3` (`runs/2026-12-03-{v1,v2,v2c}-on-v3-cached/metrics.csv`)

| Split | Preset | `n_real` | `n_fake` | `v1` EER (%) | `v2` EER (%) | `v2c` EER (%) | `v1` FPR@5%FNR (%) | `v2` FPR@5%FNR (%) | `v2c` FPR@5%FNR (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test` (seen) | `clean` | 6,395 | 1,500 | 4.21 | **0.33** | 0.40 | 3.50 | **0.00** | 0.02 |
| `test` (seen) | `g711_mulaw` | 6,395 | 1,500 | 4.66 | **0.40** | 0.53 | 3.91 | 0.08 | **0.03** |
| `test` (seen) | `opus_nb` | 6,395 | 1,500 | 5.26 | **0.53** | 0.92 | 5.43 | **0.08** | 0.13 |
| `test_unseen` | `clean` | 6,395 | 5,053 | 17.22 | **9.93** | 11.32 | 54.84 | **25.11** | 32.53 |
| `test_unseen` | `g711_mulaw` | 6,395 | 5,053 | 17.95 | **11.50** | 12.88 | 55.47 | **38.76** | 44.66 |
| `test_unseen` | `opus_nb` | 6,395 | 5,053 | 18.54 | **12.15** | 13.91 | 59.33 | **38.66** | 46.27 |

### Per-Unseen-System `test_unseen` EER (`metrics_by_system.csv`, `%`)

| Held-Out System (`test_unseen`) | `n_fake` | `v1` (`clean / mulaw / opus`) | `v2` (`clean / mulaw / opus`) | `v2c` (`clean / mulaw / opus`) |
|---|---:|---:|---:|---:|
| `freevc24` | 928 | `12.39 / 10.90 / 15.31` | `0.99 / 0.74 / 0.86` | **`0.46 / 0.64 / 0.76`** |
| `mlaad/IndicF5` | 927 | `5.18 / 5.93 / 7.01` | **`0.89 / 1.51 / 1.61`** | `1.30 / 1.83 / 2.27` |
| `mlaad/VoxCPM2` | 939 | `5.42 / 10.00 / 6.83` | **`3.28 / 3.42 / 5.43`** | `8.73 / 8.84 / 10.65` |
| `indicf5_own` *(new F13)* | 440 | `25.68 / 25.03 / 24.29` | **`5.67 / 5.88 / 6.82`** | `9.80 / 9.77 / 11.18` |
| `mlaad/bark` | 891 | `14.04 / 16.18 / 16.82` | **`6.97 / 9.76 / 11.42`** | `8.52 / 10.43 / 14.26` |
| `mlaad/Voxtral` | 928 | `38.13 / 40.00 / 40.51` | **`24.46 / 31.46 / 30.39`** | `25.32 / 32.74 / 31.90` |

---

## 3. Per Real Source (`runs/2026-12-03-f13-v1-v2-v2c/before_after_wide.csv`)

Each source's `test_unseen` real clips paired against all `5,053` `test_unseen` fake clips (`FPR@val_thr` is computed at the validation `5%` fake-miss threshold; `NaN` for `opus_nb` because `val` caches only `clean` and `g711_mulaw`):

| Preset | Real Source (`n_real`) | `v1` EER (%) | `v2` EER (%) | `v2c` EER (%) | `v1` FPR@val_thr (%) | `v2` FPR@val_thr (%) | `v2c` FPR@val_thr (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `clean` | `fleurs` (`413`) | **7.72** | 10.42 | 11.14 | 0.00 | 0.00 | 0.00 |
| `clean` | `indicvoices` (`885`) | 21.13 | **7.78** | 9.93 | 10.73 | **0.00** | **0.00** |
| `clean` | `kathbath` (`699`) | **6.87** | 9.28 | 11.30 | 0.29 | **0.00** | **0.00** |
| `clean` | `lahaja` (`4,398`) | 17.83 | **10.33** | 11.64 | 3.34 | 0.09 | **0.02** |
| `g711_mulaw` | `fleurs` (`413`) | **7.78** | 11.58 | 11.44 | 0.00 | 0.00 | 0.00 |
| `g711_mulaw` | `indicvoices` (`885`) | 22.24 | **9.71** | 11.73 | 12.20 | **0.00** | **0.00** |
| `g711_mulaw` | `kathbath` (`699`) | **7.18** | 10.56 | 12.76 | 0.43 | **0.00** | **0.00** |
| `g711_mulaw` | `lahaja` (`4,398`) | 18.90 | **11.83** | 13.34 | 4.27 | 0.16 | **0.05** |
| `opus_nb` | `fleurs` (`413`) | **8.71** | 12.31 | 12.38 | — | — | — |
| `opus_nb` | `indicvoices` (`885`) | 23.51 | **10.08** | 12.31 | — | — | — |
| `opus_nb` | `kathbath` (`699`) | **7.72** | 10.87 | 14.02 | — | — | — |
| `opus_nb` | `lahaja` (`4,398`) | 19.49 | **12.51** | 14.31 | — | — | — |

On seen-tool `test` (`before_after_wide.csv`), `v2` cuts `indicvoices` EER from `8.47%–9.14%` (`v1`) to **`0.00%–0.46%`**, and unseen `lahaja` EER from `3.93%–5.14%` (`v1`) to **`0.34%–0.60%`** (`v2c`: `0.40%–1.00%`).

---

## 4. Leave-One-Family-Out (`runs/2026-12-03-v2-loto/loto.csv`)

Each row removes one newly added training family from train/val and evaluates that family's `test` fakes against all `6,395` `test` real clips:

| Left-Out Family | `n_real` | `n_fake` | Preset | EER (%) | FPR@5%FNR (%) |
|---|---:|---:|---|---:|---:|
| `chatterbox_mtl` | 6,395 | 64 | `clean` | 6.10 | 5.96 |
| `chatterbox_mtl` | 6,395 | 64 | `g711_mulaw` | 6.25 | 6.27 |
| `chatterbox_mtl` | 6,395 | 64 | `opus_nb` | 6.40 | 16.76 |
| `indic_parler` | 6,395 | 118 | `clean` | 0.11 | 0.00 |
| `indic_parler` | 6,395 | 118 | `g711_mulaw` | 0.67 | 0.08 |
| `indic_parler` | 6,395 | 118 | `opus_nb` | 0.80 | 0.13 |
| `openvoice_v2` | 6,395 | 294 | `clean` | 1.02 | 0.06 |
| `openvoice_v2` | 6,395 | 294 | `g711_mulaw` | 0.96 | 0.14 |
| `openvoice_v2` | 6,395 | 294 | `opus_nb` | 2.38 | 0.61 |

- **Watermark takeaway:** Neither `chatterbox_mtl` (PerTh watermark kept) nor `openvoice_v2` (`wavmark` watermark kept) collapses to chance when removed from training — `v2` still detects unseen `openvoice_v2` at `0.96%–2.38%` EER and unseen `chatterbox_mtl` at `6.10%–6.40%` EER.

---

## 5. Pseudo-Call Demo Check (`runs/2026-12-03-pseudo-calls/verdicts.csv`)

`80` speaker/system-consistent `~60 s` calls passed through `g711_mulaw` and scored window-by-window with each model's own `calibration.json` (`10` calls per group):

| Model | Real Calls (`20` total) `cloned / unsure / real` | Real Breakdown (`kathbath` / `lahaja`) | Fake Calls (`60` total) `cloned / unsure / real` | Fake Misses / Unsure Breakdown |
|---|---|---|---|---|
| `v1` | **`0 / 9 / 11`** | `kathbath`: `0/4/6` · `lahaja`: `0/5/5` | **`57 / 3 / 0`** | `mlaad/Voxtral`: `7` cloned, `3` unsure (`50/50` other 5 tools) |
| `v2` | **`1 / 2 / 17`** | `kathbath`: `0/1/9` · `lahaja`: `1/1/8` | **`55 / 3 / 2`** | `mlaad/Voxtral`: `5` cloned, `3` unsure, `2` real (`50/50` other 5 tools) |
| `v2c` | **`0 / 0 / 20`** | `kathbath`: `0/0/10` · `lahaja`: `0/0/10` | **`54 / 4 / 2`** | `mlaad/Voxtral`: `4` cloned, `4` unsure, `2` real (`50/50` other 5 tools) |

### Demo Decision

Keep **Zigard 1** (`v1`) as the default in `demo/models.py` (the Gradio demo was retired on 2026-12-04; use the website: run the API with `uv run uvicorn zigard.service:app --port 8000` and the website with `cd web && npm install && npm run dev`, then open http://localhost:5173): Zigard 1 (`v1`) produces `0/20` real-call false alarms (`likely cloned`) and catches `57/60` (`0/60` `likely real` misses) on whole-call audio, whereas Zigard 2 Preview (`v2`) raises `1/20` false alarm on Lahaja and drops to `55/60` fake catches (Zigard 2 Open `v2c`: `0/20` false alarms and `54/60` fake catches, useful as an optional commercial preview in the demo dropdown).
