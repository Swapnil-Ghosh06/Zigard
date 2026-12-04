# Zigard 1 (`v1`) — Second Real-Source & Before/After Results (`F10` + `F12`)

**Runs:** [runs/2026-12-02-xlsr-head-v1](../../runs/2026-12-02-xlsr-head-v1) · [runs/2026-12-02-zigard-v0-pp1](../../runs/2026-12-02-zigard-v0-pp1) (Run A) · [runs/2026-12-02-zigard-v0-pp2](../../runs/2026-12-02-zigard-v0-pp2) (Run B) · [runs/2026-12-02-zigard-v1-pp2](../../runs/2026-12-02-zigard-v1-pp2) (Run C) · [runs/2026-12-02-v12-before-after](../../runs/2026-12-02-v12-before-after)  
**Previous report (v0):** [docs/results/first-results.md](first-results.md) · **Model card:** [docs/model-card.md](../model-card.md) · **Licences:** [docs/licences.md](../licences.md)

---

## Key Findings

1. **Headline (`test_unseen` down `0.2–2.7 pp`, seen-tool `test` under `0.5%` everywhere):** Comparing Run B (`v0-pp2`) to Run C (`v1-pp2`) in [before_after_wide.csv](../../runs/2026-12-02-v12-before-after/before_after_wide.csv), `test_unseen` EER fell by **`0.17–2.72 pp`** (`0.2–2.7 pp`) across every `preset × real source` slice (`0.03–2.72 pp` vs. Run A). On seen tools (`test`), EER is **under `0.5%` everywhere** in `before_after_wide.csv` (**`0.00%–0.41%`**) and across all clean and standard codec presets in [xlsr-head-v1/metrics.csv](../../runs/2026-12-02-xlsr-head-v1/metrics.csv) (**`0.28%–0.38%`**), rising slightly to **`0.70%`** only under noisy G.711 (`g711_mulaw_noisy`, 15 dB SNR).
2. **`A → B` rules out the 24-bit vs. 16-bit cue:** Run A (`v0-pp1`, `PREPROCESS_VERSION = 1`) → Run B (`v0-pp2`, `PREPROCESS_VERSION = 2`) changes **only bit depth** (quantising every clip to 16-bit via `quantize_16bit` before resampling). Across all 18 `split × preset × source` rows, EER moved by **`≤ 0.273 pp` (`≤ 0.3 pp`)** (`0.000 pp` on every FLEURS row; max `+0.273 pp` on `test_unseen / opus_nb / kathbath`, and `0.276 pp` max overall), so the 24-bit real vs. 16-bit fake cue is **ruled out**.
3. **`B → C` bundles three changes (NOT separated):** Run B (`v0-pp2`) → Run C (`v1-pp2`) changes three things together:
   - adding **FLEURS (`hi_in`)** real clips to training (`hindi_v2.csv`),
   - rebuilding the **16-bit XLS-R feature cache** (`PREPROCESS_VERSION = 2`), and
   - **validation-loss early stopping** (best checkpoint at epoch `3`, `val_loss = 0.002108`, `val_eer = 0.00%`, stopping after epoch `8`).
   Their individual effects are **not separated** in this comparison.
4. **FLEURS is a seen source for Zigard 1 (`v1`):** For `v0` (Runs A and B), FLEURS was an **unseen** real corpus; for Zigard 1 (`v1`, Run C), FLEURS (`2,104` train clips, `234` val clips) is a **seen** real source alongside Kathbath. The larger `test_unseen` reduction on FLEURS reals (**`-1.75` to `-2.72 pp`**) than on Kathbath reals (**`-0.17` to `-0.86 pp`**) is therefore **partly expected**. Even so, `v1` also improves on Kathbath across every codec and narrows the `test_unseen` FLEURS − Kathbath gap from `2.34–2.58 pp` (Run B) to `0.43–0.76 pp` (Run C).
5. **Duration-only control (`duration_control_v2.csv`):** Using trimmed clip length alone yields **`48.55%` EER (`0.485`, `n = 2,136`)** on `test` and **`37.26%` EER (`0.373`, `n = 5,725`)** on `test_unseen`, showing clip length is **at most a weak cue** (even before onset-aligned 4 s cropping).

---

## Dataset Setup (`data/manifests/hindi_v2.csv`)

- **Total:** `16,958` manifest rows / `15,846` unique clips (`699` Kathbath + `413` FLEURS = `1,112` `test` reals also evaluated in `test_unseen`), with `0` failed clips across all evaluations (`n_failed = 0`).
- **Real (`bonafide`):** Kathbath (`3,361` unique: `2,349` train, `313` val, `699` test) + Google FLEURS `hi_in` (`2,751` unique: `2,104` train, `234` val, `413` test).
- **Fake (`9,734` unique):** Same seen and held-out cloning systems as `v0` (`1,855` IndicSynth + `7,879` MLAAD v9).

---

## Before / After Comparison (`before_after_wide.csv`, `hindi_v2.csv`)

- **Run A (`v0-pp1`):** `v0` head on `hindi_v2.csv` with `PREPROCESS_VERSION = 1` (pre-16-bit rounding).
- **Run B (`v0-pp2`):** `v0` head on `hindi_v2.csv` with `PREPROCESS_VERSION = 2` (16-bit quantisation only).
- **Run C (`v1-pp2`):** Retrained Zigard 1 (`v1`) head on `hindi_v2.csv` with 16-bit cache + FLEURS training + `val_loss` early stopping.

| Split | Preset | Real Source | Run A `v0-pp1` EER (%) | Run B `v0-pp2` EER (%) | Run C `v1-pp2` EER (%) | Δ `A → B` (pp) | Δ `B → C` (pp) | Δ `A → C` (pp) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `val` | `clean` | `fleurs` | 0.00 | 0.00 | **0.00** | +0.000 | +0.00 | +0.00 |
| `val` | `clean` | `kathbath` | 0.00 | 0.00 | **0.00** | +0.000 | +0.00 | +0.00 |
| `val` | `g711_mulaw` | `fleurs` | 0.41 | 0.41 | **0.00** | +0.000 | -0.41 | -0.41 |
| `val` | `g711_mulaw` | `kathbath` | 0.00 | 0.00 | **0.00** | +0.000 | +0.00 | +0.00 |
| `val` | `opus_nb` | `fleurs` | 0.41 | 0.41 | **0.10** | +0.000 | -0.31 | -0.31 |
| `val` | `opus_nb` | `kathbath` | 0.00 | 0.00 | **0.00** | +0.000 | +0.00 | +0.00 |
| `test` | `clean` | `fleurs` | 0.27 | 0.27 | **0.00** | +0.000 | -0.27 | -0.27 |
| `test` | `clean` | `kathbath` | 0.70 | 0.70 | **0.41** | +0.000 | -0.29 | -0.29 |
| `test` | `g711_mulaw` | `fleurs` | 0.22 | 0.22 | **0.05** | +0.000 | -0.17 | -0.17 |
| `test` | `g711_mulaw` | `kathbath` | 0.70 | 0.87 | **0.41** | +0.169 | -0.46 | -0.29 |
| `test` | `opus_nb` | `fleurs` | 0.49 | 0.49 | **0.22** | +0.000 | -0.27 | -0.27 |
| `test` | `opus_nb` | `kathbath` | 0.70 | 0.58 | **0.41** | -0.120 | -0.17 | -0.29 |
| `test_unseen` | `clean` | `fleurs` | 9.20 | 9.20 | **7.45** | +0.000 | **-1.75** | **-1.75** |
| `test_unseen` | `clean` | `kathbath` | 6.72 | 6.86 | **6.69** | +0.137 | **-0.17** | **-0.03** |
| `test_unseen` | `g711_mulaw` | `fleurs` | 10.46 | 10.46 | **7.74** | +0.000 | **-2.72** | **-2.72** |
| `test_unseen` | `g711_mulaw` | `kathbath` | 7.98 | 8.02 | **7.15** | +0.033 | **-0.86** | **-0.83** |
| `test_unseen` | `opus_nb` | `fleurs` | 11.14 | 11.14 | **8.49** | +0.000 | **-2.65** | **-2.65** |
| `test_unseen` | `opus_nb` | `kathbath` | 8.29 | 8.56 | **7.72** | +0.273 | **-0.84** | **-0.57** |

- **`FPR@val_threshold`** in [before_after_wide.csv](../../runs/2026-12-02-v12-before-after/before_after_wide.csv) is `0.00%` (`0.0`) across every row for A, B, and C (since `val` real scores stay cleanly separated from seen-tool `val` fakes; `FPR@5%FNR` on `test_unseen` drops from `16.95%–29.06%` on FLEURS in Run B to `12.35%–16.22%` in Run C, per [before_after.csv](../../runs/2026-12-02-v12-before-after/before_after.csv)).
- **Combined `hindi_v2` overall (`metrics.csv` on `n_real = 1,112`):** `test_unseen` EER moves from `7.80% / 9.43% / 9.61%` (Run A) and `7.90% / 9.45% / 9.34%` (Run B) to **`7.12% / 7.48% / 8.09%`** (Run C) for `clean` / `g711_mulaw` / `opus_nb`.

---

## Zigard 1 (`v1`) Across All 6 Phone Presets (`runs/2026-12-02-xlsr-head-v1/metrics.csv`)

Evaluated on `data/manifests/hindi_v2.csv` (`n_real = 1,112` Kathbath + FLEURS; `n_fake = 1,024` `test` / `4,613` `test_unseen`):

| Split | Preset | `n_real` | `n_fake` | `v1` EER (%) | `v1` FPR@5%FNR (%) | `v0` EER on `hindi_v1` (%) |
|---|---|---:|---:|---:|---:|---:|
| `test` (seen) | `clean` | 1112 | 1024 | **0.28** | 0.00 | 0.70 |
| `test` (seen) | `g711_alaw` | 1112 | 1024 | **0.38** | 0.00 | 0.58 |
| `test` (seen) | `g711_mulaw` | 1112 | 1024 | **0.28** | 0.00 | 0.70 |
| `test` (seen) | `g722` | 1112 | 1024 | **0.28** | 0.00 | 0.87 |
| `test` (seen) | `opus_nb` | 1112 | 1024 | **0.28** | 0.00 | 0.70 |
| `test` (seen) | `g711_mulaw_noisy` | 1112 | 1024 | **0.70** | 0.00 | 1.16 |
| `test` (seen) | **Phone-channel mean (5 codecs)** | 1112 | 1024 | **0.38** | **0.00** | 0.80 |
| `test_unseen` | `clean` | 1112 | 4613 | **7.12** | 10.52 | 6.72 |
| `test_unseen` | `g711_alaw` | 1112 | 4613 | **7.55** | 12.41 | 7.98 |
| `test_unseen` | `g711_mulaw` | 1112 | 4613 | **7.48** | 11.96 | 7.98 |
| `test_unseen` | `g722` | 1112 | 4613 | **6.91** | 10.16 | 7.18 |
| `test_unseen` | `opus_nb` | 1112 | 4613 | **8.09** | 13.40 | 8.29 |
| `test_unseen` | `g711_mulaw_noisy` | 1112 | 4613 | **8.00** | 13.22 | 10.73 |
| `test_unseen` | **Phone-channel mean (5 codecs)** | 1112 | 4613 | **7.61** | **12.23** | 8.43 |

*(Note: the `v0` reference column in the table above was evaluated on `hindi_v1.csv` with `699` Kathbath real clips, whereas `v1` is evaluated on `hindi_v2.csv` with `1,112` Kathbath + FLEURS real clips; see the before/after table above for matched `hindi_v2.csv` comparisons.)*

### Per-Unseen-System EER (`runs/2026-12-02-xlsr-head-v1/metrics_by_system.csv`)

| System (`test_unseen`, sorted hardest-first) | `n_real` | `n_fake` | `v1` Phone Mean EER (%) | `v0` Phone Mean EER (`hindi_v1`, %) | `v1` `clean` EER (%) | Worst Preset (`v1`) | Worst EER (%) |
|---|---:|---:|---:|---:|---:|---|---:|
| `mlaad/Voxtral` | 1112 | 928 | **15.81** | 17.52 | 14.95 | `opus_nb` | 17.11 |
| `mlaad/tts_models_multilingual_multi-dataset_bark` | 1112 | 891 | **6.00** | 8.72 | 5.14 | `g722` | 6.64 |
| `freevc24` | 1112 | 928 | **2.86** | 3.61 | 2.26 | `g711_mulaw_noisy` | 4.21 |
| `mlaad/VoxCPM2` | 1112 | 939 | **2.14** | 2.87 | 1.07 | `g711_mulaw_noisy` | 2.78 |
| `mlaad/IndicF5` | 1112 | 927 | **1.44** | 1.92 | 0.98 | `g711_mulaw` | 1.62 |

- **Noisy channel gain:** On `g711_mulaw_noisy` (`test_unseen`), overall EER improved from **`10.73%`** (`v0` on `hindi_v1`) to **`8.00%`** (`v1` on `hindi_v2`), with `FPR@5%FNR` halving from **`24.89%`** to **`13.22%`**.
- **`mlaad/Voxtral` remains the primary bottleneck:** `15.81%` phone-channel mean EER (`24.46%–35.79%` `FPR@5%FNR` across presets).

---

## Duration-Only Sanity Control (`data/manifests/duration_control_v2.csv`)

| Split | `n` | Duration-Only EER | Meaning |
|---|---:|---:|---|
| `test` | 2,136 | **48.55%** (`0.485`) | Near chance (vs. `38.65%` on `hindi_v1`); adding FLEURS reals eliminated most of the seen-split duration imbalance. |
| `test_unseen` | 5,725 | **37.26%** (`0.373`) | Weak cue at best (vs. `29.16%` on `hindi_v1`), and Zigard operates on onset-aligned 4 s crops rather than raw clip duration (`7.61%` phone mean EER). |

---

## Training & Layer Weights (`runs/2026-12-02-xlsr-head-v1/`)

- **Best checkpoint (`history.csv`):** **Epoch `3`** (`val_loss = 0.002108`, `val_eer = 0.00%`, `train_loss = 0.005304`; training continued through epoch `8` before `patience = 5` early stopping triggered).
- **Top weighted XLS-R hidden states (`layer_weights.json`):** Layer `9` (`0.0442`), Layer `10` (`0.0441`), Layer `8` (`0.0440`), Layer `11` (`0.0439`). Weights remain gently peaked around middle Transformer layers (`0.0374–0.0442` vs. uniform `0.0400`).
