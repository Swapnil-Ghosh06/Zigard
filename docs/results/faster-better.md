# Faster & Better 300M Experiments (`F40`–`F42`)

**Status:** Research preview only. **None of `F40`, `F41`, or `F42` was released.** The public licence-clean model remains **Zigard 2.2 Open** (`v2c2`, pre-release `v0.3.0`).  
**Related reports:** [one-class.md](one-class.md) · [baselines.md](baselines.md) · [f21-results.md](f21-results.md) · **Model card:** [model-card.md](../model-card.md)

---

## Plain-English Summary

After releasing **Zigard 2.2 Open** (`v2c2`), we tested whether we could catch more unseen cloning tools while keeping inference fast enough for live phone-call screening:

- **Bigger encoder (`F40`, not released):** Swapping frozen `wav2vec2-xls-r-300m` for frozen `wav2vec2-xls-r-1b` lowered unseen-tool error on every preset (`clean`, `g711_mulaw`, `opus_nb`), with all confidence intervals below `0`. Because the 1B encoder takes about **3×** the computation of 300M, it is too slow as a drop-in model for live-call screening and was **not released**.
- **Faster 300M (`F41`, speed):** Dynamic 8-bit weights (`int8`) cut CPU time per 4 s window from `1.61 s` to `1.13 s` (`1.4×` faster) with no measurable loss on a 1,200-clip sample. Keeping only the first half of the encoder (`12` of `24` transformer layers) cut it to `0.99 s` (`1.6×` faster). Combining both cut it to **`0.75 s` (`2.2×` faster)**.
- **Distillation from 1B (`F41`, negative):** Training the 300M head to match the 1B teacher's training scores improved the seen test slightly on point estimates, but **did not help on unseen tools** (every unseen-tool CI crossed `0`). The teacher's scores on its own training clips are overconfident.
- **Why Kaggle runs differed from the Mac (`F41`, seed variation):** The first Kaggle plain baseline looked ~1 pp worse than Zigard 2.2 Open. Checking features, torch versions, and 9 random seeds showed **no pipeline bug**: single-head training is very sensitive to random seeds, and the gap came from seed variation.
- **More stable training (`F42`, not released):** Averaging the weights of late epochs (**SWA**, epochs `8`–`19`) improved average per-seed error on every metric, and made full-size seeds agree more (at half size the spread barely changed). Simply enforcing a minimum of 10 epochs (`min10`) did not help. **Half-size + SWA** lowered unseen-tool error vs. Zigard 2.2 Open (`3.18 / 3.54 / 4.22 %` vs. `3.54 / 3.91 / 5.05 %`), **but was worse on the seen test** (`4.35 / 5.94 / 5.94 %` vs. `3.42 / 5.02 / 4.84 %`), failing the "no metric gets worse" release rule.

---

## Dataset, Splits & Note on `n_fake`

All experiments use `data/manifests/hindi_v5.csv` (the **Zigard 2.2 Open** recipe: `one-class` / `OC-softmax` loss, `--commercial-only`, adding `hexgrad/Kokoro-82M` as the 4th licence-clean training tool). All tables below from `bootstrap_ci` runs use **speaker-cluster bootstrap 95% confidence intervals** and **exclude `mlaad/OmniVoice`** from `test_unseen`:

- **`test` (seen tools):** `6,395` real clips, `1,632` fake clips (`676` real / `284` fake speakers).
- **`test_unseen` (excl. `mlaad/OmniVoice`):** `6,395` real clips, `4,125` fake clips (`676` real / `288` fake speakers).

*Note:* Individual run `metrics.csv` files (used in [06_f42_seed_spread.ipynb](../../notebooks/06_f42_seed_spread.ipynb)) include `mlaad/OmniVoice` (`n_fake = 4,927`). Do not mix `metrics.csv` numbers with the `bootstrap_ci` numbers (`n_fake = 4,125`) below. Test sets include non-commercial `MLAAD` and `IndicSynth` clones, so these are **research results only**, not commercial claims.

---

## 1. F40: Frozen XLS-R 1B vs. 300M (**Positive, Not Released**)

**Setup:** Frozen `facebook/wav2vec2-xls-r-1b` (`Apache-2.0`) replaced `facebook/wav2vec2-xls-r-300m` under the exact Zigard 2.2 Open recipe (`hindi_v5`, one-class, `--commercial-only`, 3 seeds z-averaged). All feature extraction (`77k` encodings, `19.3 GB` kept privately on Kaggle T4 × 2) and training ran on Kaggle.

**Source:** `runs/2026-12-21-bootstrap-ci-xlsr1b/table.md` (`test_unseen` excludes `mlaad/OmniVoice`; `n_real = 6,395`, `n_fake = 1,632` on `test` / `4,125` on `test_unseen`)

| Split | Preset | Model | EER % `[95 % CI]` | Δ vs `300m-avg3` (pp) `[95 % CI]` |
|---|---|---|---|---|
| `test` *(seen)* | `clean` | `300m-avg3` | 3.38 `[0.08, 5.78]` | — |
| `test` *(seen)* | `clean` | `v2c2-shipped` | 3.42 `[0.08, 5.84]` | +0.04 `[-0.06, +0.01]`\* |
| `test` *(seen)* | `clean` | `1b-avg3` | 3.30 `[0.07, 5.75]` | -0.09 `[-0.41, +0.31]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `300m-avg3` | 5.02 `[0.19, 8.59]` | — |
| `test` *(seen)* | `g711_mulaw` | `v2c2-shipped` | 5.02 `[0.19, 8.59]` | +0.00 `[-0.05, +0.02]` |
| `test` *(seen)* | `g711_mulaw` | `1b-avg3` | 4.72 `[0.10, 8.21]` | -0.30 `[-0.80, +0.07]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `300m-avg3` | 4.84 `[0.37, 7.66]` | — |
| `test` *(seen)* | `opus_nb` | `v2c2-shipped` | 4.84 `[0.37, 7.66]` | +0.01 `[-0.03, +0.05]` |
| `test` *(seen)* | `opus_nb` | `1b-avg3` | 4.36 `[0.17, 7.04]` | -0.48 `[-1.16, +0.27]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `300m-avg3` | 3.54 `[2.73, 4.26]` | — |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `v2c2-shipped` | 3.54 `[2.73, 4.26]` | +0.00 `[-0.04, +0.04]` |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **`1b-avg3`** | **2.38 `[1.74, 3.11]`** | **-1.16 `[-1.67, -0.62]`** |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `300m-avg3` | 3.91 `[3.14, 4.78]` | — |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `v2c2-shipped` | 3.91 `[3.14, 4.79]` | +0.00 `[-0.03, +0.04]` |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **`1b-avg3`** | **2.84 `[2.11, 3.60]`** | **-1.06 `[-1.69, -0.61]`** |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `300m-avg3` | 5.05 `[4.12, 5.99]` | — |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `v2c2-shipped` | 5.05 `[4.12, 5.99]` | +0.00 `[-0.06, +0.03]` |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **`1b-avg3`** | **3.76 `[3.00, 4.60]`** | **-1.28 `[-1.98, -0.55]`** |

*\*Copied verbatim from `runs/2026-12-21-bootstrap-ci-xlsr1b/table.md`; in `bootstrap_ci.csv`, `diff = 0.000385` vs. percentile bounds `[-0.000613, +0.000144]`, a minor discrete bootstrap artefact where both models are essentially identical.*

- **Why not released:** All three `test_unseen` CIs are strictly below `0`, and seen `test` CIs all cross `0` (not worse). However, individual 1B seeds were still unstable (`clean` `2.01`–`5.48 %` per `docs/TASKS.md`), Kaggle's `ffmpeg` differs slightly from the Mac's (`~±0.1 pp`), and XLS-R 1B takes **~3×** the computation of 300M — too heavy as a drop-in model for live-call screening.
- **Runs:** `runs/2026-12-21-xlsr1b-head-v2c-oc-v5-seed{0,1,2}`, `runs/2026-12-21-v2c-oc-v5-xlsr1b-ens3`, `runs/2026-12-21-bootstrap-ci-xlsr1b`.

---

## 2. F41 Speed: Dynamic 8-Bit Weights & Half-Size Encoder

Measured on `4` Kaggle CPU cores (`torch 2.11.0+cpu`, batch `1`, `4 s` window including head) with dynamic `int8` quantization (`torch.ao` `quantize_dynamic`, `fbgemm`) and/or a half-size encoder (hidden states `0..12`, final LayerNorm skipped).

**Source:** `runs/2026-12-21-f41-speed/speed.json`

| Configuration | Layers Used | Weights | Seconds per `4 s` Window | Speedup vs. `fp32-24` |
|---|---|---|---:|---:|
| `fp32-24` *(baseline)* | 24 (full) | FP32 | `1.61 s` (`1.6114 s`) | `1.00×` |
| `int8-24` | 24 (full) | Dynamic INT8 | `1.13 s` (`1.1279 s`) | `1.43×` |
| `fp32-12` | 12 (half) | FP32 | `0.99 s` (`0.9888 s`) | `1.63×` |
| **`int8-12`** | **12 (half)** | **Dynamic INT8** | **`0.75 s` (`0.7487 s`)** | **`2.15×`** |

*(In `docs/TASKS.md`, these speedups are rounded to one decimal: `1.4×`, `1.6×`, and `2.2×`.)*

- **INT8 quality check (`runs/2026-12-21-f41-speed/speed.json`):** On a `test_unseen` `clean` sample (`600` real + `600` fake clips), Zigard 2.2 Open scored **`3.33 %`** EER in FP32 vs. **`3.00 %`** in INT8 (`Spearman = 0.9931` between FP32 and INT8 scores). Dynamic 8-bit weights cost nothing measurable on this sample.

---

## 3. F41 Distillation from the 1B Model & Initial 3-Seed Check (**Negative on Unseen Tools**)

On Kaggle 300M features (`hindi_v5`, Kaggle's `ffmpeg`), 3 seeds each were trained for:
- `kplain`: standard one-class `--commercial-only` head
- `distil`: `kplain` + MSE distillation (`weight = 1.0`, learned affine) to the z-averaged 1B teacher heads' training scores
- `half`: half-size encoder (`--layers 12`)
- `half-distil`: half-size + distillation

**Source:** `runs/2026-12-22-bootstrap-ci-f41/table.md` (`test_unseen` excludes `mlaad/OmniVoice`; `mac300m` is the Mac-cached 3-seed average behind Zigard 2.2 Open)

| Split | Preset | Model | EER % `[95 % CI]` | Δ vs `kplain` (pp) `[95 % CI]` |
|---|---|---|---|---|
| `test` *(seen)* | `clean` | `kplain` | 4.66 `[0.17, 8.18]` | — |
| `test` *(seen)* | `clean` | `distil` | 4.11 `[0.11, 6.42]` | -0.55 `[-1.90, -0.01]` |
| `test` *(seen)* | `clean` | `half` | 4.72 `[0.13, 7.27]` | +0.06 `[-1.05, +0.52]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `clean` | `half-distil` | 3.80 `[0.14, 6.31]` | -0.86 `[-1.96, +0.13]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `clean` | `mac300m` | 3.38 `[0.08, 5.78]` | -1.28 `[-2.55, -0.05]` |
| `test` *(seen)* | `g711_mulaw` | `kplain` | 5.87 `[0.25, 10.86]` | — |
| `test` *(seen)* | `g711_mulaw` | `distil` | 4.66 `[0.37, 7.89]` | -1.21 `[-3.25, +0.19]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `half` | 5.71 `[0.30, 9.33]` | -0.16 `[-1.92, +0.52]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `half-distil` | 5.27 `[0.30, 8.78]` | -0.60 `[-2.45, +0.17]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `mac300m` | 5.02 `[0.19, 8.59]` | -0.85 `[-2.31, +0.02]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `kplain` | 5.70 `[0.46, 10.35]` | — |
| `test` *(seen)* | `opus_nb` | `distil` | 4.66 `[0.37, 7.83]` | -1.04 `[-2.80, +0.07]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `half` | 5.82 `[0.47, 10.25]` | +0.12 `[-0.55, +0.64]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `half-distil` | 5.21 `[0.54, 9.21]` | -0.50 `[-1.57, +0.26]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `mac300m` | 4.84 `[0.37, 7.66]` | -0.87 `[-2.81, +0.00]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `kplain` | 4.34 `[3.39, 5.40]` | — |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `distil` | 4.70 `[3.53, 5.77]` | +0.37 `[-0.28, +0.82]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `half` | 3.80 `[3.12, 4.62]` | -0.53 `[-1.23, +0.15]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `half-distil` | 3.78 `[2.96, 4.63]` | -0.55 `[-1.18, -0.05]` |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `mac300m` | 3.54 `[2.73, 4.26]` | -0.80 `[-1.39, -0.38]` |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `kplain` | 5.07 `[3.99, 6.21]` | — |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `distil` | 5.70 `[4.27, 6.99]` | +0.64 `[-0.04, +1.21]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `half` | 4.34 `[3.50, 5.21]` | -0.72 `[-1.36, -0.05]` |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `half-distil` | 4.95 `[3.92, 6.08]` | -0.12 `[-0.52, +0.40]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `mac300m` | 3.91 `[3.14, 4.78]` | -1.16 `[-1.64, -0.53]` |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `kplain` | 6.11 `[5.07, 7.28]` | — |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `distil` | 6.25 `[5.08, 7.44]` | +0.14 `[-0.65, +0.79]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `half` | 5.31 `[4.36, 6.21]` | -0.81 `[-1.56, -0.24]` |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `half-distil` | 5.43 `[4.38, 6.41]` | -0.68 `[-1.35, -0.20]` |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `mac300m` | 5.05 `[4.12, 5.99]` | -1.06 `[-1.76, -0.54]` |

- **Takeaway on distillation:** On `test_unseen`, `distil` is worse on point estimates across all three presets (`+0.37 / +0.64 / +0.14 pp`, though all three CIs cross `0`), while `test` (seen tools) looks better (`-0.55 / -1.21 / -1.04 pp`, only `clean` CI below `0`). The 1B teacher's scores on its own training clips are overconfident, so distilling on training-set scores reinforces seen tools rather than helping on unseen ones.

---

## 4. F41 Seed Variation: Why Kaggle Plain Looked Worse Than Mac 2.2

The initial 3-seed Kaggle `kplain` run was ~1 pp worse than `mac300m` on `test_unseen`. Three diagnostic checks (`docs/TASKS.md`, row `F41`) ruled out a pipeline bug and pointed to **random-seed variation**:

1. **Features match:** Same `train`/`val` clips (`11,345` / `2,025`) and config. Over `~550` clips, Kaggle vs. Mac features differed by median `0.15 %` (`clean`), `0.3 %` (`g711_mulaw`), and `3 %` (`opus_nb`), with none badly off (`zigard-feature-diff`).
2. **Heads transfer cleanly:** The three Mac-trained Zigard 2.2 Open seed heads scored nearly the same on Kaggle features: `test_unseen` ranges across the heads (`metrics.csv`, incl. `mlaad/OmniVoice`) were `3.66`–`3.92` / `4.04`–`4.14` / `4.81`–`5.26 %` on Mac features and `3.72`–`3.92` / `3.92`–`3.97` / `4.75`–`5.11 %` on Kaggle features.
3. **Training is chaotic across seeds:** Across **9** Kaggle `plain` seeds, `test_unseen` `clean` EER spanned **`3.43`–`6.38 %`** (`metrics.csv`, incl. `mlaad/OmniVoice`). Retraining seeds `0`–`2` on Kaggle with the Mac's `torch 2.15` (`zigard-torch-check`) reproduced seed `0` exactly (early-stopping at epoch `1` either way) but sent seeds `1`–`2` elsewhere (`seen clean` `3.55 %` and `1.90 %`).

### 9-Seed Averages vs. Shipped Zigard 2.2 Open

**Source:** `runs/2026-12-22-bootstrap-ci-f41-avg9/table.md` (`test_unseen` excludes `mlaad/OmniVoice`)

| Split | Preset | Model | EER % `[95 % CI]` | Δ vs `v2c2-shipped` (pp) `[95 % CI]` |
|---|---|---|---|---|
| `test` *(seen)* | `clean` | `v2c2-shipped` | 3.42 `[0.08, 5.84]` | — |
| `test` *(seen)* | `clean` | `plain-avg9` | 4.47 `[0.16, 7.67]` | +1.05 `[+0.01, +2.06]` |
| `test` *(seen)* | `clean` | `half-avg9` | 4.85 `[0.01, 7.39]` | +1.43 `[-0.21, +1.95]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `v2c2-shipped` | 5.02 `[0.19, 8.59]` | — |
| `test` *(seen)* | `g711_mulaw` | `plain-avg9` | 5.58 `[0.21, 9.88]` | +0.56 `[-0.08, +1.41]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `half-avg9` | 6.07 `[0.10, 10.12]` | +1.04 `[-0.25, +1.92]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `v2c2-shipped` | 4.84 `[0.37, 7.66]` | — |
| `test` *(seen)* | `opus_nb` | `plain-avg9` | 5.76 `[0.45, 9.76]` | +0.91 `[-0.05, +2.28]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `half-avg9` | 6.19 `[0.31, 11.47]` | +1.35 `[-0.17, +3.95]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `v2c2-shipped` | 3.54 `[2.73, 4.26]` | — |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `plain-avg9` | 4.24 `[3.25, 5.12]` | +0.70 `[+0.31, +1.08]` |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `half-avg9` | 3.46 `[2.78, 4.23]` | -0.08 `[-0.39, +0.34]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `v2c2-shipped` | 3.91 `[3.14, 4.79]` | — |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `plain-avg9` | 4.25 `[3.38, 5.19]` | +0.34 `[-0.11, +0.71]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `half-avg9` | 4.14 `[3.25, 4.98]` | +0.24 `[-0.24, +0.58]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `v2c2-shipped` | 5.05 `[4.12, 5.99]` | — |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `plain-avg9` | 5.48 `[4.48, 6.48]` | +0.43 `[-0.03, +0.92]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `half-avg9` | 4.80 `[3.89, 5.84]` | -0.25 `[-0.67, +0.37]` *(crosses 0 — could be chance)* |

### Half-Size (`half-avg9`) vs. Full-Size (`plain-avg9`), Same Kaggle Pipeline

**Source:** `runs/2026-12-22-bootstrap-ci-f41-half-vs-plain9/table.md` (`test_unseen` excludes `mlaad/OmniVoice`)

| Split | Preset | Model | EER % `[95 % CI]` | Δ vs `plain-avg9` (pp) `[95 % CI]` |
|---|---|---|---|---|
| `test` *(seen)* | `clean` | `plain-avg9` | 4.47 `[0.16, 7.67]` | — |
| `test` *(seen)* | `clean` | `half-avg9` | 4.85 `[0.01, 7.39]` | +0.38 `[-0.67, +0.73]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `plain-avg9` | 5.58 `[0.21, 9.88]` | — |
| `test` *(seen)* | `g711_mulaw` | `half-avg9` | 6.07 `[0.10, 10.12]` | +0.49 `[-0.33, +1.34]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `plain-avg9` | 5.76 `[0.45, 9.76]` | — |
| `test` *(seen)* | `opus_nb` | `half-avg9` | 6.19 `[0.31, 11.47]` | +0.43 `[-0.22, +1.87]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `plain-avg9` | 4.24 `[3.25, 5.12]` | — |
| `test_unseen` *(excl. OmniVoice)* | `clean` | **`half-avg9`** | **3.46 `[2.78, 4.23]`** | **-0.78 `[-1.19, -0.27]`** |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `plain-avg9` | 4.25 `[3.38, 5.19]` | — |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `half-avg9` | 4.14 `[3.25, 4.98]` | -0.10 `[-0.55, +0.23]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `plain-avg9` | 5.48 `[4.48, 6.48]` | — |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **`half-avg9`** | **4.80 `[3.89, 5.84]`** | **-0.68 `[-1.09, -0.13]`** |

- Against the same-pipeline `plain-avg9` baseline, `half-avg9` is better on `test_unseen` `clean` and `opus_nb` (CIs below `0`), tied within chance on `g711_mulaw`, and slightly higher on `test` (all three CIs cross `0`). Against shipped `v2c2`, all three `test_unseen` CIs cross `0` and `test` is higher, so nothing shipped.

---

## 5. F42: Stable Head Training — SWA vs. `min10` (**SWA Helps, Not Released**)

**Setup (Kaggle CPU kernel `zigard-f42`, `1.7 h`):** 9 seeds each of 4 arms on the Kaggle 300M features (`hindi_v5`, one-class, `--commercial-only`):
- `min10`: `--min-epochs 10` before early stopping
- `swa`: `--epochs 20 --swa-from 8` (saves the mean of the weights from epochs `8`–`19`, no early-stop pick)
- `halfmin10`: half-size (`--layers 12`) + `min10`
- `halfswa`: half-size (`--layers 12`) + `swa`

### Per-Seed Spread (`metrics.csv`, incl. `mlaad/OmniVoice`, `n_fake = 4,927` on `test_unseen`)

From each run's `metrics.csv` (`language == "all"`, plotted one dot per seed in [06_f42_seed_spread.ipynb](../../notebooks/06_f42_seed_spread.ipynb)):

- **`test_unseen` `clean` std over 9 seeds:** `plain` `0.85` → `swa` **`0.59`**; `half` `0.46` → `half-swa` **`0.41`** (`min10`: `0.99`; `half-min10`: `0.52`).
- **Per-seed mean `test_unseen` EER (`clean / g711_mulaw / opus_nb`):**
  - `plain`: `4.63 / 4.73 / 5.89 %` → `swa`: **`3.77 / 3.93 / 4.75 %`** (`min10`: `4.71 / 4.66 / 5.94 %`).
  - `half`: `3.85 / 4.53 / 5.45 %` → `half-swa`: **`3.24 / 3.90 / 4.48 %`** (`half-min10`: `4.04 / 4.64 / 5.32 %`).
- **Per-seed mean `test` (seen) EER (`clean / g711_mulaw / opus_nb`):**
  - `plain`: `4.85 / 5.73 / 5.79 %` → `swa`: **`4.04 / 5.45 / 5.42 %`** (`min10`: `4.96 / 6.21 / 6.18 %`).
  - `half`: `4.95 / 6.13 / 6.09 %` → `half-swa`: **`4.49 / 5.87 / 5.83 %`** (`half-min10`: `5.12 / 6.23 / 6.20 %`).

SWA improved per-seed means on every preset for both full-size and half-size encoders. It reduced seed spread on every split and preset at full size, but at half size only on three of six (`test_unseen` `g711_mulaw` rose `0.34` → `0.44`, `opus_nb` `0.36` → `0.39`, and `test` `clean` was flat, `0.77` → `0.78`). Simply requiring at least 10 epochs (`min10`) did not help.

### 9-Seed Averages vs. Shipped Zigard 2.2 Open (`v2c2`)

**Source:** `runs/2026-12-22-bootstrap-ci-f42/table.md` (`test_unseen` excludes `mlaad/OmniVoice`; `n_real = 6,395`, `n_fake = 1,632` on `test` / `4,125` on `test_unseen`)

| Split | Preset | Model | EER % `[95 % CI]` | Δ vs `v2c2` (pp) `[95 % CI]` |
|---|---|---|---|---|
| `test` *(seen)* | `clean` | `v2c2` | 3.42 `[0.08, 5.84]` | — |
| `test` *(seen)* | `clean` | `plain9` | 4.47 `[0.16, 7.67]` | +1.05 `[+0.01, +2.06]` |
| `test` *(seen)* | `clean` | `half9` | 4.85 `[0.01, 7.39]` | +1.43 `[-0.21, +1.95]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `clean` | `min10` | 4.78 `[0.02, 8.81]` | +1.36 `[-0.12, +3.18]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `clean` | `swa` | 4.03 `[0.02, 6.86]` | +0.61 `[-0.13, +1.39]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `clean` | `halfmin10` | 5.22 `[0.07, 8.15]` | +1.80 `[-0.11, +2.67]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `clean` | `halfswa` | 4.35 `[0.01, 6.97]` | +0.93 `[-0.18, +1.53]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `v2c2` | 5.02 `[0.19, 8.59]` | — |
| `test` *(seen)* | `g711_mulaw` | `plain9` | 5.58 `[0.21, 9.88]` | +0.56 `[-0.08, +1.41]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `half9` | 6.07 `[0.10, 10.12]` | +1.04 `[-0.25, +1.92]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `min10` | 5.94 `[0.12, 11.24]` | +0.92 `[-0.17, +2.65]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `swa` | 5.27 `[0.08, 9.66]` | +0.25 `[-0.25, +1.13]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `halfmin10` | 6.25 `[0.21, 10.28]` | +1.23 `[-0.09, +2.16]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `g711_mulaw` | `halfswa` | 5.94 `[0.10, 10.00]` | +0.92 `[-0.21, +1.72]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `v2c2` | 4.84 `[0.37, 7.66]` | — |
| `test` *(seen)* | `opus_nb` | `plain9` | 5.76 `[0.45, 9.76]` | +0.91 `[-0.05, +2.28]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `half9` | 6.19 `[0.31, 11.47]` | +1.35 `[-0.17, +3.95]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `min10` | 6.19 `[0.33, 11.66]` | +1.35 `[-0.19, +4.02]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `swa` | 5.52 `[0.20, 9.23]` | +0.67 `[-0.29, +1.81]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `halfmin10` | 6.31 `[0.35, 11.52]` | +1.47 `[-0.15, +3.96]` *(crosses 0 — could be chance)* |
| `test` *(seen)* | `opus_nb` | `halfswa` | 5.94 `[0.28, 10.99]` | +1.10 `[-0.24, +3.33]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `v2c2` | 3.54 `[2.73, 4.26]` | — |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `plain9` | 4.24 `[3.25, 5.12]` | +0.70 `[+0.31, +1.08]` |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `half9` | 3.46 `[2.78, 4.23]` | -0.08 `[-0.39, +0.34]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `min10` | 4.22 `[3.08, 5.24]` | +0.68 `[+0.08, +1.20]` |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `swa` | 3.59 `[2.75, 4.55]` | +0.06 `[-0.31, +0.58]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `halfmin10` | 3.61 `[2.83, 4.34]` | +0.08 `[-0.38, +0.46]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `clean` | `halfswa` | 3.18 `[2.52, 3.82]` | -0.36 `[-0.70, +0.04]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `v2c2` | 3.91 `[3.14, 4.79]` | — |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `plain9` | 4.25 `[3.38, 5.19]` | +0.34 `[-0.11, +0.71]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `half9` | 4.14 `[3.25, 4.98]` | +0.24 `[-0.24, +0.58]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `min10` | 3.95 `[3.08, 4.88]` | +0.04 `[-0.41, +0.42]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `swa` | 3.74 `[2.92, 4.62]` | -0.17 `[-0.62, +0.18]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | `halfmin10` | 3.97 `[3.22, 4.85]` | +0.07 `[-0.39, +0.50]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `g711_mulaw` | **`halfswa`** | **3.54 `[2.82, 4.34]`** | **-0.36 `[-0.78, -0.03]`** |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `v2c2` | 5.05 `[4.12, 5.99]` | — |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `plain9` | 5.48 `[4.48, 6.48]` | +0.43 `[-0.03, +0.92]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `half9` | 4.80 `[3.89, 5.84]` | -0.25 `[-0.67, +0.37]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `min10` | 5.50 `[4.28, 6.60]` | +0.46 `[-0.33, +1.19]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `swa` | 4.61 `[3.68, 5.66]` | -0.44 `[-1.02, +0.22]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | `halfmin10` | 4.82 `[3.91, 5.75]` | -0.23 `[-0.75, +0.34]` *(crosses 0 — could be chance)* |
| `test_unseen` *(excl. OmniVoice)* | `opus_nb` | **`halfswa`** | **4.22 `[3.49, 5.09]`** | **-0.83 `[-1.19, -0.24]`** |

- **Release decision:** Both `halfswa` and `swa` failed the **"no metric gets worse"** rule on the seen `test` split (all three seen-test point estimates are higher than `v2c2`, even though their CIs cross `0`), so **nothing was shipped**. Zigard 2.2 Open (`v2c2`) stays.
- **Why every Kaggle arm was higher than `v2c2` on `test`:** Even `plain9` (the same recipe as `v2c2`, averaged over 9 seeds) was higher than `v2c2` on `test` (`+1.05 [+0.01, +2.06]` on `clean`, `+0.56 [-0.08, +1.41]` on `g711_mulaw`, `+0.91 [-0.05, +2.28]` on `opus_nb`). A **likely explanation** — though not proven — is that the 3 Mac seeds behind `v2c2` happened to be unusually favourable draws on the seen `test` split.

---

## 6. Limits

- **High seed-to-seed variation:** One-class head training varies strongly across random seeds (e.g., `plain` `test_unseen` `clean` spans `3.43`–`6.38 %` across 9 seeds), and validation (which contains only seen tools and is saturated near `0 %`) cannot reliably distinguish good unseen-tool seeds from weak ones. SWA reduces that spread at full size but does not eliminate it, and does not reduce it consistently at half size.
- **Repeated reuse of the same test sets:** Every experiment round (`F21` through `F42`) has been compared against the same `test` and `test_unseen` splits. Selecting recipes or stopping points over many rounds on the same test sets makes those numbers progressively less trustworthy as unbiased estimates of future unseen-tool performance.
- **Wide confidence intervals on seen `test`:** Because seen-tool `test` errors are dominated by a small number of harder speaker/tool groups, its 95% CIs are wide (e.g. `[0.01, 6.97] %` for `halfswa` on `clean`), so differences of ~0.5–1.5 pp there often cross `0` and could be chance.
- **Non-commercial test clones:** Like all earlier reports, these tables include `MLAAD` and `IndicSynth` test clones (`CC BY-NC 4.0`). They are research results only and cannot be used as commercial performance claims.
