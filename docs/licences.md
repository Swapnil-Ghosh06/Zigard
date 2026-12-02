# Dataset Licences

Verified from official dataset pages and primary documentation on **2026-12-01** (updated **2026-12-02** for FLEURS).  
Cross-references: [v1 design spec](superpowers/specs/2026-11-30-zigard-voice-clone-detector-design.md), [data sources template](data-sources-template.md).

## Summary

| Dataset | Confirmed Licence | Commercial Use | Access / Gating | Zigard v1 (Research) | Future Commercial Product | Official Source |
|---|---|---|---|---|---|---|
| **Svarah** (AI4Bharat) | **CC BY 4.0** | Permitted (with attribution) | Public, HF auto-gated (account + terms) | Yes | Yes (with attribution) | [huggingface.co/datasets/ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) |
| **MLAAD** (Fraunhofer AISEC, v9) | **CC BY-NC 4.0** | Not permitted (academic/non-commercial only) | Public, HF auto-gated (account + terms) | Yes (`fake/hi/` has 9 systems) | No (must exclude / retrain) | [deepfake-total.com/mlaad](https://deepfake-total.com/mlaad) |
| **HAV-DF** (BML Munjal Univ.) | **None published** (all rights reserved; request-only) | Not permitted / unclear (plus YouTube source rights risk) | Not publicly hosted; email corresponding authors | Skip / hold unless written permission + licence | No | [arxiv.org/abs/2411.15457](https://arxiv.org/abs/2411.15457) |
| **ASVspoof 2019 LA** (Univ. of Edinburgh CSTR) | **ODC-By 1.0** | Permitted (with attribution; database licence) | Open direct download (`LA.zip`, ungated) | Yes | Yes (with attribution; review privacy/content caveats) | [datashare.ed.ac.uk/handle/10283/3336](https://datashare.ed.ac.uk/handle/10283/3336) |
| **FLEURS** (Google, `hi_in`) | **CC BY 4.0** | Permitted (with attribution) | Public, HF ungated (`parquet-data/hi_in/*`) | Yes (`hindi_v2` second real Hindi source) | Yes (with attribution) | [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |

---

## 1. Svarah (AI4Bharat)

- **Role in Zigard:** Real Indian-accented English speech.
- **Confirmed licence:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Official links:**
  - Dataset card & canonical licence: <https://huggingface.co/datasets/ai4bharat/Svarah>
  - Official GitHub repository (evaluation scripts & docs; no separate `LICENSE` file in repo): <https://github.com/AI4Bharat/Svarah>
  - Paper (Interspeech 2023): <https://arxiv.org/abs/2305.15760>
  - Licence text: <https://creativecommons.org/licenses/by/4.0/>
- **Official wording:** The Hugging Face dataset card under **License** states: *"This dataset is released under the CC BY 4.0."*
- **Access & gating:** `gated: "auto"` on Hugging Face — requires logging in (`hf auth login`), accepting the repository conditions, and sharing your HF username and email.
- **Notes:**
  - Contains 9.6 hours (6,656 clips in the `test` split) of transcribed Indian-accented English audio from 117 speakers across 19 Indian states and 19 native languages.
  - Commercial use is permitted provided proper attribution is given to AI4Bharat.

---

## 2. MLAAD (Multi-Language Audio Anti-Spoofing Dataset — Fraunhofer AISEC)

- **Role in Zigard:** Hindi synthetic speech (both seen training systems and held-out unseen-cloner test systems in v1.1).
- **Confirmed licence:** **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**
- **Official links:**
  - Official project page (currently version 9): <https://deepfake-total.com/mlaad>
  - Canonical Hugging Face repository (includes `LICENSE` and `NOTICE_NO_COMMERCIAL_USE.txt`): <https://huggingface.co/datasets/mueller91/MLAAD>
  - Legacy OwnCloud ZIP mirror (versions 1–5 only): <https://owncloud.fraunhofer.de/index.php/s/tL2Y1FKrWiX4ZtP>
  - Paper (IJCNN 2024): <https://arxiv.org/abs/2401.09512> ([PDF](https://arxiv.org/pdf/2401.09512.pdf))
  - Licence text: <https://creativecommons.org/licenses/by-nc/4.0/>
  - Companion real-speech dataset linked from official page (M-AILABS): <https://github.com/imdatceleste/m-ailabs-dataset>
- **Official wording:**
  - `deepfake-total.com/mlaad`: *"License: CC BY-NC 4.0. This means no commercial use."*
  - `huggingface.co/datasets/mueller91/MLAAD`: *"MLAAD is published strictly for non-commercial academic research use, under the CC-BY-NC 4.0 license. Commercial use is not permitted."*
- **Access & gating:** `gated: "auto"` on Hugging Face (requires HF login, accepting terms, and sharing profile information).
- **Notes:**
  - Contains synthetic/fake audio only (>1,000 hours, 54 languages in `fake/`, >175 TTS models).
  - **Hindi subset confirmed present** at `fake/hi/` with **9 TTS/cloning systems** (1,000 clips each, 9,000 total): `IndicF5`, `Indri-TTS-0.1`, `OmniVoice`, `Ringg Squirrel TTS v1.0`, `Veena`, `VoxCPM2`, `Voxtral`, `tts_models_multilingual_multi-dataset_bark`, and `tts_models_multilingual_multi-dataset_xtts_v2`.
  - M-AILABS (BSD-style permissive licence, except Ukrainian which is ML-only) does **not** contain Hindi; pair MLAAD `fake/hi/` with test speakers' real Hindi clips from Zigard's manifest under identical preprocessing.
  - Strictly non-commercial: usable for Zigard v1 research and portfolio unseen-cloner evaluation, **not** for a commercial product.

---

## 3. HAV-DF (Hindi Audio-Video-Deepfake — BML Munjal University)

- **Role considered in Zigard:** Candidate held-out Hindi unseen-cloner test audio.
- **Confirmed licence:** **None published** (no public dataset release or open-source/data licence; request-only).
- **Official links:**
  - Official paper (only official public page; no official GitHub, Hugging Face, Zenodo, or IEEE DataPort release exists): <https://arxiv.org/abs/2411.15457> ([HTML](https://arxiv.org/html/2411.15457v1))
- **Official wording & key distinction:**
  - The arXiv preprint text itself carries arXiv's `CC BY 4.0` paper licence, **not** a licence for the HAV-DF dataset.
  - The paper's **Data Availability Statement** states: *"The datasets generated during and/or analysed during the current study along with python codes are available from the corresponding author on reasonable request."*
  - Corresponding authors listed in the paper: Sukhandeep Kaur (`sukhandeep.kaur@bmu.edu.in`) and Kiran Sharma (`kiran.sharma@bmu.edu.in`).
- **Legal & technical caveats:**
  - Do **not** use unofficial community mirrors (e.g., third-party Kaggle uploads) without written licence confirmation from the authors.
  - **Upstream rights risk:** All 200 authentic source videos (15 s, 1080p) were curated from YouTube (both celebrities and ordinary individuals) without documented consent or redistribution licences. Of the 308 fake videos, 178 contain synthetic audio (`78 F_a+R_v` + `100 F_a+F_v`) cloned using **RVC** (Retrieval-based Voice Conversion).
  - **Anti-goal bandwidth warning:** Section 3.4.3 (Fig. 7) of the paper shows real audio reaching ~16 kHz while synthetic RVC audio caps around ~8 kHz — if ever obtained with permission, identical resampling/channel preprocessing is mandatory so a detector cannot shortcut on sample-rate bandwidth.
  - **Recommendation:** **Skip HAV-DF for v1** unless written author permission and explicit licence terms are obtained; MLAAD `fake/hi/` already supplies 9,000 clearly licensed (CC BY-NC 4.0) Hindi clips across 9 unseen cloners.

---

## 4. ASVspoof 2019 LA (Logical Access — University of Edinburgh CSTR / ASVspoof Consortium)

- **Role in Zigard:** English baseline / pretraining and reproducing a known anti-spoofing benchmark.
- **Confirmed licence:** **Open Data Commons Attribution License (ODC-By 1.0)**
- **Official links:**
  - Canonical Edinburgh DataShare record: <https://datashare.ed.ac.uk/handle/10283/3336> (DOI: <https://doi.org/10.7488/ds/2555>)
  - Official `LICENSE_text.txt` bitstream: <https://datashare.ed.ac.uk/server/api/core/bitstreams/60c7de6d-37d3-45c1-b52e-9f18b0338e47/content>
  - Official `README.txt` bitstream: <https://datashare.ed.ac.uk/server/api/core/bitstreams/765597d6-633f-418a-96b0-39274a8d56c9/content>
  - Official challenge page: <https://www.asvspoof.org/index2019.html>
  - Licence text: <https://opendatacommons.org/licenses/by/1.0/index.html>
  - Upstream VCTK Corpus record cited in `README.txt`: <https://doi.org/10.7488/ds/1994>
- **Official wording:**
  - Edinburgh DataShare metadata (`dc.rights`): `Open Data Commons Attribution License`.
  - Official `README.txt`: *"You are free to use this database under Open Data Commons Attribution License (ODC-By). Regarding Open Data Commons Attribution License (ODC-By), please see https://opendatacommons.org/licenses/by/1.0/index.html"*
  - Official `LICENSE_text.txt`: Full text of **ODC-By 1.0**.
- **Access & gating:** Open, ungated direct download (`LA.zip`, ~7.6 GB) on Edinburgh DataShare. *(Note: the `/user/register` "Licence page" linked on `asvspoof.org` is only for the separate 2,700-file real PA replay subset, not LA.)*
- **Notes:**
  - Commercial use is **permitted** with attribution to The Centre for Speech Technology Research (CSTR), University of Edinburgh, and the ASVspoof 2019 organizers.
  - **ODC-By preamble caveat:** ODC-By governs database rights rather than individual underlying contents separately; here the bonafide speech derives from CSTR's own **VCTK Corpus** (<https://doi.org/10.7488/ds/1994>, also **ODC-By 1.0**), and standard privacy/data-protection review still applies before commercial deployment.
  - Provides disjoint speaker splits (20 train / 10 dev / 48 eval) with known and unknown spoofing attacks.

---

## 5. FLEURS (Few-shot Learning Evaluation of Universal Representations of Speech — Google)

- **Role in Zigard:** Second source of real Hindi speech (`hi_in`) in `hindi_v2` to test the Kathbath single-source confound and 24-bit vs. 16-bit cue.
- **Confirmed licence:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Official links:**
  - Canonical Hugging Face repository: <https://huggingface.co/datasets/google/fleurs>
  - Paper (SLT 2022 / arXiv): <https://arxiv.org/abs/2205.12446>
  - Licence text: <https://creativecommons.org/licenses/by/4.0/>
- **Official wording:**
  - Hugging Face dataset card YAML & tags (`license: cc-by-4.0`, `gated: False`), and `README.md`: *"All datasets are licensed under the Creative Commons license (CC-BY)."*
- **Access & gating:** Open, ungated download on Hugging Face (`parquet-data/hi_in/*.parquet`).
- **Notes:**
  - Downloaded `hi_in` unsplit part (`data/manifests/parts/hindi_fleurs.csv`, `2,777` clips across `1,702` prompt-ID keys: `2,120` `train`, `239` `validation`, `418` `test`; `2,751` unique clips kept in `data/manifests/hindi_v2.csv` after dropping `< 4.0 s` post-trim clips), `16 kHz` mono `FLOAT` WAV (`32-bit float`).
  - Has no human speaker IDs, so each FLEURS split maps 1-to-1 to the corresponding Zigard split (`train` → `train`, `validation` → `val`, `test` → `test` & `test_unseen`), relying on FLEURS's native split speaker separation.
  - Commercial use is permitted with attribution to the FLEURS authors / Google.

---

## Implications for Zigard (v1 vs. Startup Path)

- **Zigard v1 (research & portfolio):** **Svarah** (CC BY 4.0), **FLEURS `hi_in`** (CC BY 4.0), **ASVspoof 2019 LA** (ODC-By 1.0), and **MLAAD `fake/hi/`** (CC BY-NC 4.0) have confirmed licences and are usable for v1. Skip **HAV-DF** for v1. Record every downloaded dataset, subset, and access date in `data/SOURCES.md` using [the data sources template](data-sources-template.md).
- **Future commercial / startup path:** **Svarah**, **FLEURS**, **Kathbath**, and **ASVspoof 2019 LA** permit commercial use with attribution (subject to standard privacy review). **MLAAD (CC BY-NC 4.0)** joins **IndicSynth (CC BY-NC 4.0)** on the non-commercial-only list and must be excluded from any commercial training or evaluation pipeline.
- **Cross-check note on Kathbath:** The v1 design spec lists **Kathbath** as `CC0`; on [huggingface.co/datasets/ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath), the Hugging Face metadata tag is `cc-by-4.0` while the dataset card text states that the IndicSUPERB data packaging is released under **CC0** (*"no rights reserved"*). Both permit commercial use, and attributing AI4Bharat satisfies either reading.
- **Cross-check note on IndicSynth:** Verified on [huggingface.co/datasets/vdivyasharma/IndicSynth](https://huggingface.co/datasets/vdivyasharma/IndicSynth) (`gated: False`): licence is **CC BY-NC 4.0** (non-commercial only), and the repository contains **synthetic audio only** (`205,938` Hindi examples). While the dataset README lists `xtts_v2`, `vits`, and `freevc24` across all 12 languages, the Hindi subset (`data/meta/indicsynth_hindi_meta.parquet`) contains only `freevc24` (`104,736`) and `xtts_v2` (`101,202`) — no `vits` — and matching bona fide Hindi speech comes from IndicSUPERB / [ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath).
