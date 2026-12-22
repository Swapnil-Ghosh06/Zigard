# Dataset Licences

Verified from official dataset pages and primary documentation on **2026-12-01** (updated **2026-12-02** for FLEURS and F13 sources; updated **2026-12-04** to settle IndicF5 and Lahaja, add CC BY 4.0 attribution text, and document F27 external detectors; updated **2026-12-05** for A29 English baseline licences; updated **2026-12-21** for **Zigard 2.2 Open** `Kokoro-82M` and `F39` `Veena` note; updated **2026-12-22** for `facebook/wav2vec2-xls-r-1b` research-only entry).  
Cross-references: [v1 design spec](superpowers/specs/2026-11-30-zigard-voice-clone-detector-design.md), [F13 design spec](superpowers/specs/2026-12-02-zigard-f13-more-tools-and-voices-design.md), [data sources template](data-sources-template.md).

## Summary

| Dataset / Tool | Confirmed Licence | Commercial Use | Access / Gating | Zigard 2 (`v2`) / Zigard 1 (`v1`) | Zigard 2 Open (`v2c`) | Official Source |
|---|---|---|---|---|---|---|
| **Svarah** (AI4Bharat) | **CC BY 4.0** | Permitted (with attribution) | Public, HF auto-gated (account + terms) | Yes (F22 test only; planned English) | Yes (with attribution) | [huggingface.co/datasets/ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) |
| **MLAAD** (Fraunhofer AISEC, v9) | **CC BY-NC 4.0** | Not permitted (academic/non-commercial only) | Public, HF auto-gated (account + terms) | Yes (`fake/hi/` has 9 systems) | No (excluded) | [deepfake-total.com/mlaad](https://deepfake-total.com/mlaad) |
| **HAV-DF** (BML Munjal Univ.) | **None published** (all rights reserved; request-only) | Not permitted / unclear (plus YouTube source rights risk) | Not publicly hosted; email corresponding authors | Skip / hold unless written permission + licence | No | [arxiv.org/abs/2411.15457](https://arxiv.org/abs/2411.15457) |
| **ASVspoof 2019 LA** (Univ. of Edinburgh CSTR) | **ODC-By 1.0** | Permitted (with attribution; database licence) | Open direct download (`LA.zip`, ungated) | Yes | Yes (with attribution; review privacy/content caveats) | [datashare.ed.ac.uk/handle/10283/3336](https://datashare.ed.ac.uk/handle/10283/3336) |
| **FLEURS** (Google, `hi_in`) | **CC BY 4.0** | Permitted (with attribution) | Public, HF ungated (`parquet-data/hi_in/*`) | Yes (`hindi_v2`+ real Hindi source) | Yes (with attribution) | [huggingface.co/datasets/google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| **IndicVoices** (AI4Bharat, Hindi) | **CC BY 4.0** (no redistribution) | Permitted (with attribution; no redistribution of real audio) | Gated (`auto`) on Hugging Face | Yes (`v2` real Hindi speech) | Yes (with attribution; no redistribution) | [huggingface.co/datasets/ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) |
| **Lahaja** (AI4Bharat) | **CC BY 4.0** *(canonical card `## License` & badge; HF YAML metadata tag says `mit`)* | Permitted with attribution (no redistribution of real audio) | Gated (`auto`) on Hugging Face | Yes (`v2` test only) | Test only (`test` / `test_unseen` in `hindi_v4`) | [huggingface.co/datasets/ai4bharat/Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja) |
| **Chatterbox Multilingual** (Resemble AI) | **MIT** | Permitted | Open on Hugging Face | Yes (`v2` generated fakes; PerTh watermark kept) | Yes (PerTh watermark kept) | [huggingface.co/ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) |
| **Indic Parler-TTS** (AI4Bharat) | **Apache-2.0** | Permitted | Gated (`auto`) on Hugging Face | Yes (`v2` generated fakes) | Yes | [huggingface.co/ai4bharat/indic-parler-tts](https://huggingface.co/ai4bharat/indic-parler-tts) |
| **OpenVoice V2** (MyShell AI) | **MIT** | Permitted | Open on Hugging Face | Yes (`v2` generated fakes; `wavmark` watermark kept) | Yes (`wavmark` watermark kept) | [huggingface.co/myshell-ai/OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) |
| **Kokoro-82M** (`hexgrad/Kokoro-82M`) | **Apache-2.0** | Permitted | Open on Hugging Face | No (not in `v2` / `v1`) | Yes in **Zigard 2.2 Open** (`v2c2`, `679` Hindi clips in `hindi_v5`) | [huggingface.co/hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) |
| **Veena** (`maya-research/Veena`) | **Apache-2.0** | Permitted | Open on Hugging Face | MLAAD `790` clips only (non-commercial) | **No** (`F39` tested, not shipped; not in any released Open model) | [huggingface.co/maya-research/Veena](https://huggingface.co/maya-research/Veena) |
| **Wav2Vec2-XLS-R-1B** (`facebook/wav2vec2-xls-r-1b`) | **Apache-2.0** | Permitted (with notice/attribution) | Open on Hugging Face | No (research only: `F40` encoder, `F41` teacher) | **No** (not in any released model) | [huggingface.co/facebook/wav2vec2-xls-r-1b](https://huggingface.co/facebook/wav2vec2-xls-r-1b) |
| **IndicF5** (AI4Bharat) | **MIT** *(HF card YAML tag; no standalone `LICENSE` file; `Terms of Use` prohibits unauthorised cloning)* | Restricted by Terms of Use + unverified `IndicTTS`/`LIMMITS` upstream data; never trained on | Gated (`auto`) on Hugging Face | Test only (`indicf5_own` in `test_unseen`) | Excluded from training (`test_unseen` only) | [huggingface.co/ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5) |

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
- **Required attribution text (CC BY 4.0):** *Svarah: Evaluating English ASR Systems on Indian Accents* (`ai4bharat/Svarah`), by AI4Bharat (Tahir Javed, Sakshi Joshi, Vignesh Nagarajan, Sai Sundaresan, Janki Nawale, Abhigyan Raman, Kaushal Santosh Bhogale, Pratyush Kumar, Mitesh M. Khapra), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), source: <https://huggingface.co/datasets/ai4bharat/Svarah> (Interspeech 2023: <https://arxiv.org/abs/2305.15760>).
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
- **Required attribution text (CC BY 4.0):** *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech* (`google/fleurs`, `hi_in`), by Google / FLEURS authors (Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, Ankur Bapna), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), source: <https://huggingface.co/datasets/google/fleurs> (paper: <https://arxiv.org/abs/2205.12446>).
- **Access & gating:** Open, ungated download on Hugging Face (`parquet-data/hi_in/*.parquet`).
- **Notes:**
  - Downloaded `hi_in` unsplit part (`data/manifests/parts/hindi_fleurs.csv`, `2,777` clips across `1,702` prompt-ID keys: `2,120` `train`, `239` `validation`, `418` `test`; `2,751` unique clips kept in `data/manifests/hindi_v2.csv` after dropping `< 4.0 s` post-trim clips), `16 kHz` mono `FLOAT` WAV (`32-bit float`).
  - Has no human speaker IDs, so each FLEURS split maps 1-to-1 to the corresponding Zigard split (`train` → `train`, `validation` → `val`, `test` → `test` & `test_unseen`), relying on FLEURS's native split speaker separation.
  - Commercial use is permitted with attribution to the FLEURS authors / Google.

---

## 6. IndicVoices (AI4Bharat)

- **Role in Zigard:** Real Hindi speech for **Zigard 2** (`v2`) and **Zigard 2 Open** (`v2c`), plus web sample audio (`test` split).
- **Confirmed licence:** **CC BY 4.0** (verified **2026-12-04** on <https://huggingface.co/datasets/ai4bharat/IndicVoices/raw/main/README.md> and <https://huggingface.co/datasets/ai4bharat/IndicVoices>: YAML `license: cc-by-4.0`, badge `CC BY 4.0`, and `## License`: *"This dataset is released under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."* Commercial use OK with attribution; **no redistribution** of real dataset audio, so training bundles remain private).
- **Required attribution text (CC BY 4.0):** *IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages* (`ai4bharat/IndicVoices`), by AI4Bharat (Tahir Javed, Janki Nawale, Eldho Ittan George, Sakshi Joshi, Kaushal Santosh Bhogale, Deovrat Mehendale, et al., and Mitesh M. Khapra), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), source: <https://huggingface.co/datasets/ai4bharat/IndicVoices> (ACL 2024 Findings: <https://arxiv.org/abs/2403.01926>).
- **Access & gating:** `gated: "auto"` on Hugging Face.
- **Official link:** <https://huggingface.co/datasets/ai4bharat/IndicVoices>
- **Notes:**
  - 51K speakers across Indian languages, mostly unscripted speech (`6,029` Hindi clips across `1,725` speakers fetched; `5,943` kept >= 4 s in `hindi_v3`).

---

## 7. Lahaja (AI4Bharat)

- **Role in Zigard:** Real Hindi speech for F13 / `hindi_v4`, used as **test only** (`test` / `test_unseen`).
- **Confirmed licence:** **CC BY 4.0** (settled **2026-12-04**).
  - **Primary sources read on 2026-12-04:**
    - Hugging Face dataset card (`## License` section & badge): <https://huggingface.co/datasets/ai4bharat/Lahaja/raw/main/README.md> (page: <https://huggingface.co/datasets/ai4bharat/Lahaja>) explicitly states: *"This dataset is released under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."* (alongside the `License-CC BY 4.0` badge).
    - Note on metadata discrepancy: the YAML frontmatter on the Hugging Face card has `license: mit`, while the canonical `## License` section, badge, and companion AI4Bharat speech benchmarks (`IndicVoices`, `Svarah`) specify **CC BY 4.0**; the companion GitHub repository (<https://github.com/AI4Bharat/Lahaja>, `master` branch) contains no `LICENSE` file. We treat Lahaja as **CC BY 4.0** (and do **not** redistribute real audio; commercial use with attribution is permitted under CC BY 4.0).
- **Required attribution text (CC BY 4.0):** *LAHAJA: A Robust Multi-accent Benchmark for Evaluating Hindi ASR Systems* (`ai4bharat/Lahaja`), by AI4Bharat (Tahir Javed, Janki Nawale, Sakshi Joshi, Eldho Ittan George, Kaushal Santosh Bhogale, Deovrat Mehendale, Mitesh M. Khapra), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), source: <https://huggingface.co/datasets/ai4bharat/Lahaja> (paper: <https://arxiv.org/abs/2408.11440>).
- **Access & gating:** `gated: "auto"` on Hugging Face.
- **Official links:** <https://huggingface.co/datasets/ai4bharat/Lahaja> · GitHub <https://github.com/AI4Bharat/Lahaja>
- **Notes:**
  - Multi-accent Hindi, about 12.5 hours (`5,630` clips across `132` speakers fetched; `4,398` kept >= 4 s in `hindi_v3`).

---

## 8. Chatterbox Multilingual (Resemble AI)

- **Role in Zigard:** Fake-speech generation tool for F13 / `v2` (we generate the fakes ourselves).
- **Licence:** **MIT** (commercial use permitted).
- **Official link:** <https://huggingface.co/ResembleAI/chatterbox>
- **Notes:**
  - Supports Hindi; performs zero-shot voice cloning.
  - Every output carries Resemble's **PerTh** watermark, and we keep it (we do not remove it).

---

## 9. Indic Parler-TTS (AI4Bharat)

- **Role in Zigard:** Fake-speech generation tool for F13 / `v2` (we generate the fakes ourselves).
- **Licence:** **Apache-2.0** (commercial use permitted).
- **Access & gating:** `gated: "auto"` on Hugging Face.
- **Official link:** <https://huggingface.co/ai4bharat/indic-parler-tts>
- **Notes:**
  - Text-to-speech from a voice description (4 preset Hindi voices; no voice cloning).

---

## 10. OpenVoice V2 (MyShell AI)

- **Role in Zigard:** Fake-speech generation tool for F13 / `v2` (we generate the fakes ourselves).
- **Licence:** **MIT** (commercial use permitted).
- **Official link:** <https://huggingface.co/myshell-ai/OpenVoiceV2>
- **Notes:**
  - Voice conversion.
  - Its outputs carry a **`wavmark`** watermark by default, and we keep it.

---

## 11. IndicF5 (AI4Bharat)

- **Role in Zigard:** Fake-speech generation tool for self-generated evaluation (`indicf5_own`), used for **testing only (held out)** in `test_unseen`, never for training (**Zigard 2** `v2` or **Zigard 2 Open** `v2c`).
- **Confirmed licence:** **MIT** *(per Hugging Face YAML metadata tag)*, with unresolved repository/upstream caveats (verified **2026-12-04**).
  - **Primary sources read on 2026-12-04:**
    - Hugging Face model card YAML metadata: <https://huggingface.co/ai4bharat/IndicF5/raw/main/README.md> (model page: <https://huggingface.co/ai4bharat/IndicF5>) declares `license: mit`.
    - Hugging Face repository file tree (<https://huggingface.co/api/models/ai4bharat/IndicF5/tree/main>) and GitHub repository (<https://github.com/AI4Bharat/IndicF5>, file tree <https://api.github.com/repos/AI4Bharat/IndicF5/git/trees/main?recursive=1> and <https://raw.githubusercontent.com/AI4Bharat/IndicF5/main/README.md>): **no standalone `LICENSE` file** and no `## License` prose section exist in either repository.
    - Upstream codebase **[F5-TTS](https://github.com/SWivid/F5-TTS)** carries an **MIT** licence (<https://raw.githubusercontent.com/SWivid/F5-TTS/main/LICENSE>).
    - The Hugging Face card adds `## Terms of Use` (*"By using this model, you agree to only clone voices for which you have explicit permission. Unauthorized voice cloning is strictly prohibited."*) and states IndicF5 was trained on `Rasa` (`CC BY 4.0`), `IndicVoices-R` (`CC BY 4.0`), `IndicTTS`, and `LIMMITS`.
  - **Zigard boundary:** Kept strictly as **held-out `test_unseen` evaluation only** (`indicf5_own`), never used for training in **Zigard 2** (`v2`) or **Zigard 2 Open** (`v2c`).
- **Access & gating:** `gated: "auto"` on Hugging Face.
- **Official links:** <https://huggingface.co/ai4bharat/IndicF5> · GitHub <https://github.com/AI4Bharat/IndicF5>

---

## 12. Kokoro-82M (`hexgrad/Kokoro-82M`) — Zigard 2.2 Open (`F37` / `F38`)

- **Role in Zigard:** 4th licence-clean fake-speech generation tool for **Zigard 2.2 Open** (`v2c2`, `hindi_v5`, **679** clips across 4 Hindi voices; `scripts/gen/kokoro/`).
- **Licence:** **Apache-2.0** (commercial use permitted with notice/attribution).
- **Official link:** <https://huggingface.co/hexgrad/Kokoro-82M>

---

## 13. Veena (`maya-research/Veena`) — Tested in `F39`, Not Shipped

- **Role in Zigard:** Tested as a candidate 5th licence-clean fake-speech generation tool in `F39` (`703` clips kept `>= 4 s` from `1000` generated on Kaggle, 4 Hindi voices; `scripts/gen/veena/`). **Negative result, not shipped** — Veena is **not** in any released licence-clean model (`Zigard 2.2 Open` stays).
- **Note on non-commercial `v2`:** **Veena** is already present in the full (non-commercial) `hindi_v4` data via **MLAAD** (`790` clips), which licence-clean training excludes.
- **Licence:** **Apache-2.0** (model weights, 3.8B Llama + SNAC codec).
- **Official link:** <https://huggingface.co/maya-research/Veena>

---

## 14. Wav2Vec2-XLS-R-1B (`facebook/wav2vec2-xls-r-1b`) — Research Only (`F40` / `F41`, Not Released)

- **Role in Zigard:** Frozen encoder tested in `F40` and used as the distillation teacher in `F41` (all feature extraction and training ran privately on Kaggle). **Not released** — not included in any released Zigard model.
- **Confirmed licence:** **Apache-2.0** (verified **2026-12-22** from the official Hugging Face model card YAML `license: apache-2.0` at <https://huggingface.co/facebook/wav2vec2-xls-r-1b/raw/main/README.md>).
- **Official link:** <https://huggingface.co/facebook/wav2vec2-xls-r-1b>

---

## Rejected Candidates (F13)

- **F5-TTS base, XTTS v2, MMS-TTS:** non-commercial licences.
- **Seed-VC:** GPL-3.0, unclear for our use.
- **kNN-VC:** licence unclear.
- **Veena:** too large for the Mac.
- **Shrutilipi:** radio news, wrong kind of audio.
- **Rasa:** no Hindi.

---

## External Benchmark Detectors (F27 / A30)

Verified from official GitHub repositories and Hugging Face model cards on **2026-12-04** for zero-shot evaluation-only benchmarking (no training; no weight redistribution).

1. **AASIST (`clovaai/aasist`)**
   - **Source URL:** <https://github.com/clovaai/aasist> (`LICENSE`: <https://raw.githubusercontent.com/clovaai/aasist/main/LICENSE>, `README.md`: <https://raw.githubusercontent.com/clovaai/aasist/main/README.md>)
   - **Licence:** **MIT** (`Copyright (c) 2021-present NAVER Corp.`, verified from `LICENSE` in the repository).
   - **Trained on:** **ASVspoof 2019 Logical Access (`LA`)** (<https://datashare.ed.ac.uk/handle/10283/3336>, licensed under **ODC-By 1.0**, derived in part from CSTR's VCTK Corpus also under **ODC-By 1.0**). Using the published `AASIST.pth` weights strictly for evaluation only does not redistribute the ASVspoof 2019 database; MIT permits running evaluation, and ODC-By 1.0 permits benchmarking and publishing metrics with attribution to CSTR / ASVspoof 2019 organizers and `clovaai/aasist`.
   - **Evaluation-only & publishing EER numbers:** **Allowed** (with attribution).

2. **`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`**
   - **Source URL:** <https://huggingface.co/Gustking/wav2vec2-large-xlsr-deepfake-audio-classification> (`README.md`: <https://huggingface.co/Gustking/wav2vec2-large-xlsr-deepfake-audio-classification/raw/main/README.md>)
   - **Licence:** **Apache-2.0** (model card YAML `license: apache-2.0`).
   - **Base model chain:** The card YAML explicitly declares `base_model: alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech` (**Apache-2.0**, fine-tuned on `librispeech_asr`), whose own Hugging Face model card (<https://huggingface.co/alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech/raw/main/README.md>) explicitly declares `base_model: facebook/wav2vec2-xls-r-300m` (**Apache-2.0**, despite `-xlsr-53-` in `alefiury`'s repository name).
   - **Trained on:** **not stated on card** (the card describes only *"a fine tuning for the deepfake audio classification task"* and reports evaluation results on an `ASVspoof2019` evaluation subset via Kaggle `awsaf49/asvpoof-2019-dataset`).
   - **Evaluation-only & publishing EER numbers:** **Allowed** under Apache-2.0 (preserving attribution/licence notice).

3. **`MelodyMachine/Deepfake-audio-detection-V2`**
   - **Source URL:** <https://huggingface.co/MelodyMachine/Deepfake-audio-detection-V2> (`README.md`: <https://huggingface.co/MelodyMachine/Deepfake-audio-detection-V2/raw/main/README.md>)
   - **Licence:** **Apache-2.0** (model card YAML `license: apache-2.0`).
   - **Base model chain:** Declared on the cards as `mo-thecreator/Deepfake-audio-detection` (`motheecreator/Deepfake-audio-detection` in YAML, **Apache-2.0**) → `mo-thecreator/wav2vec2-base-finetuned` (**Apache-2.0**) → `facebook/wav2vec2-base` (**Apache-2.0**, pretrained on `librispeech_asr`).
   - **Trained on:** **not stated on card** (auto-generated Trainer cards list only `datasets: audiofolder` on `MelodyMachine/Deepfake-audio-detection-V2` and `"on the None dataset"` on both upstream `mo-thecreator` checkpoints).
   - **Evaluation-only & publishing EER numbers:** **Allowed** under Apache-2.0 (preserving attribution/licence notice).

- **Rejected candidate:** `lab260/AASIST3` (<https://huggingface.co/lab260/AASIST3>) was considered and rejected because its card carries a **CC BY-NC 4.0** YAML licence (and `CC BY-NC-ND 4.0` README badge) and it trains on `mueller91/MLAAD`, which overlaps Zigard's held-out `test_unseen` data.

---

## English Baseline Sources (F26 / A29)

Verified from primary Hugging Face cards, repository licence files, MLAAD `meta.csv` files, and publisher portals on **2026-12-05**.

1. **MLAAD `fake/en` (`mueller91/MLAAD`, `data/manifests/parts/english_mlaad.csv`)**
   - **Source URLs:** <https://huggingface.co/datasets/mueller91/MLAAD> · `README.md`: <https://huggingface.co/datasets/mueller91/MLAAD/raw/main/README.md> · `LICENSE`: <https://huggingface.co/datasets/mueller91/MLAAD/raw/main/LICENSE> · `NOTICE_NO_COMMERCIAL_USE.txt`: <https://huggingface.co/datasets/mueller91/MLAAD/raw/main/NOTICE_NO_COMMERCIAL_USE.txt>
   - **Licence (verified 2026-12-05):** **CC BY-NC 4.0** — the English `fake/en/` subset carries the exact same dataset-wide licence as `fake/hi/`. Both `README.md` (`# License`: *"MLAAD is published strictly for non-commercial academic research use, under the CC-BY-NC 4.0 license. Commercial use is not permitted."*) and `NOTICE_NO_COMMERCIAL_USE.txt` (*"Any commercial use is prohibited — including model training, evaluation, hyperparameter tuning, and any other use directed toward commercial advantage or monetary compensation."*) apply to all languages and subsets.
   - **Attribution text asked for by MLAAD (`LICENSE` Attribution requirement + `README.md` BibTeX citation):**
     - **Attribution line:** *MLAAD: The Multi-Language Audio Anti-Spoofing Dataset* (`mueller91/MLAAD`), by Nicolas M. Müller, Piotr Kawa, Wei Herng Choong, Edresson Casanova, Eren Gölge, Thorsten Müller, Piotr Syga, Philip Sperl, and Konstantin Böttinger (Fraunhofer AISEC), licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), <https://huggingface.co/datasets/mueller91/MLAAD> (paper: <https://arxiv.org/pdf/2401.09512.pdf>, project page: <https://deepfake-total.com/mlaad>).
     - **Citation (`README.md` `# Bibtex`):** Müller et al., *"MLAAD: The Multi-Language Audio Anti-Spoofing Dataset"*, `arXiv:2401.09512` (2024).
   - **Per-system terms:** MLAAD does **not** state separate per-system licences or grant commercial exemptions for individual generators (`meta.csv` lists only `model_name`, `architecture`, and `training_data`, which is `unknown` for 13 systems, `openai` for `OpenAI TTS-1 HD`, and `VoxBox` for `Spark-TTS-0.5B`). All **15** English systems in `data/manifests/parts/english_mlaad.csv` (`2,981` clips total, `test_unseen` evaluation only) fall under MLAAD's non-commercial **CC BY-NC 4.0** terms:
     - `mlaad/MiniMax-Speech-2.8-Turbo` (`200` clips; `training_data=unknown`)
     - `mlaad/kokoro` (`200`; `training_data=unknown`)
     - `mlaad/VoxCPM2` (`200`; `training_data=unknown`)
     - `mlaad/suno_bark` (`200`; `meta.csv` `model_name=suno/bark`, `training_data=unknown`)
     - `mlaad/ElevenLabs-Turbo-v2.5` (`199`; `training_data=unknown`)
     - `mlaad/Cartesia.ai (Sonic-3)` (`199`; `training_data=unknown`)
     - `mlaad/OpenAI TTS-1 HD` (`199`; `training_data=openai`)
     - `mlaad/Gemini-3.1-Flash-TTS` (`199`; `training_data=unknown`)
     - `mlaad/Fish-S2-Pro` (`199`; `training_data=unknown`)
     - `mlaad/Qwen3-TTS-12Hz-1.7B-Base` (`199`; `training_data=unknown`)
     - `mlaad/Spark-TTS-0.5B` (`199`; `training_data=VoxBox`)
     - `mlaad/OmniVoice` (`199`; `training_data=unknown`)
     - `mlaad/f5-tts` (`197`; `training_data=unknown`)
     - `mlaad/ElevenLabs-v3` (`196`; `training_data=unknown`)
     - `mlaad/Microsoft VibeVoice Large` (`196`; `training_data=['unknown']`)

2. **F5-TTS (`SWivid/F5-TTS`) — evaluation-only English cloning check**
   - **Source URLs (verified 2026-12-05):** <https://huggingface.co/SWivid/F5-TTS> (`README.md`: <https://huggingface.co/SWivid/F5-TTS/raw/main/README.md>) · GitHub <https://github.com/SWivid/F5-TTS> (`LICENSE`: <https://raw.githubusercontent.com/SWivid/F5-TTS/main/LICENSE>, `README.md`: <https://raw.githubusercontent.com/SWivid/F5-TTS/main/README.md>)
   - **Code licence:** **MIT** (GitHub `LICENSE` and `README.md`: *"Our code is released under MIT License."*).
   - **Pretrained weights licence:** **CC BY-NC 4.0** (Hugging Face card YAML `license: cc-by-nc-4.0`, `datasets: amphion/Emilia-Dataset`; GitHub `README.md`: *"The pre-trained models are licensed under the CC-BY-NC license due to the training data Emilia, which is an in-the-wild dataset."*).
   - **Allowed use in Zigard:** **For evaluation only** (non-commercial research). English clones made with F5-TTS weights can only be used in evaluation or non-commercial **Zigard 2**, never in **Zigard 2 Open**.

3. **`SPRINGLab/IndicTTS-English` — candidate second Indian-English real source**
   - **Source URLs checked (2026-12-05):** <https://huggingface.co/datasets/SPRINGLab/IndicTTS-English> (`README.md`: <https://huggingface.co/datasets/SPRINGLab/IndicTTS-English/raw/main/README.md>) and IIT Madras Indic TTS portal <https://www.iitm.ac.in/donlab/indictts/database> (also <https://www.iitm.ac.in/donlab/tts/>)
   - **Findings:** The Hugging Face dataset card (`README.md`) states **no licence** (no YAML `license:` tag and no body text). Repeated direct fetches of the original IIT Madras database pages (`https://www.iitm.ac.in/donlab/indictts/database` and `https://www.iitm.ac.in/donlab/tts/`) timed out returning `0` body bytes on **2026-12-04** and **2026-12-05** (`smtiitm` GitHub hosts TTS synthesis models like `Fastspeech2_HS` under CC BY 4.0, not the dataset redistribution terms).
   - **Verdict:** **not usable: no confirmed licence** (IIT Madras portal unreachable on 2026-12-04 and 2026-12-05; treat as unusable until primary dataset terms are confirmed).

4. **`skbose/indian-english-nptel-v0` — candidate second Indian-English real source**
   - **Source URLs checked (2026-12-05):** <https://huggingface.co/datasets/skbose/indian-english-nptel-v0> (`README.md`: <https://huggingface.co/datasets/skbose/indian-english-nptel-v0/raw/main/README.md>) and original publisher NPTEL <https://nptel.ac.in/> · <https://nptel.ac.in/documents>
   - **Findings:** The third-party Hugging Face upload (`skbose/indian-english-nptel-v0`) states **no licence** (no YAML `license:` tag, no attribution text, and no proof of third-party redistribution grant). The original publisher NPTEL (<https://nptel.ac.in/>, verified **2026-12-05**) distributes its course materials under *"Creative Commons Attribution-NonCommercial-ShareAlike **CC BY-NC-SA**"* (`-NC` prohibits commercial use; `-SA` imposes ShareAlike obligations).
   - **Verdict:** **not usable: no confirmed licence** on the Hugging Face mirror (and upstream NPTEL terms are **CC BY-NC-SA**, blocking commercial **Zigard 2 Open** and introducing unresolved `-SA` terms).

---

## Implications for Zigard (`v1`, `v2`, and Commercial Path `v2c`)

- **Commercial sources:** **Kathbath**, **FLEURS**, **IndicVoices**, **Lahaja** (test only), and our own generated fakes (`Indic Parler-TTS`, `Chatterbox Multilingual`, `OpenVoice V2`, and `Kokoro-82M` for **Zigard 2.2 Open** `v2c2`; plus **Svarah** and **ASVspoof 2019 LA**, subject to attribution and standard review where applicable). **Veena** (`maya-research/Veena`, **Apache-2.0**) was tested in `F39` (`703` clips) but **not shipped** and is not in any released Open model.
- **Non-commercial sources:** **IndicSynth** and **MLAAD** (CC BY-NC 4.0).
- **Current models (`Zigard 2` `v2` and Open tier `v2c` / `v2c1` / `v2c2`):** **Zigard 2** (`v2`) trains on all `hindi_v4` data including MLAAD and IndicSynth (research only); **Zigard 2.2 Open** (`v2c2`, current licence-clean public release `v0.3.0`) trains solely on commercial-permitted sources in `hindi_v5` (the product path, adding `hexgrad/Kokoro-82M` Hindi voices to `v2c` / `v2c1`).
- **Watermark risk:** Both **Chatterbox Multilingual** (PerTh) and **OpenVoice V2** (wavmark) fakes carry watermarks, which we keep. LOTO checks show removing these watermarking tools from training does not collapse detection (`0.96%–2.38%` EER on `openvoice_v2`; `6.10%–6.40%` EER on `chatterbox_mtl`).
- **v1 & skipped sources:** For v1 (**Zigard 1**), **FLEURS `hi_in`**, **Kathbath**, **IndicSynth**, and **MLAAD `fake/hi/`** were used; **HAV-DF** was skipped. Record every downloaded dataset, subset, and access date in `data/SOURCES.md` using [the data sources template](data-sources-template.md).
- **Cross-check note on Kathbath:** The v1 design spec lists **Kathbath** as `CC0`; on [huggingface.co/datasets/ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath), the Hugging Face metadata tag is `cc-by-4.0` while the dataset card text states that the IndicSUPERB data packaging is released under **CC0** (*"no rights reserved"*). Both permit commercial use, and attributing AI4Bharat satisfies either reading:
  - **Attribution text:** *IndicSUPERB: A Speech Processing Universal Performance Benchmark for Indian languages (Kathbath Hindi)* (`ai4bharat/Kathbath`), by AI4Bharat (Tahir Javed, Kaushal Santosh Bhogale, Abhigyan Raman, Anoop Kunchukuttan, Pratyush Kumar, Mitesh M. Khapra), `CC0` / HF `CC BY 4.0` tag, source: <https://huggingface.co/datasets/ai4bharat/Kathbath> (paper: <https://arxiv.org/abs/2208.11761>).
- **Cross-check note on IndicSynth:** Verified on [huggingface.co/datasets/vdivyasharma/IndicSynth](https://huggingface.co/datasets/vdivyasharma/IndicSynth) (`gated: False`): licence is **CC BY-NC 4.0** (non-commercial only), and the repository contains **synthetic audio only** (`205,938` Hindi examples). While the dataset README lists `xtts_v2`, `vits`, and `freevc24` across all 12 languages, the Hindi subset (`data/meta/indicsynth_hindi_meta.parquet`) contains only `freevc24` (`104,736`) and `xtts_v2` (`101,202`) — no `vits` — and matching bona fide Hindi speech comes from IndicSUPERB / [ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath).
