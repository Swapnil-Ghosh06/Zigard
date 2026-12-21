# Public Deployment Licence Check (GitHub Page & Releases)

> **Hugging Face Space dropped (2026-12-19):** The planned public Hugging Face Space was **dropped** because it required a paid plan, and its code (`web/hf-space/`, `scripts/build_space.py`) was deleted in commit `c47ffe9`. This document is kept as the licence check for public GitHub releases and any future free public demo.

> **Verdict:** **Deploy Zigard 2.2 Open / Zigard 2.1 Open / Zigard 2 Open: yes** (both for a free public demo/release and for commercial/pilot use, with required CC BY 4.0 and Apache-2.0 attribution and without redistributing raw `IndicVoices` audio); **Deploy Zigard 2: yes only for a strictly non-commercial research/portfolio demo / no for commercial use or anything connected to paid pilots or commercial advantage**, because `Zigard 2` trains on **IndicSynth** and **MLAAD v9** (`CC BY-NC 4.0`), and MLAAD's `NOTICE_NO_COMMERCIAL_USE.txt` explicitly prohibits *"any other use directed toward commercial advantage or monetary compensation"*.
>
> **Recommendation for public distribution on Zigard's GitHub page:** Ship **Zigard 2.2 Open** (`v2c2`, `runs/2026-12-20-xlsr-head-v2c2-oc-ens3`, pre-release `v0.3.0`) — the current licence-clean public model, alongside earlier **Zigard 2.1 Open** (`v2c1`, pre-release `v0.2.0`) and **Zigard 2 Open** (`v2c`, `runs/2026-12-03-xlsr-head-v2c-v4`, pre-release `v0.1.0`) — so there is zero ambiguity around `CC BY-NC 4.0` non-commercial boundaries. **Veena** (`maya-research/Veena`, `F39`) is not in any released Open model.

---

## 1. Trained Heads: Dataset Licences & Deployment Eligibility

Both heads are evaluated on `data/manifests/hindi_v4.csv` (`train` + `val` splits determine what weights learned; `test` / `test_unseen` are not trained on).

### A. Zigard 2.2 Open (`runs/2026-12-20-xlsr-head-v2c2-oc-ens3`), Zigard 2.1 Open & Zigard 2 Open (`runs/2026-12-03-xlsr-head-v2c-v4`)

Built with `--commercial-only` (`n_train_val_masked = 9734`, excluding all **IndicSynth** and **MLAAD v9** clips). **Zigard 2.2 Open** (`v2c2`, pre-release `v0.3.0`) trains on `hindi_v5` (`hindi_v4` + **679** `Kokoro-82M` Hindi clips). Earlier `v2c` weights are byte-identical to `runs/2026-12-03-xlsr-head-v2c`.

| Dataset / Generator | Role in `train` + `val` | Licence (per [licences.md](licences.md) & [SOURCES.md](../data/SOURCES.md)) | Redistribution / Terms Notes |
|---|---|---|---|
| **Kathbath** (AI4Bharat, Hindi) | Real speech (`bonafide`) | **CC0** (card packaging) / **CC BY 4.0** (HF tag) | Commercial & public deployment OK with attribution |
| **FLEURS** (Google, `hi_in`) | Real speech (`bonafide`) | **CC BY 4.0** | Commercial & public deployment OK with attribution |
| **IndicVoices** (AI4Bharat, Hindi) | Real speech (`bonafide`) | **CC BY 4.0** (**no redistribution** of real audio) | Model weights OK; **do not** bundle/host raw `IndicVoices` audio clips in a public demo repo |
| **Indic Parler-TTS** (AI4Bharat) | Self-generated fakes (`indic_parler`) | **Apache-2.0** | Commercial & public deployment OK with notice/attribution |
| **Chatterbox Multilingual** (Resemble AI) | Self-generated fakes (`chatterbox_mtl`, PerTh kept) | **MIT** | Commercial & public deployment OK |
| **OpenVoice V2** (MyShell AI) | Self-generated fakes (`openvoice_v2`, `wavmark` kept) | **MIT** | Commercial & public deployment OK |
| **Kokoro-82M** (`hexgrad/Kokoro-82M`) | Self-generated fakes (**679** Hindi clips, **Zigard 2.2 Open** `v2c2` only) | **Apache-2.0** | Commercial & public deployment OK with notice/attribution |

- **Free, public, non-commercial demo:** **Allowed** (with attribution).
- **Commercial demo / product / pilot:** **Allowed** (with attribution; keep raw `IndicVoices` audio unredistributed).

### B. Zigard 2 (`runs/2026-12-03-xlsr-head-v2-v4`, current default research head)

Trains on all six sources above **plus** two `CC BY-NC 4.0` fake-speech corpora:

| Additional Dataset | Role in `train` + `val` | Licence (per [licences.md](licences.md) & [SOURCES.md](../data/SOURCES.md)) | Deployment Impact |
|---|---|---|---|
| **IndicSynth** (Hindi) | Fakes (`xtts_v2`) | **CC BY-NC 4.0** | Non-commercial research only |
| **MLAAD v9** (`fake/hi`) | Fakes (`Indri-TTS-0.1`, `Ringg Squirrel TTS v1.0`, `Veena`, `Voxtral`, `xtts_v2`) | **CC BY-NC 4.0** | `NOTICE_NO_COMMERCIAL_USE.txt` forbids *"any other use directed toward commercial advantage or monetary compensation"* |

- **Free, public, non-commercial demo:** **Allowed strictly for non-commercial academic/research demonstration** with Share/Adapt attribution (`CC BY-NC 4.0`), provided the Space is free, non-monetised, and not used as a commercial product funnel or for commercial advantage.
- **Commercial demo / product / pilot:** **Not allowed.** Cannot be hosted commercially, offered to paying customers, or used for commercial evaluation/advantage without separate licences from IndicSynth and MLAAD.

---

## 2. Frozen Backbone Encoder: `facebook/wav2vec2-xls-r-300m`

- **Source:** <https://huggingface.co/facebook/wav2vec2-xls-r-300m> (original fairseq release: <https://github.com/pytorch/fairseq/tree/master/examples/wav2vec#wav2vec-20>)
- **Licence:** **Apache-2.0** (model card YAML `license: apache-2.0`, checked **2026-12-04**).
- **Use & attribution required:** Apache-2.0 permits free public and commercial deployment of unmodified frozen weights (`Zigard` freezes all layers and trains only the 524,826-parameter `LayerWeightedHead`), provided you preserve/include a copy of the Apache-2.0 licence notice and attribute Facebook AI / the XLS-R authors (Arun Babu et al., *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale*, <https://arxiv.org/abs/2111.09296>).

---

## 3. Required Attribution Text (UI Footer & Release `README.md`)

*(Originally drafted for the Hugging Face Space, now dropped; applies to any public demo UI or release `README.md`.)*

### A. Short Attribution Block for a Public Demo Footer

```markdown
Built on [`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (Apache-2.0).
Trained on public speech datasets: Kathbath / IndicSUPERB (AI4Bharat, CC0 / CC BY 4.0),
FLEURS `hi_in` (Google, CC BY 4.0), and IndicVoices (AI4Bharat, CC BY 4.0),
with synthetic test/training voices from Indic Parler-TTS (AI4Bharat, Apache-2.0),
Chatterbox Multilingual (Resemble AI, MIT), OpenVoice V2 (MyShell AI, MIT),
and Kokoro-82M (hexgrad/Kokoro-82M, Apache-2.0, in Zigard 2.2 Open).
```

*(If deploying **Zigard 2** non-commercially instead of **Zigard 2 Open**, also add: `IndicSynth (CC BY-NC 4.0) and MLAAD v9 (Fraunhofer AISEC, CC BY-NC 4.0) — non-commercial research use only.`)*

### B. Full Attribution Section for a Public Release `README.md`

Include a `## Acknowledgements & Licences` section containing the encoder + CC BY 4.0 notices verbatim:

- **Backbone encoder:** *Wav2Vec2-XLS-R-300M* (`facebook/wav2vec2-xls-r-300m`), by Facebook AI (Arun Babu et al., <https://arxiv.org/abs/2111.09296>), licensed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), used frozen (<https://huggingface.co/facebook/wav2vec2-xls-r-300m>).
- **Kathbath (Hindi):** *IndicSUPERB: A Speech Processing Universal Performance Benchmark for Indian languages* (`ai4bharat/Kathbath`), by AI4Bharat (Tahir Javed et al., <https://arxiv.org/abs/2208.11761>), released under CC0 (dataset card packaging) / [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Hugging Face tag), <https://huggingface.co/datasets/ai4bharat/Kathbath>.
- **FLEURS (`hi_in`):** *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech* (`google/fleurs`), by Google / FLEURS authors (Alexis Conneau et al., <https://arxiv.org/abs/2205.12446>), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), <https://huggingface.co/datasets/google/fleurs>.
- **IndicVoices (Hindi):** *IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages* (`ai4bharat/IndicVoices`), by AI4Bharat (Tahir Javed et al., <https://arxiv.org/abs/2403.01926>), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), <https://huggingface.co/datasets/ai4bharat/IndicVoices>. *(Model weights trained privately; raw IndicVoices audio is not redistributed in this Space.)*
- **Self-generated synthetic speech tools:** *Indic Parler-TTS* (AI4Bharat, [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), <https://huggingface.co/ai4bharat/indic-parler-tts>), *Chatterbox Multilingual* (Resemble AI, MIT, <https://huggingface.co/ResembleAI/chatterbox>), *OpenVoice V2* (MyShell AI, MIT, <https://huggingface.co/myshell-ai/OpenVoiceV2>), and (for **Zigard 2.2 Open** `v2c2`) *Kokoro-82M* (`hexgrad/Kokoro-82M`, [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), <https://huggingface.co/hexgrad/Kokoro-82M>).
- **Sample audio rule for public demos:** Do **not** upload raw `IndicVoices` files (no redistribution). If a public demo includes clickable sample recordings, use **FLEURS `hi_in`** (`CC BY 4.0`) for a real Hindi voice and **Indic Parler-TTS** (`Apache-2.0`) for an AI voice, with a short credit under each.

---

## 4. Recommended Disclaimer for Public Demos

Show this clearly near the upload box and above the result card:

> **Research prototype — not proof of fraud.** Zigard is built and tuned for **Hindi phone-call audio**. Performance is weaker on **Indian English** (about 1 in 5 real English clips returns *"Can't tell for sure"*) and on recordings processed by browser noise suppression, and brand-new cloning tools never seen in training can still slip through. Uploaded audio is processed only to compute the result and is **not stored** after your request finishes. Treat the result as a signal only — never use a score on its own to accuse someone or block an account. If a call asks for money or OTPs, hang up and verify on a known number (in India, report cyber fraud on **1930** or at [cybercrime.gov.in](https://cybercrime.gov.in)).
