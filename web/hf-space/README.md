---
title: Zigard 2 Open
emoji: 🎙️
colorFrom: pink
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: other
license_name: all-rights-reserved
license_link: https://github.com/Swapnil-Ghosh06/Zigard/blob/main/LICENSE
short_description: Research preview - is this voice real or an AI clone?
---

# Zigard 2 Open (research preview)

Checks whether a voice recording sounds like a real person or an AI-cloned voice. Built for **Hindi phone-call
audio**; Indian English works less reliably. Created by **Swapnil Ghosh**
([@Swapnil-Ghosh06](https://github.com/Swapnil-Ghosh06), [github.com/Swapnil-Ghosh06/Zigard](https://github.com/Swapnil-Ghosh06/Zigard)).

**Research preview, not proof of fraud.** Results are probabilistic and can be wrong in both directions. Do not use a
result as the sole basis for any legal, financial, employment or other decision, or to accuse someone or block an
account. In India, report cyber fraud on **1930** or at [cybercrime.gov.in](https://cybercrime.gov.in).

**Privacy:** uploaded audio is processed temporarily, only to compute the result, and deleted right after scoring
(uploads that are not checked are cleared automatically within about 10 minutes). It is never stored and never used
for training. **Upload terms:** only upload audio you have the right to share, and never a recording of a person
without their consent.

How it works: the recording is cut into 4-second speech windows, each scored by a small head on frozen XLS-R
features; the verdict compares the strongest window with scores of real validation clips (thresholds from the
model's own calibration, not a fixed 0.5).

## Terms

© 2026 Swapnil Ghosh. **All rights reserved.** You may use this demo for personal, non-commercial testing. Copying,
modifying, distributing, deploying or any other use of Zigard's code, model weights or this Space needs prior written
permission ([full terms](https://github.com/Swapnil-Ghosh06/Zigard/blob/main/LICENSE); requests via
[GitHub Issues](https://github.com/Swapnil-Ghosh06/Zigard/issues)). The third-party parts below keep their own
licences, which these terms do not change.

## Acknowledgements & Licences

- **Backbone encoder:** *Wav2Vec2-XLS-R-300M* (`facebook/wav2vec2-xls-r-300m`), by Facebook AI (Arun Babu et al., <https://arxiv.org/abs/2111.09296>), licensed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), used frozen (<https://huggingface.co/facebook/wav2vec2-xls-r-300m>).
- **Kathbath (Hindi):** *IndicSUPERB: A Speech Processing Universal Performance Benchmark for Indian languages* (`ai4bharat/Kathbath`), by AI4Bharat (Tahir Javed et al., <https://arxiv.org/abs/2208.11761>), released under CC0 (dataset card packaging) / [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Hugging Face tag), <https://huggingface.co/datasets/ai4bharat/Kathbath>.
- **FLEURS (`hi_in`):** *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech* (`google/fleurs`), by Google / FLEURS authors (Alexis Conneau et al., <https://arxiv.org/abs/2205.12446>), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), <https://huggingface.co/datasets/google/fleurs>.
- **IndicVoices (Hindi):** *IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages* (`ai4bharat/IndicVoices`), by AI4Bharat (Tahir Javed et al., <https://arxiv.org/abs/2403.01926>), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), <https://huggingface.co/datasets/ai4bharat/IndicVoices>. *(Model weights trained privately; raw IndicVoices audio is not redistributed in this Space.)*
- **Self-generated synthetic speech tools:** *Indic Parler-TTS* (AI4Bharat, [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), <https://huggingface.co/ai4bharat/indic-parler-tts>), *Chatterbox Multilingual* (Resemble AI, MIT, <https://huggingface.co/ResembleAI/chatterbox>), and *OpenVoice V2* (MyShell AI, MIT, <https://huggingface.co/myshell-ai/OpenVoiceV2>).
- **Sample audio in this Space:** `samples/real_fleurs_hi.wav` is a FLEURS `hi_in` test clip (Google, CC BY 4.0, unmodified); `samples/ai_indic_parler.wav` was generated with Indic Parler-TTS (AI4Bharat, Apache-2.0) from a text description, not a real person's voice. Both come from test splits the model never trained on.
