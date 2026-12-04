# F13 Sources and Licences (**Zigard 2 Preview** `v2` and **Zigard 2 Open** `v2c`)

New Hindi real-speech corpora and synthetic speech generators used in F13, verified against official Hugging Face cards on **2026-12-03**.  
See also: [Dataset Licences (v1 + F13 detailed notes)](licences.md) and [F13 Design Spec](superpowers/specs/2026-12-02-zigard-f13-more-tools-and-voices-design.md).

## Sources & Tools

| Name | Link | Licence | Commercial use? | Gated? | How Zigard uses it | Notes |
|---|---|---|---|---|---|---|
| **IndicVoices (Hindi)** | [huggingface.co/datasets/ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) | **CC BY 4.0** | Yes (with attribution) | Yes (`auto`) | real speech (train/val/test) + reference voices for cloning | 51K speakers across Indian languages, mostly unscripted; 6,029 Hindi clips (1,725 speakers) fetched. |
| **Lahaja** | [huggingface.co/datasets/ai4bharat/Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja) | **CC BY 4.0** *(card badge & Licence section; HF tag says MIT)* | Yes (with attribution) | Yes (`auto`) | real speech, test only | Multi-accent Hindi (~12.5 h); 5,630 clips (132 speakers) fetched. Licence tag/card mismatch noted. |
| **Indic Parler-TTS** | [huggingface.co/ai4bharat/indic-parler-tts](https://huggingface.co/ai4bharat/indic-parler-tts) | **Apache 2.0** | Yes | Yes (`auto`) | fake (TTS, preset voices), train/val/test | 1,000 jobs across 4 preset Hindi voices (`Rohit`, `Divya`, `Aman`, `Rani`); 44.1 kHz 16-bit WAV. |
| **Chatterbox Multilingual** | [huggingface.co/ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | **MIT** | Yes | No | fake (voice clone), train/val/test | 500 jobs; zero-shot cloning. Outputs carry Resemble's PerTh watermark (we do not remove it). |
| **IndicF5** | [huggingface.co/ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5) | **MIT** *(HF YAML tag; no standalone `LICENSE` file; `Terms of Use` prohibits unauthorised cloning)* | Restricted by Terms of Use; never trained on | Yes (`auto`) | fake (voice clone), HELD-OUT, `test_unseen` only | 558 jobs (24 kHz 16-bit WAV); excluded from all training (`v2` and `v2c`). |
| **OpenVoice V2** | [huggingface.co/myshell-ai/OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) | **MIT** | Yes | No | fake (voice conversion), train/val/test | 2,000 jobs converting real clips to target speaker timbres; carries default `wavmark` watermark (we do not remove it). |

## Rules

- **No redistribution of real datasets:** IndicVoices and Lahaja audio must never be redistributed publicly (any Kaggle bundle used for GPU generation must stay a **PRIVATE** dataset).
- **Never commit audio:** `data/` and `runs/` are gitignored; clear notebook outputs before committing.
- **Training/testing only:** Generated fakes are for detector training and evaluation only.
- **Commercial isolation (**Zigard 2 Open** `v2c`):** The commercial-only model (`v2-commercial` / `v2c`) uses only sources marked commercial-OK (`Kathbath`, `FLEURS`, `IndicVoices`, `Lahaja`, and self-generated `v2` fakes from permissive tools), excluding `IndicSynth` and `MLAAD` (`CC BY-NC 4.0`).
