"""Zigard F45 on Kaggle (T4 x2): Hindi clips from five cloning tools that appear nowhere in the project (final exam).

Each tool runs in its own virtual environment and process, two at a time (one per GPU); one failing tool does not stop
the others. F48 uses the same script for two training tools (libra, audio8). References are 4 s real `test` clips from the private zigard-aasist-* datasets; JOBS (speaker, reference
path, text) is written in by build_exam_gen.py. LIMIT=N: only the first N jobs of each tool.
Output: exam/<tool>/<job>.wav (as the tool wrote it), jobs.csv, logs/<tool>.log, summary.json. All private.
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

LIMIT = 3
ONLY = []  # some tools only; empty = the five exam tools
SPLIT = "test"  # split of the reference clips: "test" for the exam, "train" for F48's training clips
JOBS = []
OUT, REFS = Path("/kaggle/working"), Path("/tmp/refs")
# every download is locked to one version: the exam can be repeated, and a later change upstream cannot run here
REV = {"OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5": "d6c6076c164060c822fbc6ef9fce409cb5f99cc6",
       "Zyphra/ZONOS3-Mini": "8843977b1f3340c2bd8d7082692809ad5189e33c",
       "SPRINGLab/Indic-Mio": "25feace00ca76c71c40b1e8d921fd3c2943c545e",
       "Aratako/MioCodec-25Hz-24kHz": "3a737f0de2c6324cb2fe40c1fbd1056c7add423d",
       "saryps-labs/pocket-tts-hindi": "6bff9c1e776bb90c68dd05c2467c62d1ecdf1b51",
       "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2": "f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169",
       "maya-research/maya2-native": "87a83efdd6551e038246b6b37836a6264713eec3",
       "kyutai/mimi": "89091b3e466eb6a9d11e537bf26b144f194978f7",
       "speechbrain/spkrec-ecapa-voxceleb": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
       "Ekam/Libra-TTS": "a29b9e64155bffd08966f180502ca412cb358c92",
       "Edge0/Audio8-TTS-Realistic-Air": "1c418ee6cb4f9e49f37e7120551a9d38edfa81e1",
       "openai/whisper-large-v3-turbo": "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"}
EXAM = ["moss", "zonos3", "indic_mio", "pocket_hindi", "maya2"]
TORCH = "torch==2.8.0 torchaudio==2.8.0 --extra-index-url https://download.pytorch.org/whl/cu128"
PIP = {"moss": "torch==2.9.1 torchaudio==2.9.1 torchcodec==0.8.1 --extra-index-url https://download.pytorch.org/whl/cu128 transformers==5.0.0 "
               "accelerate soundfile librosa==0.11.0 einops==0.8.1 numpy==2.1.0 scipy==1.16.2 tiktoken==0.12.0 orjson==3.11.4 psutil",
       "zonos3": f"{TORCH} git+https://github.com/huggingface/transformers@f49b28caecaa62d8ada68f639d06aad8b2aea7b6 zyphra-textnorm accelerate soundfile librosa",
       "indic_mio": f"{TORCH} transformers==5.6.2 accelerate soundfile git+https://github.com/Aratako/MioCodec@f41765d4d6f48649461fbb0c67add80169ce0f00",
       "pocket_hindi": f"{TORCH} soundfile git+https://github.com/kyutai-labs/pocket-tts@796abfa0037a4172e9334566b3cfbf6df8eec240",
       "maya2": f"{TORCH} git+https://github.com/MayaResearch/maya2-native@c6b376868e268551d065c4206193e96257bef4a1",
       "libra": f"{TORCH} git+https://github.com/ekambrar100/Libra-TTS@b5db690a9158d5e83e5f61b359682842f382c0d5 safetensors",
       "audio8": f"{TORCH} transformers==4.57.3 accelerate soundfile safetensors"}


def snap(repo: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=REV[repo])


def moss():
    import soundfile as sf
    import torch
    import torchaudio
    from transformers import AutoModel, AutoProcessor

    def load(path, **_):  # torchaudio 2.9 needs FFmpeg libraries Kaggle lacks; the references are plain WAV files
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(x.T), sr
    torchaudio.load = load

    r = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
    proc = AutoProcessor.from_pretrained(snap(r), trust_remote_code=True, codec_path=snap("OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"),
                                         codec_attention_implementation="sdpa")
    proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
    model = AutoModel.from_pretrained(r, revision=REV[r], trust_remote_code=True, attn_implementation="sdpa",
                                      torch_dtype=torch.bfloat16).to("cuda").eval()

    def f(text, ref):
        b = proc([[proc.build_user_message(text=text, reference=[ref], language="Hindi")]], mode="generation")
        out = model.generate(input_ids=b["input_ids"].to("cuda"), attention_mask=b["attention_mask"].to("cuda"), max_new_tokens=400,
                             do_sample=True, audio_temperature=1.7, audio_top_p=0.8, audio_top_k=25, audio_repetition_penalty=1.0)
        return proc.decode(out)[0].audio_codes_list[0].float().cpu().numpy().mean(0), proc.model_config.sampling_rate
    return f


def zonos3():
    from transformers import AutoProcessor, Zonos3MiniForConditionalGeneration
    from transformers.modeling_utils import PreTrainedModel
    from transformers.processing_utils import ProcessorMixin

    ProcessorMixin.__repr__ = lambda self: type(self).__name__  # its log line copies the audio tokenizer and fills a T4
    # plain PyTorch layers instead of extra compiled code from the Hub, whose publisher could not be verified
    PreTrainedModel.set_use_kernels = lambda self, *a, **k: None
    r = "Zyphra/ZONOS3-Mini"
    proc = AutoProcessor.from_pretrained(r, revision=REV[r], device_map="cuda")
    model = Zonos3MiniForConditionalGeneration.from_pretrained(r, revision=REV[r], device_map="cuda")

    def f(text, ref):
        import soundfile as sf
        chat = [{"role": "user", "content": [{"type": "audio", "path": ref}, {"type": "text", "text": text}]}]
        inp = proc.apply_chat_template(chat, tokenize=True, return_dict=True, processor_kwargs={"language": "hi"}).to(model.device)
        out = model.generate(**inp, return_dict_in_generate=True)
        tmp = f"/tmp/zonos3_{os.getpid()}.wav"
        proc.save_audio(proc.decode(out.audio_sequences, out.sequences), tmp)
        return sf.read(tmp, dtype="float32")
    return f


def indic_mio():
    import torch
    from miocodec import MioCodecModel, load_audio
    from transformers import AutoModelForCausalLM, AutoTokenizer

    r, c = "SPRINGLab/Indic-Mio", "Aratako/MioCodec-25Hz-24kHz"
    tok = AutoTokenizer.from_pretrained(r, revision=REV[r])
    model = AutoModelForCausalLM.from_pretrained(r, revision=REV[r], dtype=torch.float16).to("cuda").eval()
    codec = MioCodecModel.from_pretrained(c, revision=REV[c]).eval().cuda()

    def f(text, ref):
        prompt = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to("cuda")
        out = model.generate(**inp, max_new_tokens=700, do_sample=True, temperature=0.9, top_p=0.9)[0][inp.input_ids.shape[1]:]
        codes = out[(out >= 151669) & (out < 151669 + 12800)] - 151669
        g = codec.encode(load_audio(ref, sample_rate=codec.config.sample_rate).cuda(), return_content=False).global_embedding
        return codec.decode(global_embedding=g, content_token_indices=codes).float().cpu().numpy().squeeze(), codec.config.sample_rate
    return f


def pocket_hindi():
    from pocket_tts import TTSModel

    r = "saryps-labs/pocket-tts-hindi"
    model = TTSModel.load_model(config=f"hf://{r}/config.yaml@{REV[r]}")
    return lambda text, ref: (model.generate_audio(model.get_state_for_audio_prompt(Path(ref)), text).cpu().numpy(), model.sample_rate)


def maya2():
    from maya3 import Maya3TTS

    os.environ["MAYA3_MIMI_DIR"], os.environ["MAYA3_ECAPA_DIR"] = snap("kyutai/mimi"), snap("speechbrain/spkrec-ecapa-voxceleb")
    tts = Maya3TTS.from_pretrained(snap("maya-research/maya2-native"), max_seats=1)
    n = iter(range(10**6))

    def f(text, ref):
        name = f"v{next(n)}"
        tts.register_voice(name, ref_audio=ref, mode="spk")  # speaker embedding only: the 4 s crop has no exact transcript
        return tts.generate(text, lang="hi", voice=name), 24000
    return f


def libra():
    from libra_tts import LibraTTS

    tts = LibraTTS(model=snap("Ekam/Libra-TTS"), backend="cuda")
    n = iter(range(10**6))

    def f(text, ref):  # eight preset voices in turn; the reference clip is not used
        i = next(n)
        return tts.synthesize(text, voice=tts.voices[i % len(tts.voices)], lang="hi", seed=i), tts.sample_rate
    return f


def audio8():
    import soundfile as sf
    import torch
    from transformers import AutoModel, AutoProcessor, pipeline

    w, r = "openai/whisper-large-v3-turbo", snap("Edge0/Audio8-TTS-Realistic-Air")
    asr = pipeline("automatic-speech-recognition", model=w, revision=REV[w], device="cuda:0", torch_dtype=torch.float16)
    refs = [j["ref"] for j in json.loads(Path("/tmp/jobs.json").read_text())]
    hyps = asr([{"raw": sf.read(p, dtype="float32")[0], "sampling_rate": 16000} for p in refs], batch_size=8,
               generate_kwargs={"language": "hindi", "task": "transcribe"})
    words = {p: h["text"].strip() for p, h in zip(refs, hyps)}  # it clones from a clip plus the words spoken in it
    del asr
    torch.cuda.empty_cache()
    proc = AutoProcessor.from_pretrained(r, trust_remote_code=True)
    model = AutoModel.from_pretrained(r, trust_remote_code=True, dtype=torch.bfloat16).eval().to("cuda")

    def f(text, ref):
        inp = proc(text=[text], reference_audio=[ref], reference_text=[words[ref]], return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(**{k: v.to("cuda") for k, v in inp.items()}, max_new_tokens=400, temperature=0.8, top_p=0.95, top_k=50,
                                 do_sample=True, return_dict_in_generate=True)
            wav, n = model.decode_audio(out.codes)
        return wav[0, :int(n[0])].float().cpu().numpy(), model.config.codec_sample_rate
    return f


def worker(tool: str) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    torch.manual_seed(45)
    t = time.time()
    f, d = globals()[tool](), OUT / "exam" / tool
    d.mkdir(parents=True, exist_ok=True)
    print("loaded in", round(time.time() - t), "s", flush=True)
    bad = 0
    for i, job in enumerate(json.loads(Path("/tmp/jobs.json").read_text())):
        t = time.time()
        try:
            wav, sr = f(job["text"], job["ref"])
            wav = np.asarray(wav, np.float32)
            sf.write(d / f"{i:03d}.wav", wav, sr)
            print(i, round(len(wav) / sr, 1), "s of audio in", round(time.time() - t, 1), "s", flush=True)
        except Exception as e:  # noqa: BLE001 - logged; a tool that keeps failing stops
            bad += 1
            print(i, "FAILED", repr(e)[:600], flush=True)
            if bad >= 10 or bad == i + 1 == 3:
                raise
    os._exit(0)  # some engines keep background threads alive


def run_tool(tool: str, gpus: Queue) -> dict:
    env_dir, log, gpu, t = Path(f"/tmp/env_{tool}"), OUT / "logs" / f"{tool}.log", gpus.get(), time.time()
    try:
        with open(log, "w") as lf:
            cmds = [f"uv venv --seed --python 3.12 {env_dir}", f"uv pip install --python {env_dir}/bin/python --index-strategy unsafe-best-match {PIP[tool]}",
                    f"{env_dir}/bin/python {__file__ if '__file__' in globals() else '/kaggle/src/script.py'} {tool}"]
            code = 0
            for c in cmds:
                code = subprocess.run(c, shell=True, stdout=lf, stderr=subprocess.STDOUT, timeout=3 * 3600,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}).returncode
                if code:
                    break
    except subprocess.TimeoutExpired:
        code = "timeout"
    finally:
        gpus.put(gpu)
        subprocess.run(f"rm -rf {env_dir}", shell=True)
    res = {"tool": tool, "exit": code, "clips": len(list((OUT / "exam" / tool).glob("*.wav"))), "s": round(time.time() - t)}
    print(res, "\n", "\n".join(log.read_text(errors="replace").splitlines()[-12:]), flush=True)
    return res


def main() -> None:
    import numpy as np
    import pandas as pd
    import soundfile as sf

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    inp = Path("/kaggle/input")
    rows = pd.read_csv(next(inp.rglob("aasist_rows.csv"))).drop_duplicates("path").set_index("path")
    clips = np.concatenate([sf.read(p, dtype="int16")[0] for p in sorted(inp.rglob("aasist_clips_*.flac"), key=lambda p: p.name)]).reshape(-1, 64000)
    REFS.mkdir(exist_ok=True)
    jobs = [dict(j, ref=str(REFS / f"{i:03d}.wav")) for i, j in enumerate(JOBS[:LIMIT or None])]
    for j in jobs:
        assert rows.label[j["path"]] == 0 and rows.split[j["path"]].startswith(SPLIT), j["path"]
        sf.write(j["ref"], clips[rows.k[j["path"]]], 16000)
    Path("/tmp/jobs.json").write_text(json.dumps(jobs))
    pd.DataFrame(jobs).to_csv(OUT / "jobs.csv", index_label="job")
    (OUT / "logs").mkdir(exist_ok=True)
    gpus: Queue = Queue()
    for g in range(2):
        gpus.put(g)
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(lambda t: run_tool(t, gpus), ONLY or EXAM))
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print("SUMMARY", res, flush=True)


if __name__ == "__main__":
    worker(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] in PIP else main()
