"""Zigard F13: generate Parler / Chatterbox / IndicF5 fakes on a Kaggle GPU (T4 x2). Kaggle script kernel.

Needs: the private dataset holding zigard_bundle.tar (scripts/kaggle/build_bundle.py), the Kaggle Secret HF_TOKEN
(Add-ons -> Secrets), Internet on, accelerator "GPU T4 x2" (P100 is too old for the pinned torch builds).

MODE "time": a few clips per tool, prints seconds per clip and the hours a full run needs. Writes nothing it would
               not keep (the timed clips are real jobs, so a later full run skips them).
MODE "full": GPU 0 runs Parler; GPU 1 runs Chatterbox then IndicF5 (one GPU: all three in turn).
Outputs: /kaggle/working/zigard_gen_<tool>.tar, laid out as data/gen/<tool>/... (extract at the repo root).
Resume: attach an earlier version's output as an input; its zigard_gen_*.tar files are unpacked first and the
runners skip every job already written.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

MODE = "time"
TOOLS = ["indic_parler", "chatterbox_mtl", "indicf5_own"]
TIME_N = (1, 4)  # first run: model load + 1 clip; second: load + 4 more -> 3 clips' worth of difference
W, R = Path("/kaggle/working"), Path("/tmp/zigard")
TORCH_INDEXES = ["https://download.pytorch.org/whl/cu126", "https://download.pytorch.org/whl/cu128"]


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


def py(tool):
    return f"/tmp/venv_{tool}/bin/python"


def unpack():
    tars = glob.glob("/kaggle/input/**/zigard_bundle.tar", recursive=True)
    roots = [Path(p).parents[1] for p in glob.glob("/kaggle/input/**/src/zigard", recursive=True)]
    if tars:
        R.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tars[0]) as t:
            t.extractall(R)
    elif roots:  # Kaggle unpacks uploaded archives into folders
        shutil.copytree(roots[0], R, symlinks=False)
    else:
        sys.exit("bundle not found under /kaggle/input: attach the private zigard-f13-bundle dataset")
    gen = W / "data/gen"
    for prev in glob.glob("/kaggle/input/**/zigard_gen_*.tar", recursive=True):  # resume from an earlier version
        print("restoring", prev, flush=True)
        with tarfile.open(prev) as t:
            t.extractall(W)
    for tool in TOOLS:
        (gen / tool).mkdir(parents=True, exist_ok=True)
        for f in (R / "data/gen" / tool).iterdir():
            shutil.copy(f, gen / tool / f.name)
    shutil.rmtree(R / "data/gen")
    (R / "data/gen").symlink_to(gen)


def hf_token():
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"HF_TOKEN secret missing ({type(e).__name__}): Add-ons -> Secrets -> add HF_TOKEN, tick it for this notebook")


def make_env(tool):
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=f"/tmp/venv_{tool}")
    sh(f"uv sync --frozen --quiet --project scripts/gen/{tool}", cwd=R, env=env)
    check = f"{py(tool)} -c \"import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))\""
    if subprocess.run(check, shell=True).returncode == 0:
        return
    ver = subprocess.run(f"{py(tool)} -c 'import torch, torchaudio as a; print(torch.__version__.split(\"+\")[0], "
                         f"a.__version__.split(\"+\")[0])'", shell=True, capture_output=True, text=True).stdout.split()
    for index in TORCH_INDEXES:  # the PyPI wheel's CUDA may be newer than Kaggle's driver
        r = subprocess.run(f"uv pip install --quiet --python {py(tool)} --reinstall torch=={ver[0]} "
                           f"torchaudio=={ver[1]} --index-url {index}", shell=True)
        if r.returncode == 0 and subprocess.run(check, shell=True).returncode == 0:
            return
    sys.exit(f"{tool}: no CUDA torch {ver[0]} works here; see nvidia-smi above")


def run(tool, gpu, limit=None, log=None):
    cmd = f"{py(tool)} scripts/gen/{tool}/run.py data/gen/{tool}/jobs.csv --device cuda"
    if limit:
        cmd += f" --limit {limit}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    if log is None:
        t = time.time()
        sh(cmd, cwd=R, env=env)
        return time.time() - t
    print("$", cmd, ">", log, flush=True)
    return subprocess.Popen(cmd, shell=True, cwd=R, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def done(tool):
    return len(glob.glob(str(W / f"data/gen/{tool}/**/*.wav"), recursive=True))


def total(tool):
    import pandas as pd
    return len(pd.read_csv(W / f"data/gen/{tool}/jobs.csv", dtype=str))


def time_tools(gpus):
    est = {}
    for tool in TOOLS:
        t1 = run(tool, 0, TIME_N[0])
        t2 = run(tool, 0, TIME_N[1])
        per = (t2 - t1) / (TIME_N[1] - TIME_N[0])
        left = total(tool) - done(tool)
        est[tool] = {"s_per_clip": round(per, 1), "load_s": round(t1 - per, 0), "left": left,
                     "hours": round(left * per / 3600, 2)}
        print(tool, est[tool], flush=True)
    a = est["indic_parler"]["hours"]
    b = est["chatterbox_mtl"]["hours"] + est["indicf5_own"]["hours"]
    est["full_run_hours"] = round(max(a, b) if gpus > 1 else a + b, 2)
    (W / "timing.json").write_text(json.dumps(est, indent=1))
    print("\nTIMING", json.dumps(est, indent=1), flush=True)


def full(gpus):
    (W / "logs").mkdir(exist_ok=True)
    lanes = [["indic_parler"], ["chatterbox_mtl", "indicf5_own"]] if gpus > 1 else [TOOLS]
    procs = {}
    for gpu, lane in enumerate(lanes):
        procs[gpu] = (lane, run(lane[0], gpu, log=W / f"logs/{lane[0]}.log"))
    while procs:
        time.sleep(300)
        print(time.strftime("%H:%M"), {t: f"{done(t)}/{total(t)}" for t in TOOLS}, flush=True)
        for gpu, (lane, p) in list(procs.items()):
            if p.poll() is None:
                continue
            print(f"{lane[0]} exited {p.returncode}", flush=True)
            if len(lane) > 1:
                procs[gpu] = (lane[1:], run(lane[1], gpu, log=W / f"logs/{lane[1]}.log"))
            else:
                del procs[gpu]


def pack():
    for tool in TOOLS:
        d = W / f"data/gen/{tool}"
        wavs = sorted(d.rglob("*.wav"))
        with tarfile.open(W / f"zigard_gen_{tool}.tar", "w") as t:
            for p in wavs + sorted(d.glob("*.failures.csv")):
                t.add(p, arcname=str(p.relative_to(W)))
        print(f"zigard_gen_{tool}.tar: {len(wavs)} clips", flush=True)
    shutil.rmtree(W / "data")  # the tars hold everything; loose files would double the download


def main():
    sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv")
    gpus = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout)
    hf_token()
    unpack()
    sh("pip install --quiet uv")
    for tool in TOOLS:
        make_env(tool)
    time_tools(gpus) if MODE == "time" else full(gpus)
    pack()


if __name__ == "__main__":
    main()
