"""Zigard F39: generate Veena (Apache 2.0) Hindi fakes on a Kaggle GPU. Kaggle script kernel; Internet on, GPU T4.

Needs the PRIVATE dataset holding zigard_veena_bundle.tar (src/zigard, scripts/gen/veena/run.py,
data/gen/veena/jobs.csv). No gated audio and no HF token: Veena and SNAC are public.

MODE "time": 5 clips on GPU 0, prints seconds per clip and the hours a full run needs.
MODE "full": the jobs split in one shard per GPU, one process each.
Output: /kaggle/working/zigard_gen_veena.tar laid out as data/gen/veena/... (extract at the repo root).
Resume: attach an earlier version's output; its tar is unpacked first and finished jobs are skipped.
A run where any GPU process fails still packs what it made, then exits 1 so Kaggle shows ERROR.

Build and upload the bundle (from the repo root, after `plan_jobs.py --tool veena`):
    mkdir -p data/kaggle/veena-bundle && tar -cf data/kaggle/veena-bundle/zigard_veena_bundle.tar \
        $(git ls-files 'src/zigard/*.py') scripts/gen/veena/run.py data/gen/veena/jobs.csv
    # dataset-metadata.json there: {"title": "zigard-veena-bundle", "id": "<user>/zigard-veena-bundle", "licenses": [{"name": "other"}]}
    kaggle datasets create -p data/kaggle/veena-bundle        # first time; private by default
    kaggle datasets version -p data/kaggle/veena-bundle -m "new jobs"   # later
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

import pandas as pd

MODE = "time"
W, R = Path("/kaggle/working"), Path("/tmp/zigard")
GEN = W / "data/gen/veena"


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kw)


def unpack():
    tars = glob.glob("/kaggle/input/**/zigard_veena_bundle.tar", recursive=True)
    if tars:
        with tarfile.open(tars[0]) as t:
            t.extractall(R)
    else:  # Kaggle may unpack an uploaded tar into folders
        root = Path(glob.glob("/kaggle/input/**/scripts/gen/veena/run.py", recursive=True)[0]).parents[3]
        shutil.copytree(root, R)
    for prev in glob.glob("/kaggle/input/**/zigard_gen_veena.tar", recursive=True):
        print("restoring", prev, flush=True)
        with tarfile.open(prev) as t:
            t.extractall(W)
    GEN.mkdir(parents=True, exist_ok=True)
    shutil.copy(R / "data/gen/veena/jobs.csv", GEN / "jobs.csv")
    shutil.rmtree(R / "data/gen")
    (R / "data/gen").symlink_to(W / "data/gen")


def run(csv, gpu, limit=None, log=None):
    cmd = f"python scripts/gen/veena/run.py {csv}" + (f" --limit {limit}" if limit else "")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
    if log is None:
        t = time.time()
        sh(cmd, cwd=R, env=env)
        return time.time() - t
    print("$", cmd, ">", log, flush=True)
    return subprocess.Popen(cmd, shell=True, cwd=R, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def done():
    return len(list(GEN.glob("*.wav")))


def keep_failures(tag):
    """Each generator call rewrites jobs.csv.failures.csv; keep every call's copy."""
    f = GEN / "jobs.csv.failures.csv"
    if f.exists():
        f.rename(GEN / f"jobs.csv.failures.{tag}.csv")


def time_it():
    run("data/gen/veena/jobs.csv", 0, 1)  # warm-up: the first run also downloads the weights
    keep_failures("warmup")
    t1 = run("data/gen/veena/jobs.csv", 0, 1)
    keep_failures("t1")
    t2 = run("data/gen/veena/jobs.csv", 0, 3)
    per = (t2 - t1) / 2
    left = len(pd.read_csv(GEN / "jobs.csv")) - done()
    est = {"s_per_clip": round(per, 1), "load_s": round(t1 - per), "left": left, "hours_one_gpu": round(left * per / 3600, 2)}
    (W / "timing.json").write_text(json.dumps(est, indent=1))
    print("TIMING", est, flush=True)


def full(gpus):
    jobs = pd.read_csv(GEN / "jobs.csv", dtype=str, keep_default_na=False)
    (W / "logs").mkdir(exist_ok=True)
    procs = []
    for g in range(gpus):
        shard = f"data/gen/veena/jobs_shard{g}.csv"
        jobs.iloc[g::gpus].to_csv(R / shard, index=False)
        procs.append(run(shard, g, log=W / f"logs/shard{g}.log"))
    while any(p.poll() is None for p in procs):
        time.sleep(300)
        print(time.strftime("%H:%M"), f"{done()}/{len(jobs)}", flush=True)
    codes = [p.returncode for p in procs]
    print("exit codes", codes, flush=True)
    return all(c == 0 for c in codes)


def pack():
    with tarfile.open(W / "zigard_gen_veena.tar", "w") as t:
        for p in sorted(GEN.glob("*.wav")) + sorted(GEN.glob("*failures*.csv")):
            t.add(p, arcname=str(p.relative_to(W)))
    print("zigard_gen_veena.tar:", done(), "clips", flush=True)
    shutil.rmtree(W / "data")


def main():
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    gpus = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout)
    unpack()
    sh("pip install --quiet snac")
    if MODE == "time":
        time_it()
        ok = True
    else:
        ok = full(gpus)
    pack()
    if not ok:
        sys.exit("a generator process failed: see logs/shard*.log in this run's output")


if __name__ == "__main__":
    main()
