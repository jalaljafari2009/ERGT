"""Measure one smoke run. Never launches the full recipe."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ["ERGT_NT_TINY"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
import torch
from ergt.nt3 import protocol
from ergt.nt3.evaluate import FINAL
from ergt.paths import CONFIGS, WORK

HERE = Path(__file__).resolve().parent
RUN = FINAL / "ergt_identity/seed_21101"
OUT = WORK / "audit"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n",encoding="utf-8")


def monitor(stop, samples):
    with (OUT/"gpu.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["unix_time","util_pct","used_MiB","total_MiB"])
        while not stop.is_set():
            try:
                metrics = subprocess.check_output([
                    "nvidia-smi","-i","0","--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits"],text=True,timeout=8)
                values = list(map(int,metrics.strip().split(",")))
                samples.append(values)
                writer.writerow([time.time(),*values])
                f.flush()
            except Exception as err:
                (OUT/"monitor-error.txt").write_text(str(err))
                return
            stop.wait(0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-smoke",action="store_true",help="explicit local diagnostic only")
    args = parser.parse_args()
    if not os.environ.get("ERGT_HOME") or RUN.exists():
        raise RuntimeError("Set a fresh ERGT_HOME. Existing runs are never replaced.")
    OUT.mkdir(parents=True,exist_ok=True)
    gpu = torch.cuda.is_available()
    if gpu == args.cpu_smoke:
        raise RuntimeError("Use a CUDA runtime for the GPU report. CPU checks require --cpu-smoke on CPU.")
    recipe = protocol.final_arguments("ergt_identity",21101)
    if not protocol.TINY or recipe.count("--steps") != 1 or recipe[recipe.index("--steps")+1] != "20":
        raise RuntimeError("Tiny recipe not active")
    cmd = [sys.executable,"-m","ergt.nt3.run_all","--models","ergt_identity","--seeds","21101"]
    env = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0) if gpu else None, disk_free_bytes=shutil.disk_usage(WORK).free,
               gpu_bytes=torch.cuda.get_device_properties(0).total_memory if gpu else None,
               command=cmd[1:], recipe=recipe, tiny=True, settings_sha256=sha(CONFIGS/"nt3_settings.json"),
               config_sha256=sha(HERE/"config.json"), protocol_sha256=sha(Path(protocol.__file__)))
    save("environment.json",env)
    print(env,flush=True)
    stop = threading.Event()
    samples = []
    worker = threading.Thread(target=monitor,args=(stop,samples),daemon=True)
    if gpu:
        worker.start()
    started = time.perf_counter()
    marks = {}
    try:
        with (OUT/"tiny.log").open("w",encoding="utf-8") as log:
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,errors="replace") as proc:
                for line in proc.stdout:
                    elapsed = time.perf_counter()-started
                    print(line,end="",flush=True)
                    log.write(f"{elapsed:.4f} "+line)
                    log.flush()
                    for tag in (" parameters,", "step 10/20 ", "step 20/20 ",
                                "] validation: ", "] dev_t1: ", "] dev_t4: "):
                        if tag in line:
                            marks[tag] = elapsed
                if proc.wait():
                    raise RuntimeError("Tiny subprocess failed. See tiny.log")
    finally:
        stop.set()
        if gpu:
            worker.join(10)
        save("timings.json",dict(elapsed=time.perf_counter()-started, marks=marks, samples=len(samples)))
    run = json.loads((RUN/"run.json").read_bytes())
    if not ((RUN/"DONE").exists() and run["smoke"] and not run["eligible"] and run["seed"]==21101
            and run["model"]=="ergt_identity" and run["recipe"]["steps"]==20
            and run["training_stories"]==200 and run["device"]==("cuda" if gpu else "cpu")
            and run["checkpoint_sha256"]==sha(RUN/"checkpoint.pt") and len(marks)==6):
        raise RuntimeError("Incomplete or unexpected run")
    if gpu and not samples:
        raise RuntimeError("GPU telemetry missing")
    if run["gradient_accumulation"]!=1 or "out of gpu memory" in (OUT/"tiny.log").read_text(encoding="utf-8").lower():
        raise RuntimeError("Tiny needed OOM recovery. Inspect the log before starting a full run.")
    from ergt.nt3 import data, kinship
    from logic import derive
    state = torch.load(RUN/"checkpoint.pt",map_location="cpu",weights_only=True)
    rules = {(x,y):z for x,y,z in state["type_rules"]}
    observed = kinship.derive_type_rules(r["proof_state"] for r in data.read_rows("train"))
    if len(rules)!=26 or not (derive()==observed==rules):
        raise RuntimeError("Generator, trainer and proof rules disagree")
    save("rules.json",state["type_rules"])
    print("26/26 rules verified against checkpoint")
    from report import report
    report(OUT,RUN,run,env,marks,samples)
    print("Tiny complete. No final panels evaluated.")


if __name__=="__main__":
    main()
