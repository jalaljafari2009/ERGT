"""Run exactly one CUDA development experiment, only after the revised Tiny checks."""
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

from ergt.paths import WORK, CONFIGS
from ergt.nt3 import data, generator, protocol, templates, kinship
from ergt.nt3.evaluate import FINAL
from logic import derive
from report import counts
from language import require

HERE = Path(__file__).resolve().parent
MODEL = "ergt_identity"
SEED = 21101
RUN = FINAL/MODEL/"seed_21101"
AUDIT = WORK/"audit"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify_tiny():
    require(os.environ.get("ERGT_HOME") and not protocol.TINY and
            "ERGT_NT_TINY" not in os.environ and torch.cuda.is_available(), "CUDA required, unset Tiny")
    require(Path(data.__file__).resolve().is_relative_to(WORK/"reader_src"), "wrong source copy")
    require(not RUN.exists() and not protocol.TUNING_FILE.exists(), "fresh final run required")
    tiny = FINAL.parent/"_tiny_final"/MODEL/"seed_21101"
    info = load(tiny/"run.json")
    require((tiny/"DONE").is_file() and (AUDIT/"REPORT.md").is_file() and
            info["status"]=="complete" and info["device"]=="cuda" and info["smoke"]
            and info["seed"]==SEED and info["recipe"]["steps"]==20 and
            sha(tiny/"checkpoint.pt")==info["checkpoint_sha256"], "GPU Tiny missing")
    rules = {(x,y):z for x,y,z in load(AUDIT/"rules.json")}
    require(len(rules)==26 and rules==derive()==kinship.derive_type_rules(
            row["proof_state"] for row in data.read_rows("train")), "rules")
    require(data.download()==info["data_sha256"], "data changed")
    for name,h in load(HERE/"sha256.json").items():
        require(sha(WORK/"nt3/data"/name)==h, name)
    argv = protocol.final_arguments(MODEL,SEED)
    require(argv==["--reader","anchor_stencil","--max-position-offset","384",
                   "--word-vectors","glove100_50k","--batch","32","--warmup","500",
                   "--steps","16000","--hidden-dim","96","--lr","0.0025",
                   "--physics-weight","0.1","--train-hops","2,3,4","--seed","21101",
                   "--dev-panels"],"unexpected recipe")
    meta = load(AUDIT/"environment.json")
    require(sha(CONFIGS/"nt3_settings.json")==meta["settings_sha256"] and
            sha(Path(protocol.__file__))==meta["protocol_sha256"],"configuration changed")
    return argv


def summarize(directory, smoke=False):
    lines = ["| Development set | k | N | Right | Wrong | Abstained | Missing | Correct behavior / N |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    missing = 0
    for name in ("validation","dev_t1","dev_t4"):
        if name=="validation":
            expected = data.read_rows(name)
            if smoke:
                expected = expected[::max(1,len(expected)//40)][:40]
        else:
            expected = templates.read_csv(generator.panel_path(name))
            spec = generator.PANELS[name]
            lengths = spec["lengths"][:3] if smoke else spec["lengths"]
            required = {n:3 if smoke else spec["per_length"] for n in lengths}
            from collections import Counter
            require(Counter(int(x["k"]) for x in expected)==required, "short development panel")
        file = directory/"eval"/name/"rows.csv"
        result = counts(expected,templates.read_csv(file) if file.is_file() else [])
        for n,c in sorted(result.items()):
            total = sum(c.values())
            missing += c["missing"]
            good = c["abstain"] if name=="dev_t4" else c["right"]
            lines.append(f"| {name} | {n} | {total} | {c['right']} | {c['wrong']} | "
                         f"{c['abstain']} | {c['missing']} | {good}/{total} ({good/total:.2%}) |")
    return lines, missing


def monitor(stop):
    with (AUDIT/"seed_gpu.csv").open("w") as stream:
        print("unix_time,util_pct,used_MiB,total_MiB",file=stream)
        while not stop.is_set():
            try:
                values = subprocess.check_output(["nvidia-smi","-i","0",
                    "--query-gpu=utilization.gpu,memory.used,memory.total","--format=csv,noheader,nounits"],
                    timeout=10,text=True)
                print(time.time(),values.strip(),sep=",",file=stream,flush=True)
            except (OSError,subprocess.SubprocessError) as exc:
                (AUDIT/"telemetry_error.txt").write_text(str(exc))
                break
            stop.wait(10)


def main():
    args = verify_tiny()
    command = [sys.executable,"-m","ergt.nt3.run_all","--models",MODEL,"--seeds","21101","--device","cuda"]
    (AUDIT/"seed_config.json").write_text(json.dumps({"command":command,"args":args},indent=2))
    started = time.monotonic()
    stop = threading.Event()
    sampler = threading.Thread(target=monitor,args=(stop,),daemon=True)
    sampler.start()
    try:
        subprocess.run(command,check=True)
    finally:
        stop.set()
        sampler.join(12)
        elapsed = time.monotonic()-started
        (AUDIT/"seed_seconds.txt").write_text(str(elapsed))
    info = load(RUN/"run.json")
    losses = [json.loads(line) for line in (RUN/"losses.jsonl").read_text().splitlines()]
    require([x["step"] for x in losses]==list(range(100,16001,100)) and
            all(math.isfinite(x["total_loss"]) for x in losses), "loss log")
    require((RUN/"DONE").exists() and info["device"]=="cuda" and info["status"]=="complete"
            and info["eligible"] and not info["smoke"] and info["seed"]==SEED and
            info["training_stories"]==10002 and info["model"]==MODEL and
            info["recipe"]=={"steps":16000,"batch":32,"lr":0.0025} and
            info["warmup"]==500 and info["data_sha256"]==data.download(), "training record")
    ck = RUN/"checkpoint.pt"
    digest = sha(ck)
    require(info["checkpoint_sha256"]==digest, "checkpoint digest")
    state = torch.load(ck,map_location="cpu",weights_only=True)
    require({(x,y):z for x,y,z in state["type_rules"]}==derive(),"checkpoint rules")
    rows, missing = summarize(RUN)
    env = load(AUDIT/"environment.json")
    result = ["## T42 revised development run, seed 21101","",
              f"{MODEL}, 16,000 steps, batch 32. {info['device_name']}, {elapsed:.1f} seconds.",
              f"Python {env['python']}, torch {env['torch']}, CUDA {env['cuda']}, "
              f"{env['gpu_bytes']/2**30:.2f} GiB device memory.",
              f"Gradient accumulation {info['gradient_accumulation']}. See full-21101.log for warnings.",
              f"Settings SHA-256 `{env['settings_sha256']}`.",
              f"Checkpoint SHA-256 `{digest}`.","",
              "Counts from individual IDs. On dev_t4 abstention is correct and any answer is wrong.",
              "Missing or malformed predictions stay in the denominator.","",*rows,"",
              "No final panel has been evaluated. No further seed was launched."]
    (AUDIT/"DEVELOPMENT.md").write_text("\n".join(result)+"\n")
    print("\n".join(result),flush=True)
    require(not missing,"Missing or malformed predictions. Stop for review.")


if __name__=="__main__":
    main()
