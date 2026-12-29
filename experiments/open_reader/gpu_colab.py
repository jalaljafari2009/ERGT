# Upload T42_R3_inputs.zip when asked. Revalidate first, then run only seed 21101.
from google.colab import files
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, tempfile, time, traceback, zipfile
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Select Runtime > Change runtime type > GPU, then run again.")
work = Path(tempfile.mkdtemp(prefix="T42-", dir="/content"))
print("GPU", torch.cuda.get_device_name(0), "CUDA", torch.version.cuda)
print("Choose T42_R3_inputs.zip")
uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError("Choose the one inputs ZIP")
raw = next(iter(uploaded.values()))
if hashlib.sha256(raw).hexdigest() != "__INPUT_HASH__":
    raise ValueError("Wrong or corrupted upload. Use T42_inputs.zip from the same bundle.")
archive = work/"inputs.zip"
archive.write_bytes(raw)
del uploaded, raw
home, repo = work/"home", work/"ERGT"
out = home/"audit"
out.mkdir(parents=True)
env = dict(os.environ, ERGT_HOME=str(home), ERGT_NT_TINY="1", PYTHONPATH=str(repo/"src"),
           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
timings = {}

def run(label, args):
    start = time.perf_counter()
    try:
        with (out/(label+".log")).open("w") as f:
            with subprocess.Popen(args, cwd=repo, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace") as p:
                for line in p.stdout:
                    print(line,end="")
                    f.write(line)
                    f.flush()
                if p.wait():
                    raise RuntimeError(label+" failed. Inspect "+label+".log")
    finally:
        timings[label] = round(time.perf_counter()-start,3)

ok = False
try:
    start = time.perf_counter()
    with zipfile.ZipFile(archive) as z:
        z.extractall(work)
    timings["unpack"] = round(time.perf_counter()-start,3)
    exp = repo/"experiments/open_reader"
    for file in ("config.json","sha256.json","sources.json"):
        shutil.copyfile(exp/file,out/file)
    run("gpu-info",["nvidia-smi"])
    import importlib.metadata as metadata
    (out/"versions.json").write_text(json.dumps({p.name:p.version for p in metadata.distributions()},indent=2))
    run("sources",[sys.executable,"experiments/open_reader/sources.py"])
    run("baseline",[sys.executable,"-m","unittest","discover","-s","tests"])
    run("verify-and-tiny",[sys.executable,"experiments/open_reader/stage.py"])
    report = out/"REPORT.md"
    run_dir = home/"nt3/results/_tiny_final/ergt_identity/seed_21101"
    info = json.loads((run_dir/"run.json").read_bytes())
    if info["device"]!="cuda" or not info["smoke"] or info["eligible"] or info["recipe"]["steps"]!=20:
        raise RuntimeError("Wrong run type")
    print(report.read_text())
    env.pop("ERGT_NT_TINY")
    env["PYTHONPATH"] = str(home/"reader_src")
    print("Tiny passed. Starting seed 21101 only. Keep this runtime connected.")
    run("full-21101",[sys.executable,"experiments/open_reader/seed.py"])
    ok = True
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc())
    raise
finally:
    (out/"stage_seconds.json").write_text(json.dumps(timings,indent=2))
    dest = work/("T42_SEED21101_REPORT.zip" if ok else "T42_R3_FAILED.zip")
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED) as z:
        for directory in (out, home/"nt3/results", home/"nt3/data/nt3/_tiny_panels", home/"nt3/data/nt3/panels"):
            for path in sorted(directory.rglob("*")):
                if path.is_file() and path.suffix in (".md",".log",".json",".jsonl",".csv",".txt",""):
                    z.write(path,path.relative_to(home))
    ck = home/"nt3/results/final/ergt_identity/seed_21101/checkpoint.pt"
    if ck.is_file():
        copy = work/"T42_21101.pt"
        shutil.copyfile(ck,copy)
        print("Keep this checkpoint separately:",copy,hashlib.sha256(copy.read_bytes()).hexdigest())
        with zipfile.ZipFile(work/"T42_21101_KEEP.zip","w") as backup:
            backup.write(copy,copy.name)
            backup.write(dest,dest.name)
        print("Local backup in Files:",work/"T42_21101_KEEP.zip")
    print("Send this report only:",dest)
    if ck.is_file():
        files.download(str(copy))
    files.download(str(dest))
