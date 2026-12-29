"""Make an isolated source copy with only the three T42 checksum substitutions."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = {
    "data.py": {
        "nt3/train.csv": "a526b464e4130c3e148b8cd1d3812821bbe20bd74fb3b4ceaa99c8056713376a",
        "nt3/validation.csv": "def9b8c777242ada5e8beb358732acee685f69b2f6704fc9fabd5767008cd1a1"
    },
    "wordvec.py": {
        "word_vectors/glove.6B.100d.top50k.pt": "3faa1a464028755ec4b0b4da83501be3147ccc4218b1c0c6d22f7a915096625b"
    }
}


def stage(home):
    m = json.loads((HERE/"sha256.json").read_bytes())
    for key, digest in m.items():
        if hashlib.sha256((home/"nt3/data"/key).read_bytes()).hexdigest()!=digest:
            raise ValueError("Unexpected input: "+key)
    root = home/"reader_src"
    if root.exists() or ROOT in home.parents or home == ROOT:
        raise ValueError("Choose an unused ERGT_HOME outside the source tree")
    shutil.copytree(ROOT/"src/ergt", root/"ergt", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, table in OLD.items():
        path = root/"ergt/nt3"/name
        content = path.read_bytes()
        for key, old in table.items():
            if content.count(old.encode())!=1:
                raise ValueError("Unknown source revision: "+name)
            content = content.replace(old.encode(),m[key].encode())
        path.write_bytes(content)
    return root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-smoke",action="store_true")
    opts = parser.parse_args()
    home = Path(os.environ["ERGT_HOME"]).resolve()
    env = dict(os.environ, PYTHONPATH=str(stage(home)), ERGT_NT_TINY="1", PYTHONUNBUFFERED="1")
    for command in (["test_open.py","-v"], ["tiny.py"]+(["--cpu-smoke"] if opts.cpu_smoke else [])):
        print("Running", command, flush=True)
        subprocess.run([sys.executable,*command],env=env,cwd=HERE,check=True)


if __name__ == "__main__":
    main()
