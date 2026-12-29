"""Build a matched notebook and input archive with no account or network requirement for ERGT."""
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE/"config.json").read_bytes())
MANIFEST = json.loads((HERE/"sha256.json").read_bytes())
EXPERIMENT = ("sources.py","sources.json","Frame_review.md","REVIEW_CHANGES.md","review.py",
              "evidence/revision3-tiny.log","evidence/revision3-rules.json","evidence/revision3-audit.json",
              "build.py","test_open.py","tiny.py","stage.py","report.py","vec.py","gpu_colab.py",
              "bundle.py","language.py","logic.py","seed.py","panels.py","patterns.json","evidence/phase2-tiny.log","evidence/rules.json","config.json","sha256.json","names.json","frames.json","README.md","LICENSE")


def pack(folder):
    from sources import verify
    verify()
    home = Path(os.environ["ERGT_HOME"]).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    archive = folder/"T42_R3_inputs.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        def put(key, content):
            z.writestr(zipfile.ZipInfo(key, (2026,12,29,0,0,0)),content,zipfile.ZIP_DEFLATED)
        # Obtain unchanged code and test fixtures directly from the fixed Git object.
        import io
        tree = subprocess.check_output(["git","archive","--format=zip",CONFIG["upstream"],
            "src","tests","examples","experiments/persistent_geometry/modules","LICENSE","README.md","THIRD_PARTY.md","pyproject.toml",
            "docs/REPRODUCE.md","docs/DATA_AND_MODELS.md","CONTRIBUTING.md"],cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(tree)) as upstream:
            for name in sorted(upstream.namelist()):
                if not name.endswith("/"):
                    put("ERGT/"+name,upstream.read(name))
        for name in EXPERIMENT:
            put("ERGT/experiments/open_reader/"+name,(HERE/name).read_bytes())
        for name,digest in MANIFEST.items():
            content = (home/"nt3/data"/name).read_bytes()
            if hashlib.sha256(content).hexdigest()!=digest:
                raise ValueError(name)
            put("home/nt3/data/"+name,content)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    code = (HERE/"gpu_colab.py").read_text(encoding="utf-8").replace("__INPUT_HASH__",checksum)
    compile(code,"colab","exec")
    intro = """# T42 • Open Reader | Revised frames | Single GPU seed
**Seed 21101 only · Tiny then 16,000 steps · no final tests**

1. Select **Runtime → Change runtime type → A100 GPU if available, otherwise the best available GPU**.
2. Run the cell and select **T42_R3_inputs.zip** from the same package.
3. Stay connected. Keep T42_21101.pt privately and send only T42_SEED21101_REPORT.zip.
4. If downloads are blocked, save the printed T42_21101_KEEP.zip via Files before disconnecting.
An interrupted Colab runtime can lose files. Training restarts from zero. No other seed will start.

This uses temporary storage. No Drive mount, GitHub token, checkpoint upload or final panels.
The ZIP contains original stories, ERGT code and a verified GloVe subset. See the enclosed license notes.
"""
    nb = {"nbformat":4,"nbformat_minor":5,
          "metadata":{"accelerator":"GPU","kernelspec":{"name":"python3","display_name":"Python 3"},
                      "colab":{"gpuType":"A100","name":"T42_R3_21101.ipynb"}},
          "cells":[{"id":"guide","cell_type":"markdown","metadata":{},"source":intro.splitlines(True)},
                   {"id":"run-21101","cell_type":"code","metadata":{},"source":code.splitlines(True),
                    "outputs":[],"execution_count":None}]}
    (folder/"T42_R3_21101.ipynb").write_text(json.dumps(nb,indent=1),encoding="utf-8")
    print(archive,checksum)


if __name__=="__main__":
    pack(Path(sys.argv[1]).resolve())
