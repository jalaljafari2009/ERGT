"""Build ERGT's local vector file exclusively from the Stanford release."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import torch
from ergt.nt3.runtime import PACKAGE_ROOT

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_bytes())
TARGET = PACKAGE_ROOT / "data/word_vectors/glove.6B.100d.top50k.pt"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make(archive):
    if sha(archive) != CONFIG["glove_archive_sha256"]:
        raise ValueError("Unexpected GloVe archive hash")
    words, rows = [], []
    with zipfile.ZipFile(archive) as z, z.open("glove.6B.100d.txt") as f:
        for i in range(50000):
            word, *values = f.readline().decode("utf-8").split()
            if len(values) != 100:
                raise ValueError(i)
            words.append(word)
            rows.append(list(map(float, values)))
    vectors = torch.tensor(rows, dtype=torch.float32)
    if len(set(words)) != 50000 or not torch.isfinite(vectors).all():
        raise ValueError("Invalid GloVe subset")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        raise FileExistsError(TARGET)
    torch.save({"words": words, "vectors": vectors}, TARGET)
    print(sha(TARGET), TARGET.name)


if __name__ == "__main__":
    make(Path(sys.argv[1]))
