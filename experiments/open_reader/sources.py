"""Pin unchanged upstream sources and all T42 Python and JSON inputs."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE/"sources.json"


def scan():
    paths = [p for base in (ROOT/"src/ergt", ROOT/"tests", HERE)
             for p in base.rglob("*") if p.is_file() and p.suffix in (".py",".json")
             and p!=MANIFEST and "__pycache__" not in p.parts]
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def verify():
    expected = json.loads(MANIFEST.read_bytes())
    actual = scan()
    if expected!=actual:
        raise ValueError(sorted(k for k in expected.keys()|actual.keys()
                                if expected.get(k)!=actual.get(k)))
    print(f"Verified {len(actual)} source and configuration digests")


if __name__=="__main__":
    verify()
