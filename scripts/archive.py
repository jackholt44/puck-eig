"""Keep large per-candidate files compressed for version control."""

import gzip
import hashlib
import json
import platform
from pathlib import Path

import numpy
import scipy
import torch

root = Path("results")
for name in ["e3-full", "e3-restricted"]:
    for p in root.glob(f"{name}-*.json"):
        packed = p.with_suffix(".json.gz")
        raw = p.read_bytes()
        packed.write_bytes(gzip.compress(raw, compresslevel=4, mtime=0))
        assert gzip.decompress(packed.read_bytes()) == raw
two = Path("checkpoints/pilot-e0-01/full")
for p in two.glob("e0-*.json"):
    (root / "two" / p.name).write_bytes(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


files = [Path("uv.lock"), Path("data/full/manifest.json"), Path("data/small/manifest.json")]
for pat in ("*.py", "*.sh", "*.toml"):
    for folder in ("src", "tests", "scripts"):
        files.extend(Path(folder).rglob(pat))
for folder in (two, Path("checkpoints/main")):
    files.extend(folder.glob("*.pt"))
    files.extend(folder.glob("mono-*.json"))
files.extend(
    p
    for p in root.rglob("*")
    if p.is_file()
    and p.name != "manifest.json"
    and not p.name.startswith(".")
    and not p.with_suffix(".json.gz").exists()
)
doc = dict(
    python=platform.python_version(),
    system=platform.platform(),
    torch=torch.__version__,
    numpy=numpy.__version__,
    scipy=scipy.__version__,
    sha256={str(p): digest(p) for p in sorted(files)},
)
(root / "manifest.json").write_text(json.dumps(doc, indent=2))
