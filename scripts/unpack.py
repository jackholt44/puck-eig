"""Recover the git-tracked candidate tables after cloning."""

import gzip
from pathlib import Path

for p in Path("results").glob("e3-*.json.gz"):
    dst = p.with_suffix("")
    if not dst.exists():
        dst.write_bytes(gzip.decompress(p.read_bytes()))
