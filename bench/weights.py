"""Verify a local sharded safetensors checkpoint and record its identity."""
import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if list(a.model.rglob("*.incomplete")):
        raise ValueError("checkpoint download has incomplete files")
    index = json.loads((a.model/"model.safetensors.index.json").read_text())["weight_map"]
    receipt = {}
    for filename in sorted(set(index.values())):
        path = a.model/filename
        with path.open("rb") as f:
            digest = hashlib.file_digest(f,"sha256").hexdigest()
        with safe_open(str(path), framework="pt") as shard:
            if set(shard.keys()) != {k for k,v in index.items() if v==filename}:
                raise ValueError(f"index mismatch in {filename}")
        revision = None
        metadata = a.model/".cache/huggingface/download"/(filename+".metadata")
        if metadata.exists():
            revision, etag, *_ = metadata.read_text().splitlines()
            if len(etag)==64 and digest!=etag:
                raise ValueError(f"shard checksum mismatch in {filename}")
        receipt[filename] = dict(revision=revision,sha256=digest,bytes=path.stat().st_size,
                                 tensors=sum(v==filename for v in index.values()))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(receipt,indent=2))


if __name__ == "__main__":
    main()
