"""Reproducible long prompts that fill over 8 GiB of valid Qwen2.5-7B KV."""
import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(2026)
    rows = []
    for i in range(10):
        prompt = 18752 if i < 8 else 128
        rows.append(dict(id=str(i), prompt=[rng.randrange(100,9000) for _ in range(prompt)],
                         max_new=16 if i%2 else 4, arrival_ms=0 if i < 8 else 5*(i-7)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows), encoding="utf8")


if __name__ == "__main__":
    main()
