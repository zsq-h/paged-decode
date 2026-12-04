"""Offline compile the production BF16 kernel for A100; no GPU execution or timing."""
import hashlib
import json
from pathlib import Path
import argparse

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from kernels.paged_decode import _decode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    sig = dict(Q="*bf16", K="*bf16", V="*bf16", TABLE="*i32", LENGTHS="*i32",
               OUT="*bf16", TABLE_STRIDE="i32", HQ="constexpr", HK="constexpr",
               D="constexpr", PAGE="constexpr", BLOCK="constexpr")
    src = ASTSource(_decode, sig, constexprs=dict(HQ=14, HK=2, D=64, PAGE=16, BLOCK=16))
    result = triton.compile(src, target=GPUTarget("cuda", 80, 32), options={"num_warps":4})
    cubin = result.asm["cubin"]
    report = dict(target="sm80", triton=triton.__version__, cubin_bytes=len(cubin),
                  sha256=hashlib.sha256(cubin).hexdigest(), executed_on_gpu=False)
    print(json.dumps(report))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()

