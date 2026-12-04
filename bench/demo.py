import argparse
import json
import time
from pathlib import Path

import torch

from engine.model import Decoder, load
from engine.pool import PagePool
from engine.request import Request
from engine.scheduler import Scheduler


def main():
    parser = argparse.ArgumentParser(description="Generate A/B/C with page recycling and continuous batching")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--backend", choices=["reference", "triton", "triton-wide", "flashinfer"], default="triton")
    parser.add_argument("--model")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model, tokenizer = load(args.model, args.device)
    decoder = Decoder(model, 32, backend=args.backend)
    start = time.perf_counter()
    eos = model.generation_config.eos_token_id
    sched = Scheduler(decoder, PagePool(32), 2, 128, [eos] if isinstance(eos, int) else eos,
                      clock=lambda: time.perf_counter() - start)
    messages = ["用一句话介绍北京。", "请解释为什么天空是蓝色的。", "列出三种颜色。"]
    for i, (text, limit) in enumerate(zip(messages, (3, 18, 5))):
        ids = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                            tokenize=True, add_generation_prompt=True)
        if i == 2:
            sched.tick()
        sched.submit(Request("ABC"[i], tuple(ids), limit, arrival=sched.clock() if i == 2 else 0.))
    requests = sched.run()
    matches = {}
    for r in requests[1:]:
        solo = Scheduler(decoder, PagePool(32), 1, 128, sched.eos)
        solo.submit(Request(r.id, r.prompt, r.max_new))
        matches[r.id] = solo.run()[0].output == r.output
    result = {"backend": args.backend, "device": args.device, "free_pages_at_end": sched.pool.free_count,
              "matches_standalone": matches,
              "requests": [{"id": r.id, "status": r.status, "tokens": r.output,
                            "text": tokenizer.decode(r.output, skip_special_tokens=True)} for r in requests],
              "trace": sched.trace}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(result["requests"], ensure_ascii=False, indent=2))
    if not all(matches.values()):
        raise SystemExit("batched and independent greedy token sequences differ")


if __name__ == "__main__":
    main()

