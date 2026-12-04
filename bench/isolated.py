"""Run 7B replay policies in fresh CUDA processes and sample board memory externally."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool-gib", type=float, default=9)
    parser.add_argument("--max-length", type=int, default=20480)
    parser.add_argument("--trace", type=Path)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    summaries, runs, memory, shared = [], [], {}, None
    for policy in "ABFG":
        directory = a.output/policy
        directory.mkdir(exist_ok=True)
        cmd = [sys.executable,"-m","bench.replay","--model",a.model,"--policies",policy,"--output",str(directory),
               "--max-length",str(a.max_length),"--pool-gib",str(a.pool_gib)]
        if a.trace:
            cmd += ["--trace",str(a.trace)]
        with (directory/"board.csv").open("wb") as log:
            sampler = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used",
                "--format=csv,noheader,nounits","-lms","200"],stdout=log)
            try:
                subprocess.run(cmd,check=True)
            finally:
                sampler.terminate()
                sampler.wait()
        with (directory/"board.csv").open() as f:
            memory[policy] = max(int(row[1].strip()) for row in csv.reader(f) if len(row)==2)/1024
        trace = (directory/"trace.json").read_bytes()
        if shared is None:
            shared = trace
        elif trace != shared:
            raise ValueError("input trace differs across policies")
        summaries.extend(list(csv.DictReader((directory/"summary.csv").read_text().splitlines())))
        runs.extend((directory/"runs.jsonl").read_text().splitlines())
    (a.output/"trace.json").write_bytes(shared)
    env = json.loads((directory/"environment.json").read_text())
    env.update(fresh_process_per_policy=True, board_sample_interval_ms=200)
    (a.output/"environment.json").write_text(json.dumps(env,indent=2))
    (a.output/"board-peak-gib.json").write_text(json.dumps(memory,indent=2))
    (a.output/"runs.jsonl").write_text("\n".join(runs)+"\n")
    with (a.output/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)


if __name__=="__main__":
    main()
