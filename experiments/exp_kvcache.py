"""Generation throughput with vs without the KV cache.

Speed does not depend on the weight values, so randomly initialized models
are used (labelled as such in the results). Context length is 512 so the
quadratic cost of uncached decoding is visible. For each setting we generate
N tokens from a 1-token prompt (greedy, batch 1), repeat 3 times and keep the
median. Also checks that cached and uncached greedy outputs are identical.

Note: the laptop was shared with other training jobs while this ran, so
absolute numbers are noisy; the cached/uncached ratio is the meaningful part.
"""

import json
import statistics
import time
from pathlib import Path

import torch

from minigpt.model import GPT, GPTConfig
from minigpt.sampling import generate

OUT = Path(__file__).resolve().parents[1] / "results" / "kvcache.json"
MODELS = {"d128_L4": (128, 4, 4), "d192_L6": (192, 6, 6)}
LENGTHS = [64, 128, 256, 511]

if __name__ == "__main__":
    torch.set_num_threads(3)
    rows = []
    for mname, (d, L, H) in MODELS.items():
        torch.manual_seed(0)
        cfg = GPTConfig(vocab_size=2048, block_size=512, n_layer=L, n_head=H, d_model=d, pos_encoding="rope")
        model = GPT(cfg).eval()
        prompt = torch.zeros(1, 1, dtype=torch.long)
        for n in LENGTHS:
            res = {}
            outs = {}
            for use_cache in (True, False):
                times = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    outs[use_cache] = generate(model, prompt, n, temperature=0.0, use_cache=use_cache)
                    times.append(time.perf_counter() - t0)
                res[use_cache] = n / statistics.median(times)
            row = {"model": mname, "params_total": model.num_params(False), "new_tokens": n,
                   "tok_per_s_cache": res[True], "tok_per_s_no_cache": res[False],
                   "speedup": res[True] / res[False], "identical_output": bool(torch.equal(outs[True], outs[False]))}
            print(row, flush=True)
            rows.append(row)
    OUT.write_text(json.dumps({"note": "random-init weights; shared CPU, 3 threads; median of 3", "rows": rows}, indent=1))
