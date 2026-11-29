"""Train the BPE tokenizers and cache token arrays; writes results/data_stats.json."""

import json
import time
from pathlib import Path

from minigpt.data import load_dataset

RESULTS = Path(__file__).resolve().parents[1] / "results"

if __name__ == "__main__":
    stats = {}
    for name in ["shakespeare", "tinystories"]:
        t0 = time.perf_counter()
        d = load_dataset(name)
        raw_val = d.tokenizer.decode(d.val.tolist())
        stats[name] = {
            "vocab_size": d.tokenizer.vocab_size,
            "train_tokens": int(len(d.train)),
            "val_tokens": int(len(d.val)),
            "val_bytes_per_token": len(raw_val.encode("utf-8")) / len(d.val),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(name, stats[name])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_stats.json").write_text(json.dumps(stats, indent=2))
