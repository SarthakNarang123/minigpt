"""Download the two raw corpora into data/ (gitignored).

* TinyShakespeare: Karpathy (2015), char-rnn repository.
* TinyStories validation file: Eldan & Li (2023), Hugging Face dataset roneneldan/TinyStories.
"""

import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
FILES = {
    "tinyshakespeare.txt": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "tinystories_valid.txt": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
}

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, url in FILES.items():
        path = DATA / name
        if path.exists():
            print(f"{name}: already present")
            continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, path)
        print(f"  {path.stat().st_size:,} bytes")
