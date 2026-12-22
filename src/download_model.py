"""Download Qwen2.5-1.5B-Instruct instruction-tuned weights from a Hugging Face mirror.

The default destination is models/Qwen2.5-1.5B-Instruct.
"""
import subprocess
import time
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
BASE = "https://hf-mirror.com/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/"
FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
]


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        out = OUTDIR / filename
        if out.exists() and out.stat().st_size > 0:
            print("exists", filename, out.stat().st_size, flush=True)
            continue
        start = time.time()
        result = subprocess.run(
            ["curl.exe", "-L", "--ssl-no-revoke", "--max-time", "3600", "-o", str(out), BASE + filename],
            capture_output=True,
        )
        print(filename, result.returncode, round(time.time() - start), out.stat().st_size if out.exists() else 0, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
