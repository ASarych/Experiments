import os
import sys
import glob
import random

os.makedirs(r"E:\Qwen3.8-27B-GGUF\DPulse\probe", exist_ok=True)
out_path = r"E:\Qwen3.8-27B-GGUF\DPulse\probe\corpus.txt"

sources = [
    (r"E:\Qwen3.8-27B-GGUF\prismml-looped-src\src", [".cpp", ".h"]),
    (r"E:\Qwen3.8-27B-GGUF\prismml-looped-src\common", [".cpp", ".h"]),
    (r"E:\Qwen3.8-27B-GGUF\prismml-looped-src\docs", [".md"]),
    (r"E:\Qwen3.8-27B-GGUF\DPulse", [".md", ".json"]),
    (r"D:\Runtime", [".ps1", ".py", ".md"]),
    (r"C:\Users\Misya\.gemini\antigravity\brain\989b017b-f634-4467-8023-f88781aad8d5\scratch", [".md", ".py", ".txt"]),
]

files = []
for root, exts in sources:
    if not os.path.isdir(root):
        continue
    for dp, _, fns in os.walk(root):
        if "probe" in dp or "build" in dp:
            continue
        for fn in fns:
            ext = os.path.splitext(fn)[1].lower()
            if ext in exts:
                p = os.path.join(dp, fn)
                try:
                    sz = os.path.getsize(p)
                    if 500 <= sz <= 250_000:
                        files.append(p)
                except OSError:
                    pass

rng = random.Random(42)
rng.shuffle(files)

chunks = []
total_bytes = 0
target_bytes = 1_600_000  # ~320K-450K tokens of mixed code/docs/Russian text

# Prioritize some Russian/English prose and Python/PS1/MD first so we get good diversity
priority = [p for p in files if p.endswith((".md", ".py", ".ps1", ".txt"))]
others = [p for p in files if not p.endswith((".md", ".py", ".ps1", ".txt"))]
ordered = priority + others

for p in ordered:
    if total_bytes >= target_bytes:
        break
    try:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read().strip()
        if len(txt) < 400:
            continue
        # Cap each file to ~16KB so no single file dominates
        if len(txt) > 16000:
            txt = txt[:16000]
        chunks.append(f"\n\n### FILE: {os.path.basename(p)}\n{txt}\n")
        total_bytes += len(chunks[-1].encode("utf-8"))
    except OSError:
        pass

with open(out_path, "w", encoding="utf-8") as f:
    f.write("".join(chunks))

print(f"Wrote {out_path}: {len(chunks)} files, {total_bytes/1024:.1f} KiB")
