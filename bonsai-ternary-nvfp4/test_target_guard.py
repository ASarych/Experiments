"""Exercise the actual preprocessor guard without compiling or running CUDA."""
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
COMPILER = os.environ.get("CXX", "c++")
CASES = [
    ({}, True),  # nvcc host pass
    ({"__CUDA_ARCH__": 1200}, False),
    ({"__CUDA_ARCH__": 1210}, False),
    ({"__CUDA_ARCH__": 890}, False),
    ({"__CUDA_ARCH__": 1000, "__CUDA_ARCH_SPECIFIC__": 1000}, False),
    ({"__CUDA_ARCH__": 1200, "__CUDA_ARCH_SPECIFIC__": 1200}, True),
    ({"__CUDA_ARCH__": 1200, "__CUDA_ARCH_FAMILY_SPECIFIC__": 1200}, True),
    ({"__CUDA_ARCH__": 1210, "__CUDA_ARCH_SPECIFIC__": 1210}, True),
    ({"__CUDA_ARCH__": 1210, "__CUDA_ARCH_FAMILY_SPECIFIC__": 1200}, True),
    ({"__CUDA_ARCH__": 1200, "__CUDA_ARCH_FEAT_SM120_ALL": 1}, True),
    ({"__CUDA_ARCH__": 1210, "__CUDA_ARCH_FEAT_SM121_ALL": 1}, True),
    ({"__CUDA_ARCH__": 1300, "__CUDA_ARCH_FAMILY_SPECIFIC__": 1300}, False),
]

def main():
    source = (HERE / "nvfp4_target.h").read_text(encoding="utf-8")
    for macros, accepted in CASES:
        proc = subprocess.run([COMPILER, "-x", "c++", "-fsyntax-only",
                               *(f"-D{k}={v}" for k,v in macros.items()), "-"],
                              input=source, text=True, capture_output=True)
        assert (proc.returncode == 0) == accepted, (macros, proc.stderr)
        if not accepted:
            assert "NVFP4 MMA requires" in proc.stderr
    print(f"PASS: {len(CASES)} architecture guard cases")

if __name__ == "__main__":
    main()
