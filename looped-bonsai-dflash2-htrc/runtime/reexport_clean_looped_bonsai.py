import json
import sys
from pathlib import Path

SRC_TOOLS = Path(r"E:\Qwen3.8-27B-GGUF\prismml-looped-src\tools\loopedqwen-convert")
SRC_GGUF = Path(r"E:\Qwen3.8-27B-GGUF\prismml-looped-src\gguf-py")
sys.path.insert(0, str(SRC_GGUF))
sys.path.insert(0, str(SRC_TOOLS))

import gguf  # noqa: E402
import export_adapter_overlay as eao  # noqa: E402
from convert_looped_qwen35 import c1_table, load_safetensors  # noqa: E402

CKPT = Path(r"E:\Qwen3.8-27B-GGUF\Looped-v3.1\ckpt_200.safetensors")
CKPT_JSON = Path(r"E:\Qwen3.8-27B-GGUF\Looped-v3.1\ckpt_200.json")
BASE = Path(r"C:\Bonsai-2.5\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
MTP = Path(r"E:\Qwen3.8-27B-GGUF\Looped-v3.1\model-mtp.safetensors")
OUT = Path(r"E:\Qwen3.8-27B-GGUF\Looped-v3.1\Bonsai-2.5-27B-PTQ1_0-Looped-v3.1.gguf")


def main():
    if OUT.exists():
        print(f"Removing old 65-block export: {OUT} ({OUT.stat().st_size:,} B)", flush=True)
        OUT.unlink()

    meta = json.loads(CKPT_JSON.read_text(encoding="utf-8"))
    cfg = meta["loop_config"]
    t_max = meta["T_max"]

    ckpt = load_safetensors(str(CKPT))
    overlay, counts = eao.build_overlay(ckpt, cfg, t_max, "f32")
    kvs = eao.apply_loopcd(c1_table(cfg, t_max), cfg)

    # Override block_count=64 (trunk only, stripping old blk.64 MTP head)
    n_phys = 64
    nl = n_phys + (int(t_max) - 1) * (int(cfg["core_end"]) - int(cfg["core_start"]))  # 64 + 48 = 112
    assert nl == 112, f"Expected nl=112, got {nl}"

    V = gguf.GGUFValueType
    kvs["qwen35_looped.block_count"] = (n_phys, V.UINT32)
    kvs["qwen35_looped.nextn_predict_layers"] = (1, V.UINT32)

    base_reader = gguf.GGUFReader(str(BASE))
    base_arch = base_reader.fields[gguf.Keys.General.ARCHITECTURE].contents()

    entries = [(name, arr, None) for name, arr in overlay]
    entries += eao.head_from_mtp(str(MTP), nl, "q4_0")

    skip = {name for name, _, _ in entries}
    # Strip the base file's old stock MTP head at blk.64.*
    old_blk64 = {t.name for t in base_reader.tensors if t.name.startswith("blk.64.")}
    skip |= old_blk64
    print(f"Stripping {len(old_blk64)} base blk.64.* tensors; placing new Q4_0 MTP head at blk.{nl}.*", flush=True)

    eao.write_gguf(str(OUT), entries, kvs, base_reader, base_arch, skip)
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} B)", flush=True)

    # Verify invariants
    r = gguf.GGUFReader(str(OUT))
    bc = int(r.fields["qwen35_looped.block_count"].contents())
    nn = int(r.fields["qwen35_looped.nextn_predict_layers"].contents())
    c64 = sum(1 for t in r.tensors if t.name.startswith("blk.64."))
    c112 = sum(1 for t in r.tensors if t.name.startswith("blk.112."))
    c113 = sum(1 for t in r.tensors if t.name.startswith("blk.113."))
    print(f"VERIFY: block_count={bc} nextn={nn} blk.64={c64} blk.112={c112} blk.113={c113} counts={counts}", flush=True)
    assert bc == 64 and nn == 1 and c64 == 0 and c112 == 15 and c113 == 0, "Verification failed!"
    print("CLEAN LOOPED BONSAI GGUF VERIFIED OK", flush=True)


if __name__ == "__main__":
    main()
