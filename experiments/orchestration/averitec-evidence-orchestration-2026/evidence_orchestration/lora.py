"""Convert the released PEFT adapters to the layout SGLang serves for Qwen3.5 (split in_proj_q/k/v plus in_proj_z).

    uv run python -m evidence_orchestration.lora --adapter shared --out adapters/shared [--source DIR]

Without --source the adapter is downloaded from the Hugging Face repository below.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

REPOSITORY = "olehmell/qwen3.5-4b-averitec-role-lora"
ADAPTERS = ("shared", "agent", "extractor", "finalizer")
FILES = ("adapter_config.json", "adapter_model.safetensors")
LINEAR_VALUE_DIM = 4096  # Qwen3.5-4B Gated DeltaNet value dimension (rows of in_proj_z)


def module_of(tensor_name: str) -> str:
    return tensor_name.split(".lora_")[0].rsplit(".", 1)[-1]


def read_safetensors(data: bytes) -> tuple[dict, bytes]:
    (length,) = struct.unpack("<Q", data[:8])
    return json.loads(data[8:8 + length]), data[8 + length:]


def encode_safetensors(header: dict, payload: bytes) -> bytes:
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + payload


def to_sglang_layout(config_bytes: bytes, weights_bytes: bytes, value_dim: int = LINEAR_VALUE_DIM) -> tuple[bytes, bytes]:
    """Rewrite PEFT in_proj_qkv LoRA as the split in_proj_q/k/v form that SGLang stacks into in_proj_qkvz.

    The shared lora_A is copied to q, k and v, and lora_B is cut along its output rows, so B_qkv @ A equals the
    concatenation of the three slices exactly. in_proj_z stays as it is.
    """
    header, payload = read_safetensors(weights_bytes)
    metadata = header.pop("__metadata__", None)
    tensors = []
    for name, entry in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
        start, end = entry["data_offsets"]
        data, shape = payload[start:end], entry["shape"]
        if ".in_proj_qkv." not in name:
            tensors.append((name, entry["dtype"], shape, data))
        elif ".lora_A." in name:
            tensors += [(name.replace("in_proj_qkv", "in_proj_" + part), entry["dtype"], shape, data) for part in "qkv"]
        else:
            rows, rank = shape
            key_dim = (rows - value_dim) // 2
            if not (key_dim > 0 and 2 * key_dim + value_dim == rows):
                raise ValueError("unexpected in_proj_qkv lora_B shape")
            row_bytes = len(data) // rows
            for part, (low, high) in zip("qkv", ((0, key_dim), (key_dim, 2 * key_dim), (2 * key_dim, rows))):
                tensors.append((name.replace("in_proj_qkv", "in_proj_" + part), entry["dtype"], [high - low, rank],
                                data[low * row_bytes:high * row_bytes]))
    if {e["shape"][0] for n, e in header.items() if ".in_proj_z.lora_B." in n} != {value_dim}:
        raise ValueError("in_proj_z lora_B rows differ from the value dimension")
    new_header, offset = ({} if metadata is None else {"__metadata__": metadata}), 0
    for name, dtype, shape, data in tensors:
        new_header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    config = json.loads(config_bytes)
    targets = [name for name in config["target_modules"] if name not in ("in_proj_qkv", "in_proj_z")]
    if len(targets) != len(config["target_modules"]) - 2:
        raise ValueError("adapter lacks in_proj_qkv or in_proj_z")
    config["target_modules"] = targets + ["in_proj_qkvz"]
    new_config = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    return new_config, encode_safetensors(new_header, b"".join(data for *_, data in tensors))


def sglang_config(config_bytes: bytes, model_id: str = "Qwen/Qwen3.5-4B") -> bytes:
    """PEFT writes qualified targets (linear_attn.in_proj_qkv); the layout rewrite and SGLang use module names."""
    config = json.loads(config_bytes)
    config["target_modules"] = sorted({name.rsplit(".", 1)[-1] for name in config["target_modules"]})
    config["base_model_name_or_path"] = model_id
    return json.dumps(config, indent=2, sort_keys=True).encode()


def convert(source: Path, out: Path) -> dict:
    data = {f: (source / f).read_bytes() for f in FILES}
    config, weights = to_sglang_layout(sglang_config(data[FILES[0]]), data[FILES[1]])
    modules = {module_of(k) for k in read_safetensors(weights)[0] if k != "__metadata__"}
    if modules & {"in_proj_qkv", "in_proj_a", "in_proj_b"} or not {"in_proj_q", "in_proj_k", "in_proj_v",
                                                                     "in_proj_z", "out_proj"} <= modules:
        raise ValueError(f"{source}: unexpected modules after conversion: {sorted(modules)}")
    out.mkdir(parents=True, exist_ok=True)
    (out / FILES[0]).write_bytes(config)
    (out / FILES[1]).write_bytes(weights)
    return {"out": str(out), "modules": sorted(modules)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", choices=ADAPTERS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="local PEFT adapter folder instead of the Hugging Face download")
    args = parser.parse_args()
    source = args.source
    if source is None:
        from huggingface_hub import snapshot_download

        source = Path(snapshot_download(REPOSITORY, allow_patterns=[f"{args.adapter}/*"])) / args.adapter
    print(json.dumps(convert(source, args.out)))


if __name__ == "__main__":
    main()
