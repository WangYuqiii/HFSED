"""Export only HFSED's trained adapters from a trusted local checkpoint.

The historical checkpoint embeds the frozen Stable Diffusion backbone.  The
compact form is compatible with the existing inference loader, which starts
from the public backbone and loads adapters with strict=False.
"""

import argparse
import hashlib
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error(f"Refusing to overwrite {args.destination}")

    # Only load checkpoints produced locally and trusted by the operator.
    original = torch.load(args.source, map_location="cpu", weights_only=False)
    state = original["unet_lora"]
    adapter = {name: tensor for name, tensor in state.items() if "lora_" in name}
    if len(adapter) != 256 or "ssam" not in original:
        raise ValueError("Unexpected checkpoint structure; refusing export")

    settings = dict(original.get("loss_weights", {}))
    for key in ("data_root", "detector_path", "start_ckpt"):
        settings.pop(key, None)
    settings["compact_checkpoint"] = True
    release = {
        "epoch": original["epoch"],
        "checkpoint_role": "public_release",
        "protocol_version": original.get("protocol_version", ""),
        "source_checkpoint_sha256": sha256(args.source),
        "unet_lora": adapter,
        "unet_lora_compact": True,
        "ssam": original["ssam"],
        "loss_weights": settings,
    }
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(release, args.destination)
    loaded = torch.load(args.destination, map_location="cpu", weights_only=False)
    if set(loaded["unet_lora"]) != set(adapter):
        raise AssertionError("Exported adapter keys changed")
    for name, tensor in adapter.items():
        if not torch.equal(loaded["unet_lora"][name], tensor):
            raise AssertionError(f"Exported adapter changed: {name}")
    print(f"Adapter tensors: {len(adapter)}")
    print(f"Source SHA256: {release['source_checkpoint_sha256']}")
    print(f"Export SHA256: {sha256(args.destination)}")
    print(f"Export bytes: {args.destination.stat().st_size}")


if __name__ == "__main__":
    main()
