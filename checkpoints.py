"""Open every NeuroBOLT checkpoint-epoch*.pth under a folder.

These files are PyTorch dictionaries, not text. The metrics are already in
the filename; this script loads each file and prints the stored keys.

    python checkpoints.py
    python checkpoints.py /path/to/checkpoints
    python checkpoints.py /path/to/checkpoint-epoch0-....pth
"""

import re
import sys
from pathlib import Path

import torch

# Same roots main.py writes, plus a local checkpoints/ folder if present.
_CLUSTER_CHECKPOINT_ROOT = Path(
    "/data/p_03183/personal_workspaces/sheker/NeuroBOLT/checkpoints")
_REPO_CHECKPOINT_ROOT = Path(__file__).resolve().parent / "checkpoints"

_NAME = re.compile(
    r"checkpoint-epoch(?P<epoch>\d+)"
    r"-trcorr(?P<trcorr>[-+0-9.eE]+)"
    r"-valmse(?P<valmse>[-+0-9.eE]+)"
    r"-valcorr(?P<valcorr>[-+0-9.eE]+)"
    r"-testmse(?P<testmse>[-+0-9.eE]+)"
    r"-testcorr(?P<testcorr>[-+0-9.eE]+)\.pth$"
)


def default_roots():
    roots = []
    for root in (_REPO_CHECKPOINT_ROOT, _CLUSTER_CHECKPOINT_ROOT):
        if root.is_dir():
            roots.append(root)
    return roots


def find_checkpoints(paths):
    """Every checkpoint-epoch*.pth under the given files or directories."""
    found = []
    for raw in paths:
        path = Path(raw)
        if path.is_file() and path.suffix == ".pth":
            found.append(path)
        elif path.is_dir():
            found.extend(path.rglob("checkpoint-epoch*.pth"))
        else:
            print(f"Skipping missing path: {path}")
    # Unique, epoch order, then path so subjects stay grouped.
    unique = sorted(set(found), key=lambda p: (_epoch_index(p), str(p)))
    return unique


def _epoch_index(path):
    stem = path.name
    prefix = "checkpoint-epoch"
    if not stem.startswith(prefix) or not stem.endswith(".pth"):
        return -1
    token = stem[len(prefix):-len(".pth")].split("-", 1)[0]
    return int(token) if token.isdigit() else -1


def metrics_from_name(path):
    match = _NAME.search(path.name)
    if match is None:
        return None
    fields = match.groupdict()
    return {key: float(value) if key != "epoch" else int(value)
            for key, value in fields.items()}


def open_checkpoint(path):
    """Load one checkpoint. weights_only=False because it stores args, not just tensors."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt


def describe(path, ckpt):
    model = ckpt.get("model", {})
    n_tensors = len(model) if hasattr(model, "__len__") else 0
    lines = [
        str(path),
        f"  keys: {', '.join(ckpt.keys())}",
        f"  epoch: {ckpt.get('epoch')}",
        f"  model tensors: {n_tensors}",
    ]
    metrics = metrics_from_name(path)
    if metrics is not None:
        lines.append(
            "  from filename:"
            f" epoch {metrics['epoch']}"
            f"  trcorr {metrics['trcorr']:.2f}"
            f"  valmse {metrics['valmse']:.4f}"
            f"  valcorr {metrics['valcorr']:.4f}"
            f"  testmse {metrics['testmse']:.4f}"
            f"  testcorr {metrics['testcorr']:.4f}"
        )
    return "\n".join(lines)


def open_all(paths):
    """Load every matching checkpoint, one at a time, and return (path, ckpt) pairs."""
    files = find_checkpoints(paths)
    opened = []
    for path in files:
        ckpt = open_checkpoint(path)
        print(describe(path, ckpt))
        print()
        opened.append((path, ckpt))
    return opened


def main(argv):
    paths = argv[1:] or [str(root) for root in default_roots()]
    if not paths:
        print(
            "No checkpoint folder found. Pass a directory or a .pth file:\n"
            "  python checkpoints.py /path/to/checkpoints")
        return 1
    files = find_checkpoints(paths)
    if not files:
        print(f"No checkpoint-epoch*.pth files under: {', '.join(paths)}")
        return 1
    print(f"Found {len(files)} checkpoint(s)\n")
    open_all(paths)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
