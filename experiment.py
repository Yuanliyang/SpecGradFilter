"""Run directories and atomic writes for experiment artifacts."""

import json
import os
from pathlib import Path
import re
import tempfile
from datetime import datetime
from uuid import uuid4


def _atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_json(data, path):
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    _atomic_write(path, lambda stream: stream.write(payload.encode("utf-8")))


def save_torch(data, path):
    import torch
    _atomic_write(path, lambda stream: torch.save(data, stream))


def cpu_state_dict(model):
    # Keep state_dict metadata while making checkpoints portable across devices.
    state = model.state_dict()
    for name, value in state.items():
        state[name] = value.detach().cpu()
    return state


def create_run_dir(args):
    """Reserve a fresh directory, including for repeated or concurrent runs."""
    label = args.save_name.strip()
    if label and (len(label) > 80 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label)):
        raise ValueError("--save-name must be at most 80 letters, digits, '.', '_' or '-', starting with a letter or digit")
    split = f"{args.split_rule}_{args.split_coef}" if args.non_iid else "iid"
    parent = (Path(args.output_dir).expanduser().resolve()
              / f"{args.dataset}_{split}" / args.model / args.method / args.optimizer)
    prefix = f"{label}_" if label else ""
    name = f"{prefix}seed{args.seed}_{datetime.now():%Y%m%d-%H%M%S-%f}_{uuid4().hex[:8]}"
    run_dir = parent / name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir
