"""Print the shapes of the batches NeuralBench feeds to a model on emg/pose.

Builds the experiment config exactly as the ``neuralbench`` CLI does
(task config + model YAML + optional dataset variant), creates the
train/val/test DataLoaders with ``Experiment.data.prepare()`` and prints, for
each split, the number of windows and batches and the shape, dtype and value
range of every tensor in the first batch(es). Nothing is trained.

Edit the settings below, then run in the ``neuroai`` conda env:

    python check_dataloader_shapes.py

Batch keys: ``neuro`` = EMG (B, 16, T); ``target`` = joint angles in radians
(B, 20, T); ``subject_id`` = subject index (B, 1); ``channel_positions`` =
electrode coordinates (B, 16, 3). The model receives ``neuro``.
"""

from __future__ import annotations

import torch
from neuralbench.experiment_config import build_experiment_configs
from neuralbench.main import Experiment

# ----------------------------- settings ------------------------------------
MODEL = "cnn1d_pose"   # YAML stem in neuralbench-repo/neuralbench/models/
DATASET = None         # None = default (user_stage); or a stem in
                       # tasks/emg/pose/datasets/, e.g. "heldout_user"
DEVICE = "emg"
TASK = "pose"
FULL = False           # False = small --debug subset (fast, batch size 8);
                       # True = whole dataset (slow: scans every window)
N_BATCHES = 1          # batches to print per split
NUM_WORKERS = None     # None = keep the config value; 0 = main process
BATCH_SIZE = None      # None = keep the config value
# ---------------------------------------------------------------------------


def describe(name: str, x: torch.Tensor) -> str:
    line = f"    {name:<18} shape={tuple(x.shape)!s:<20} dtype={x.dtype}"
    if x.is_floating_point() and x.numel():
        finite = torch.isfinite(x)
        v = x[finite]
        if v.numel():
            line += f"  mean={v.mean():+.3g} std={v.std():.3g} min={v.min():+.3g} max={v.max():+.3g}"
        line += f"  finite={finite.float().mean() * 100:.1f}%"
    return line


def main() -> None:
    configs = build_experiment_configs(
        DEVICE, TASK, model=MODEL, dataset=DATASET, debug=not FULL
    )
    config = configs[0]  # one per seed; the data is the same for all of them
    if NUM_WORKERS is not None:
        config["data.num_workers"] = NUM_WORKERS
    if BATCH_SIZE is not None:
        config["data.batch_size"] = BATCH_SIZE

    exp = Experiment(**config)
    data = exp.data
    print(f"\nmodel={MODEL} dataset={DATASET or 'default (user_stage)'} "
          f"debug_subset={not FULL}")
    print(f"window: start={data.start}s duration={data.duration}s stride={data.stride}s  "
          f"batch_size={data.batch_size}  min_finite_target_fraction="
          f"{data.min_finite_target_fraction}\n")

    loaders = data.prepare()  # logs the "Dataset summary" table

    for split, loader in loaders.items():
        print(f"\n[{split}] windows={len(loader.dataset)}  batches={len(loader)}  "
              f"batch_size={loader.batch_size}")
        for i, batch in enumerate(loader):
            if i >= N_BATCHES:
                break
            print(f"  batch {i}:")
            for key, tensor in batch.data.items():
                print(describe(key, tensor))
    print()


if __name__ == "__main__":
    main()
