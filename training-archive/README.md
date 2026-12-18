# 2048 training archive

The October 2026 experiments include 50 checkpoint files under `runs/` and 11 additional checkpoints from development and verification. A checkpoint can recur in multiple runs. Where present, keep the matching `.pt.state` and `.pt.milestones` files beside the model.

## Restore checkpoints and evaluate the latest CPU model

Each `.pt.unpacked` directory exposes the original PyTorch files for inspection. The Python 3 helper restores the tensor data, model code, metadata and companion files into a new directory. The outer ZIP headers change, so whole-file hashes in historical run records differ from the restored files.

After building the executable, run these commands from the repository root. Choose an unused output path so existing checkpoints stay intact.

```sh
python3 training-archive/restore_checkpoints.py build/restored
./build/2048_ai --eval --device cpu --no-render --episodes 1 \
  --model build/restored/runs/AppleTrain-10000000-cpu-20261013-144438/model.pt
```

The CPU run stopped after 1,721,260 games. The 10 million in the folder name was its target. The same folder includes the selected `best.pt` snapshot.

## Historical scripts and settings

Each run directory preserves the available scripts, checkpoints, and run settings. Machine-specific paths were converted to paths relative to the repository root, and local process IDs were removed. The macOS Terminal launchers assume a checkout at `~/Personal/2048` with `python3` on the path.

For experiments, copy the relevant folders into a fresh checkout under `build/` and rebuild the required executables. Some scripts expect a copy of `2048_ai` in their run directory or a prepared run configuration. Recorded statuses describe past runs. Logs, per-game CSV files and compiled programs are excluded.
