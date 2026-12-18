"""Recreate the archived LibTorch checkpoints in a new directory without loading them."""

import argparse
from pathlib import Path
import shutil
from zipfile import ZipFile


def restore(output):
    root = Path(__file__).resolve().parent
    if output.resolve() == root or root in output.resolve().parents:
        raise ValueError("Choose an output directory outside the training archive")
    output.mkdir(parents=True, exist_ok=False)
    count = 0
    for folder in sorted(root.rglob("*.pt.unpacked")):
        checkpoint = output / folder.relative_to(root).with_suffix("")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(checkpoint, "x") as model:
            for member in sorted(folder.rglob("*")):
                if member.is_file():
                    model.writestr(member.relative_to(folder).as_posix(), member.read_bytes())
        for suffix in (".state", ".milestones"):
            source = folder.with_suffix(suffix)
            if source.is_file():
                shutil.copyfile(source, checkpoint.with_suffix(".pt" + suffix))
        count += 1
    print(f"Restored {count} checkpoints under {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the restored files")
    restore(parser.parse_args().output)
