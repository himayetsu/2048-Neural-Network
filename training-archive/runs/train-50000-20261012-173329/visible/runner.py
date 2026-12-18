import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import traceback
from datetime import datetime, timezone

run = Path(__file__).resolve().parent
state = json.loads((run / "run.json").read_text())
child = None
stopping = False

def update(**values):
    state.update(values)
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary = run / "run.json.tmp"
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(run / "run.json")

def stop(signum, frame):
    global stopping
    stopping = True
    if child is not None and child.poll() is None:
        child.send_signal(signum)

signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
try:
    update(status="starting", runner_pid=os.getpid())
    with (run / "training.log").open("w") as log:
        child = subprocess.Popen(state["command"], cwd=state["working_directory"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        (run / "trainer.pid").write_text(str(child.pid) + "\n")
        update(status="training", trainer_pid=child.pid, started_at=datetime.now(timezone.utc).isoformat())
        code = child.wait()
    completed = int((run / "model.pt.state").read_text().splitlines()[2])
    update(training_exit_code=code, completed_episodes=completed, training_finished_at=datetime.now(timezone.utc).isoformat())
    if code != 0:
        raise RuntimeError(f"Training exited with code {code}; see training.log")
    if stopping or completed != state["target_episodes"]:
        update(status="stopped")
    else:
        with (run / "training.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != state["requested_additional_episodes"] or any(int(row["episode"]) != state["initial_episodes"] + i + 1 for i, row in enumerate(rows)):
            raise RuntimeError("Training metrics do not contain exactly the requested episode sequence")
        if any(not math.isfinite(float(row["loss"])) for row in rows):
            raise RuntimeError("Training produced a non-finite loss")
        update(status="evaluating", training_rows=len(rows), truncated_training_games=sum(int(row["truncated"]) for row in rows))
        with (run / "evaluation.log").open("w") as log:
            child = subprocess.Popen(state["evaluation_command"], cwd=state["working_directory"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            update(evaluation_pid=child.pid)
            code = child.wait()
        if code != 0:
            raise RuntimeError(f"Evaluation exited with code {code}; see evaluation.log")
        with (run / "evaluation.csv").open(newline="") as handle:
            evaluation_rows = list(csv.DictReader(handle))
        if not stopping and len(evaluation_rows) != 200:
            raise RuntimeError(f"Evaluation completed {len(evaluation_rows)} of 200 requested games")
        update(status="stopped" if stopping else "completed", evaluation_exit_code=code, evaluation_games=len(evaluation_rows), evaluation_summary=(run / "evaluation.log").read_text(), finished_at=datetime.now(timezone.utc).isoformat())
except Exception as error:
    update(status="failed", error=str(error))
    traceback.print_exc()
    raise
