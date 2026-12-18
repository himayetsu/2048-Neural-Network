import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

run = Path(__file__).resolve().parent
state = json.loads((run / "run.json").read_text())
child = None
stopping = False
terminal_available = True

def update(**values):
    state.update(values)
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary = run / "run.json.tmp"
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(run / "run.json")

def echo(line):
    global terminal_available
    if terminal_available:
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
        except OSError:
            terminal_available = False

def stop(signum, frame):
    global stopping
    stopping = True
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT if signum == signal.SIGHUP else signum)

for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(signum, stop)

def execute(command, filename, phase):
    global child
    with (run / filename).open("w", buffering=1) as log:
        child = subprocess.Popen(command, cwd=state["working_directory"], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        (run / (phase + ".pid")).write_text(str(child.pid) + "\n")
        update(status=phase, **{phase + "_pid": child.pid})
        if stopping:
            child.send_signal(signal.SIGINT)
        for line in child.stdout:
            log.write(line)
            echo(line)
        return child.wait()

try:
    if state["status"] != "prepared":
        raise RuntimeError("This run was already launched; do not start a second writer")
    (run / "runner.pid").write_text(str(os.getpid()) + "\n")
    update(status="starting", runner_pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat())
    echo(f"Training {state['requested_additional_episodes']:,} additional games: {state['initial_episodes']:,} -> {state['target_episodes']:,} total\n")
    echo(f"Logs and checkpoints: {run}\nCtrl+C or Esc stops and saves.\n\n")
    code = execute(state["command"], "training.log", "training")
    completed = int((run / "model.pt.state").read_text().splitlines()[2])
    update(training_exit_code=code, completed_episodes=completed, training_finished_at=datetime.now(timezone.utc).isoformat())
    if code != 0:
        raise RuntimeError(f"Training exited with code {code}; see training.log")
    if stopping or completed != state["target_episodes"]:
        update(status="stopped", stopped_at=datetime.now(timezone.utc).isoformat())
        echo(f"Stopped. Saved checkpoint at {completed:,} completed games.\n")
    else:
        count = truncated = 0
        with (run / "training.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                count += 1
                if int(row["episode"]) != state["initial_episodes"] + count:
                    raise RuntimeError(f"Unexpected episode sequence at metrics row {count}")
                if not math.isfinite(float(row["loss"])):
                    raise RuntimeError(f"Non-finite loss at metrics row {count}")
                truncated += int(row["truncated"])
        if count != state["requested_additional_episodes"]:
            raise RuntimeError(f"Recorded {count} of the requested training episodes")
        update(status="training_verified", training_rows=count, truncated_training_games=truncated)
        if stopping:
            update(status="stopped")
        else:
            echo("\nTraining finished. Evaluating on 200 benchmark games...\n")
            code = execute(state["evaluation_command"], "evaluation.log", "evaluating")
            if code != 0:
                raise RuntimeError(f"Evaluation exited with code {code}; see evaluation.log")
            with (run / "evaluation.csv").open(newline="") as handle:
                games = list(csv.DictReader(handle))
            if not stopping and len(games) != 200:
                raise RuntimeError(f"Evaluation completed {len(games)} of 200 requested games")
            update(status="stopped" if stopping else "completed", evaluation_exit_code=code, evaluation_games=len(games),
                   evaluation_summary=(run / "evaluation.log").read_text(), finished_at=datetime.now(timezone.utc).isoformat())
            echo(f"\nFinal status: {state['status']}. Model: {run / 'model.pt'}\n")
except Exception as error:
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)
        child.wait()
    update(status="failed", error=str(error))
    details = traceback.format_exc()
    (run / "runner-error.log").write_text(details)
    echo(details)
    raise
