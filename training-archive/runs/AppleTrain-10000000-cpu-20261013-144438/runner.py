"""Visible, checkpointed continuation; launch only after root prepares run.json.

Required metadata: status='prepared', working_directory, initial_episodes,
target_episodes >= initial_episodes, command (training argv), evaluation_command
(eval argv), and training_seed. benchmark_initial_best remeasures copied best.pt
before training; otherwise initial_best_metrics must describe selection seeds.
Optional: initialization_command, initialize_training_from_best, chunk_episodes
(50000), selection_evaluation_seed (20000000), final_best_evaluation_seed
(30000000). Training flags are preserved; evaluation explicitly enables lookahead.
"""

import csv
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback


FIELDS = ["episode", "score", "max_tile", "steps", "truncated", "loss", "epsilon"]
UINT32_MAX = 2 ** 32 - 1


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def positive_integer(value, name, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise RuntimeError(name + " must be a " + ("nonnegative" if allow_zero else "positive") + " integer")
    return value


def seed_range(seed, count, name):
    seed = positive_integer(seed, name, True)
    if seed > UINT32_MAX or seed + count - 1 > UINT32_MAX:
        raise RuntimeError(name + " range exceeds uint32 seeds")
    return seed, seed + count - 1


def ranges_overlap(first, second):
    return first[0] <= second[1] and second[0] <= first[1]


def option(command, name, value):
    """Replace all existing instances, preserving every other argv entry."""
    result = []
    index = 0
    while index < len(command):
        if command[index] == name:
            if index + 1 == len(command):
                raise RuntimeError("Missing command argument for " + name)
            index += 2
        else:
            result.append(command[index])
            index += 1
    return result + [name, str(value)]


def visible_command(command):
    if not isinstance(command, list) or not command or not all(isinstance(value, str) for value in command):
        raise RuntimeError("Commands must be nonempty argv lists of strings")
    if "--no-render" in command or "--quiet" in command:
        raise RuntimeError("This runner requires visible windows and live per-game output")
    if "--fresh" in command:
        raise RuntimeError("This continuation must load existing weights")
    return list(command)


def checkpoint_state(model):
    if not model.is_file() or model.stat().st_size == 0:
        raise RuntimeError("Missing checkpoint archive: " + str(model))
    lines = Path(str(model) + ".state").read_text().splitlines()
    if len(lines) != 3:
        raise RuntimeError("Invalid checkpoint counters: " + str(model))
    epsilon, steps, episodes = float(lines[0]), int(lines[1]), int(lines[2])
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1 or steps < 0 or episodes < 0:
        raise RuntimeError("Invalid checkpoint counters: " + str(model))
    return {"epsilon": epsilon, "steps": steps, "episodes": episodes}


def copy_checkpoint(source, destination):
    """Publish the authoritative archive last, after copying all companions."""
    checkpoint_state(source)
    for suffix in (".state", ".milestones", ""):
        original = Path(str(source) + suffix)
        if not original.is_file():
            raise RuntimeError("Missing checkpoint component: " + str(original))
        target = Path(str(destination) + suffix)
        temporary = Path(str(target) + ".copy-" + str(os.getpid()) + ".tmp")
        shutil.copy2(original, temporary)
        temporary.replace(target)
    return checkpoint_state(destination)


def read_rows(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != FIELDS:
            raise RuntimeError("Unexpected metrics header in " + str(path))
        for number, row in enumerate(reader, 1):
            if None in row or any(value is None for value in row.values()):
                raise RuntimeError("Incomplete metrics row " + str(number) + " in " + str(path))
            for key in ("episode", "score", "max_tile", "steps", "truncated"):
                row[key] = int(row[key])
            for key in ("loss", "epsilon"):
                row[key] = float(row[key])
                if not math.isfinite(row[key]):
                    raise RuntimeError("Non-finite " + key + " at metrics row " + str(number))
            if row["score"] < 0 or row["max_tile"] < 0 or row["steps"] < 0 or row["truncated"] not in (0, 1):
                raise RuntimeError("Invalid game metrics at row " + str(number))
            if not 0 <= row["epsilon"] <= 1:
                raise RuntimeError("Invalid exploration probability at row " + str(number))
            yield row


class Runner:
    def __init__(self):
        self.run = Path(__file__).resolve().parent
        self.metadata = self.run / "run.json"
        self.state = json.loads(self.metadata.read_text())
        self.child = None
        self.stopping = False
        self.terminal_available = True
        self.claimed = False
        self.model = self.run / "model.pt"
        self.best = self.run / "best.pt"
        self.training_csv = self.run / "training.csv"
        self.training_log = self.run / "training.log"
        self.evaluation_log = self.run / "evaluation.log"
        self.best_score = positive_integer(self.state.get("high_score", 0), "high_score", True)
        self.max_tile_ever = positive_integer(self.state.get("max_tile_ever", 0), "max_tile_ever", True)

    def update(self, **values):
        self.state.update(values)
        self.state["updated_at"] = utc_now()
        temporary = self.run / ("run.json." + str(os.getpid()) + ".tmp")
        with temporary.open("w") as handle:
            json.dump(self.state, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.metadata)

    def echo(self, line):
        if not self.terminal_available:
            return
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
        except (OSError, ValueError):
            self.terminal_available = False
            # Avoid another BrokenPipeError during interpreter shutdown.
            try:
                sys.stdout = open(os.devnull, "w")
            except OSError:
                pass

    def say(self, line):
        with (self.run / "runner.log").open("a", buffering=1) as handle:
            handle.write(line + "\n")
        self.echo(line + "\n")

    def stop(self, signum, frame):
        self.stopping = True
        if self.child is not None and self.child.poll() is None:
            try:
                self.child.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass

    def prepare(self):
        if self.state.get("status") != "prepared":
            raise RuntimeError("This run is not prepared; do not start a second writer")
        # The exclusive claim remains after exit to prevent accidental relaunch.
        descriptor = os.open(self.run / ".runner.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            handle.write(str(os.getpid()) + "\n")
        self.state = json.loads(self.metadata.read_text())
        if self.state.get("status") != "prepared":
            raise RuntimeError("Run status changed before acquiring the writer claim")
        self.claimed = True
        self.initial = positive_integer(self.state["initial_episodes"], "initial_episodes", True)
        self.target = positive_integer(self.state["target_episodes"], "target_episodes", True)
        if self.initial > self.target:
            raise RuntimeError("Cumulative target_episodes must be at least initial_episodes")
        self.chunk_size = positive_integer(self.state.get("chunk_episodes", 50000), "chunk_episodes")
        self.selection_seed = positive_integer(self.state.get("selection_evaluation_seed", 20000000),
                                               "selection_evaluation_seed", True)
        self.final_seed = positive_integer(self.state.get("final_best_evaluation_seed", 30000000),
                                           "final_best_evaluation_seed", True)
        selection_range = seed_range(self.selection_seed, 500, "selection_evaluation_seed")
        final_range = seed_range(self.final_seed, 500, "final_best_evaluation_seed")
        training_range = seed_range(self.state["training_seed"], self.target, "training_seed")
        if ranges_overlap(selection_range, final_range):
            raise RuntimeError("Selection and final evaluation seed ranges overlap")
        if self.target and (ranges_overlap(selection_range, training_range) or ranges_overlap(final_range, training_range)):
            raise RuntimeError("Held-out evaluation seed ranges overlap the cumulative training seed range")
        self.benchmark_initial_best = self.state.get("benchmark_initial_best", False)
        self.training_command = visible_command(self.state["command"])
        self.evaluation_command = visible_command(self.state["evaluation_command"])
        if "--eval" in self.training_command or "--random" in self.training_command:
            raise RuntimeError("Training command must train the resumed policy")
        if "--eval" not in self.evaluation_command or "--random" in self.evaluation_command:
            raise RuntimeError("Evaluation command must evaluate the learned policy")
        self.initialization_command = self.state.get("initialization_command")
        if self.initialization_command is not None:
            self.initialization_command = visible_command(self.initialization_command)
            if "--eval" in self.initialization_command or "--random" in self.initialization_command:
                raise RuntimeError("Initialization must save the copied best checkpoint without evaluation")
        for path in (self.model, self.best):
            if path.is_symlink() or path.resolve().parent != self.run:
                raise RuntimeError("Writable model paths must be actual copied archives inside this run")
            checkpoint_state(path)
        if self.training_csv.exists() and self.training_csv.stat().st_size:
            raise RuntimeError("Prepared run already has training metrics; refusing to append a second run")
        if self.benchmark_initial_best:
            # Previous metrics used different game seeds and are not comparable.
            self.state.pop("initial_best_metrics", None)
            self.state.pop("best_metrics", None)
        else:
            metrics = dict(self.state["initial_best_metrics"])
            mean = float(metrics["mean_score"])
            if not math.isfinite(mean) or mean < 0:
                raise RuntimeError("Initial best benchmark mean score must be finite and nonnegative")
            if metrics.get("games", 500) != 500 or metrics.get("seed", self.selection_seed) != self.selection_seed:
                raise RuntimeError("Initial best metrics must describe the configured 500-game selection benchmark")
            metrics.update(mean_score=mean, games=500, seed=self.selection_seed)
            self.state["best_metrics"] = metrics
        self.state["chunks"] = []
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, self.stop)
        (self.run / "runner.pid").write_text(str(os.getpid()) + "\n")
        self.update(status="starting", runner_pid=os.getpid(), started_at=utc_now(),
                    training_pid=None, evaluation_pid=None, completed_episodes=self.initial,
                    requested_additional_episodes=self.target - self.initial,
                    training_rows=0, truncated_training_games=0,
                    model_path=str(self.model), best_model_path=str(self.best),
                    training_csv=str(self.training_csv), training_log=str(self.training_log),
                    evaluation_log=str(self.evaluation_log))

    def training_line(self, line):
        # Child-local Best resets each chunk; keep the live run-wide records.
        if line.startswith("Ep "):
            score = re.search(r"\bScore:\s*(\d+)", line)
            tile = re.search(r"\bMaxTile:\s*(\d+)", line)
            if score and tile:
                self.best_score = max(self.best_score, int(score.group(1)))
                self.max_tile_ever = max(self.max_tile_ever, int(tile.group(1)))
                line = re.sub(r"(\bBest:)\s*\d+", lambda match: match.group(1) + f" {self.best_score:5d}", line)
                line = re.sub(r"(\bMaxTileEver:)\s*\d+",
                              lambda match: match.group(1) + f" {self.max_tile_ever:4d}", line)
        return line

    def execute(self, command, log_path, phase, combined_log=None):
        pid_key = "training_pid" if phase == "training" else (
            "initialization_pid" if phase == "initializing" else "evaluation_pid")
        started = utc_now()
        clock = time.monotonic()
        self.say("\n" + phase.upper() + " | " + str(log_path))
        with ExitStack() as stack:
            log = stack.enter_context(log_path.open("x", buffering=1))
            combined = stack.enter_context(combined_log.open("a", buffering=1)) if combined_log else None
            if combined:
                combined.write("\n=== " + str(log_path.relative_to(self.run)) + " ===\n")
            self.child = subprocess.Popen(command, cwd=self.state["working_directory"],
                                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True, bufsize=1,
                                          start_new_session=True)
            (self.run / (pid_key.removesuffix("_pid") + ".pid")).write_text(str(self.child.pid) + "\n")
            self.update(status=phase, active_command=command, phase_started_at=started, **{pid_key: self.child.pid})
            if self.stopping:
                self.child.send_signal(signal.SIGINT)
            for line in self.child.stdout:
                if phase == "training":
                    line = self.training_line(line)
                log.write(line)
                if combined:
                    combined.write(line)
                self.echo(line)
            code = self.child.wait()
            self.child.stdout.close()
            self.child = None
        timing = {"exit_code": code, "started_at": started, "finished_at": utc_now(),
                  "elapsed_seconds": time.monotonic() - clock}
        self.update(**{pid_key: None}, last_phase_timing=timing)
        return timing

    def initialize_best(self, log_path):
        if self.initialization_command is None:
            return
        command = [value for value in self.initialization_command if value not in ("--lookahead", "--no-lookahead")]
        command = option(option(option(command, "--episodes", 0), "--model", self.best), "--delay-ms", 0)
        command.append("--lookahead")
        before = checkpoint_state(self.best)
        timing = self.execute(command, log_path, "initializing")
        if timing["exit_code"] != 0:
            raise RuntimeError("Best-checkpoint option initialization failed; see " + str(log_path))
        if checkpoint_state(self.best) != before:
            raise RuntimeError("Zero-episode initialization changed training counters")

    def append_training(self, csv_path, start, completed):
        count = truncated = 0
        for row in read_rows(csv_path):
            count += 1
            if row["episode"] != start + count:
                raise RuntimeError("Unexpected training episode sequence at chunk row " + str(count))
            truncated += row["truncated"]
        if count != completed - start:
            raise RuntimeError("Training CSV rows disagree with the saved completed-game count")
        if start != self.initial + self.state["training_rows"]:
            raise RuntimeError("Combined training metrics would have a gap or duplicate episodes")
        need_header = not self.training_csv.exists() or self.training_csv.stat().st_size == 0
        with self.training_csv.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            if need_header:
                writer.writeheader()
            for row in read_rows(csv_path):
                writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        self.update(training_rows=self.state["training_rows"] + count,
                    truncated_training_games=self.state["truncated_training_games"] + truncated,
                    high_score=self.best_score, max_tile_ever=self.max_tile_ever)
        return count

    def evaluate(self, model, csv_path, log_path, seed):
        if csv_path.exists():
            raise RuntimeError("Refusing to overwrite existing evaluation metrics: " + str(csv_path))
        command = [value for value in self.evaluation_command if value not in ("--lookahead", "--no-lookahead")]
        for name, value in (("--model", model), ("--episodes", 500), ("--seed", seed),
                            ("--csv", csv_path), ("--delay-ms", 0)):
            command = option(command, name, value)
        command.append("--lookahead")
        self.update(active_evaluation_model=str(model), active_evaluation_csv=str(csv_path),
                    active_evaluation_log=str(log_path), active_evaluation_seed=seed)
        timing = self.execute(command, log_path, "evaluating", self.evaluation_log)
        if timing["exit_code"] != 0:
            raise RuntimeError("Evaluation failed; see " + str(log_path))
        games = list(read_rows(csv_path))
        for index, game in enumerate(games, 1):
            if game["episode"] != index or game["epsilon"] != 0:
                raise RuntimeError("Evaluation metrics must be sequential games with no exploration")
        if len(games) > 500:
            raise RuntimeError("Evaluation produced more games than requested")
        if len(games) != 500 or self.stopping:
            self.update(partial_evaluation_games=len(games), partial_evaluation_timing=timing)
            return None
        truncated = sum(game["truncated"] for game in games)
        if truncated:
            raise RuntimeError("Evaluation contains " + str(truncated) +
                               " truncated games; refusing a misleading benchmark comparison")
        scores = [game["score"] for game in games]
        return {"games": 500, "seed": seed, "mean_score": sum(scores) / 500,
                "median_score": statistics.median(scores),
                "tile_counts": {str(tile): sum(game["max_tile"] >= tile for game in games)
                                for tile in (128, 256, 512, 1024, 2048, 4096)},
                "truncated_games": truncated,
                "csv": str(csv_path), "log": str(log_path), "timing": timing}

    def finish_stopped(self, reason):
        counters = checkpoint_state(self.model)
        self.update(status="stopped", stopped_at=utc_now(), stop_reason=reason,
                    completed_episodes=counters["episodes"], checkpoint_state=counters,
                    training_pid=None, evaluation_pid=None, initialization_pid=None)
        self.say(f"Stopped. Latest checkpoint: {self.model} ({counters['episodes']:,} completed games).")
        self.say("Best benchmark checkpoint retained at " + str(self.best))

    def work(self):
        self.prepare()
        self.say(f"Continuing {self.initial:,} -> {self.target:,} cumulative games in chunks of {self.chunk_size:,}.")
        self.say("Game/network windows and Terminal progress remain visible. Ctrl+C or Esc stops and saves.")
        self.say("Latest training continues even if a benchmark worsens; best.pt is retained separately.")
        self.initialize_best(self.run / "initialization.log")
        if self.state.get("initialize_training_from_best", False):
            copy_checkpoint(self.best, self.model)
        initial_state = checkpoint_state(self.model)
        if initial_state["episodes"] != self.initial:
            raise RuntimeError("Initial model checkpoint does not match metadata initial_episodes")
        for model in (self.model, self.best):
            for line in Path(str(model) + ".milestones").read_text().splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[0] == "HIGH_SCORE":
                    self.best_score = max(self.best_score, int(parts[1]))
                elif len(parts) == 3 and parts[0] == "MILESTONE":
                    self.max_tile_ever = max(self.max_tile_ever, int(parts[1]))
        self.update(checkpoint_state=initial_state, best_checkpoint_state=checkpoint_state(self.best),
                    high_score=self.best_score, max_tile_ever=self.max_tile_ever)
        if self.stopping:
            self.finish_stopped("Stopped during initialization")
            return
        if self.benchmark_initial_best:
            self.say("Benchmarking copied best.pt on 500 new selection seeds before training...")
            self.update(initial_best_benchmark_status="evaluating")
            metrics = self.evaluate(self.best, self.run / "initial-best-evaluation.csv",
                                    self.run / "initial-best-evaluation.log", self.selection_seed)
            if metrics is None:
                self.finish_stopped("Initial best-model benchmark stopped before 500 games completed")
                return
            self.update(initial_best_metrics=metrics, best_metrics=metrics,
                        initial_best_benchmark_status="completed")
            self.say(f"Initial best mean on new selection seeds: {metrics['mean_score']:.2f}.")
        completed = self.initial
        while completed < self.target:
            if self.stopping:
                self.finish_stopped("Stop requested between chunks")
                return
            count = min(self.chunk_size, self.target - completed)
            index = len(self.state["chunks"]) + 1
            directory = self.run / "chunks" / f"chunk-{index:04d}"
            directory.mkdir(parents=True, exist_ok=False)
            chunk = {"index": index, "initial_episodes": completed, "target_episodes": completed + count,
                     "directory": str(directory), "training_csv": str(directory / "training.csv"),
                     "training_log": str(directory / "training.log"), "snapshot": str(directory / "model.pt")}
            self.state["chunks"].append(chunk)
            self.update(current_chunk=index, active_training_csv=chunk["training_csv"],
                        active_training_log=chunk["training_log"])
            command = list(self.training_command)
            for name, value in (("--episodes", count), ("--model", self.model),
                                ("--csv", directory / "training.csv"), ("--delay-ms", 0)):
                command = option(command, name, value)
            chunk["training_command"] = command
            chunk["training_timing"] = self.execute(command, directory / "training.log", "training", self.training_log)
            saved = checkpoint_state(self.model)
            if saved["episodes"] < completed or saved["episodes"] > completed + count:
                raise RuntimeError("Saved completed-game count is outside this chunk's requested range")
            chunk["checkpoint_state"] = saved
            copy_checkpoint(self.model, directory / "model.pt")
            self.update(completed_episodes=saved["episodes"], checkpoint_state=saved)
            if chunk["training_timing"]["exit_code"] != 0:
                raise RuntimeError("Training failed; saved archive preserved in " + str(directory))
            chunk["training_rows"] = self.append_training(directory / "training.csv", completed, saved["episodes"])
            if self.stopping or saved["episodes"] != completed + count:
                self.finish_stopped("Training stopped before the chunk completed; benchmark skipped")
                return
            completed = saved["episodes"]
            if self.stopping:
                self.finish_stopped("Stop requested before benchmark")
                return
            metrics = self.evaluate(directory / "model.pt", directory / "evaluation.csv",
                                    directory / "evaluation.log", self.selection_seed)
            if metrics is None:
                self.finish_stopped("Evaluation stopped before all 500 benchmark games completed")
                return
            chunk["evaluation"] = metrics
            chunk["selected_as_best"] = metrics["mean_score"] > self.state["best_metrics"]["mean_score"]
            if chunk["selected_as_best"]:
                copy_checkpoint(directory / "model.pt", self.best)
                self.initialize_best(directory / "best-option-initialization.log")
                self.update(best_metrics=metrics, best_snapshot=str(directory / "model.pt"),
                            best_checkpoint_state=checkpoint_state(self.best))
                self.say(f"New best benchmark mean: {metrics['mean_score']:.2f}; best.pt updated.")
            else:
                self.say(f"Benchmark mean: {metrics['mean_score']:.2f}; best {self.state['best_metrics']['mean_score']:.2f} retained.")
            self.update(latest_evaluation=metrics, completed_episodes=completed)
            if self.stopping:
                self.finish_stopped("Stop requested after benchmark")
                return
        # Independent final holdout: never use it to select or replace best.pt.
        self.say("Target reached. Evaluating best.pt on 500 separate final held-out seeds...")
        results = self.evaluate(self.best, self.run / "final-best-evaluation.csv",
                                self.run / "final-best-evaluation.log", self.final_seed)
        if results is None:
            self.finish_stopped("Final best-model evaluation stopped before 500 games completed")
            return
        saved = checkpoint_state(self.model)
        if saved["episodes"] != self.target or self.state["training_rows"] != self.target - self.initial:
            raise RuntimeError("Final checkpoint counters or combined metrics do not match the cumulative target")
        self.update(status="completed", final_results=results, finished_at=utc_now(),
                    completed_episodes=saved["episodes"], checkpoint_state=saved,
                    training_pid=None, evaluation_pid=None, initialization_pid=None)
        self.say(f"Completed {self.target:,} cumulative games. Latest: {self.model}; best: {self.best}")
        self.say(f"Final independent best-model mean: {results['mean_score']:.2f} across 500 games.")


def main():
    try:
        runner = Runner()
    except Exception:
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    # Reject repeat launches before the error handler can mutate run metadata.
    if runner.state.get("status") != "prepared":
        print("This run is not prepared; do not start a second writer", file=sys.stderr)
        return 1
    try:
        runner.work()
        return 0
    except Exception as error:
        details = traceback.format_exc()
        if runner is not None and runner.claimed:
            if runner.child is not None and runner.child.poll() is None:
                runner.child.send_signal(signal.SIGINT)
                runner.child.wait()  # Let the executable finish its graceful checkpoint save.
            (runner.run / "runner-error.log").write_text(details)
            runner.update(status="failed", error=str(error), failed_at=utc_now(),
                          training_pid=None, evaluation_pid=None, initialization_pid=None)
            runner.echo(details)
        else:
            print(details, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
