import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
import traceback

run = Path(__file__).resolve().parent
state = json.loads((run / 'run.json').read_text())
repo = Path(state['working_directory'])
binary = str(run / '2048_ai')
child = None
stopping = False


def update(**values):
    state.update(values)
    state['updated_at'] = datetime.now(timezone.utc).isoformat()
    temporary = run / 'run.json.tmp'
    temporary.write_text(json.dumps(state, indent=2) + '\n')
    temporary.replace(run / 'run.json')


def echo(message):
    print(message, flush=True)


def stop(signum, frame):
    global stopping
    stopping = True
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)


for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(signum, stop)


def execute(command, phase):
    global child
    if stopping:
        raise InterruptedError('Fresh-seed validation stopped')
    echo('\n' + phase + '\n' + ' '.join(command))
    started = time.monotonic()
    with (run / (phase + '.log')).open('w', buffering=1) as log:
        child = subprocess.Popen(command, cwd=repo, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
        update(status=phase, child_pid=child.pid)
        for line in child.stdout:
            log.write(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        code = child.wait()
    seconds = time.monotonic() - started
    if stopping:
        raise InterruptedError('Fresh-seed validation stopped; no checkpoint was changed')
    if code:
        raise RuntimeError(f'{phase} exited with {code}')
    return seconds


def evaluate(label, policy_option, checkpoint):
    phase = label + '-evaluation'
    csv_path = run / (phase + '.csv')
    log_path = run / (phase + '.log')
    if checkpoint in (csv_path.resolve(), log_path.resolve()):
        raise RuntimeError('Checkpoint and evaluation output paths must be distinct')
    command = [binary, '--eval', policy_option, '--episodes', str(state['evaluation_games']),
               '--seed', str(state['evaluation_seed']), '--model', str(checkpoint),
               '--csv', str(csv_path), '--delay-ms', '0']
    state.setdefault('commands', {})[label] = command
    update(commands=state['commands'])
    process_seconds = execute(command, phase)
    with csv_path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < state['evaluation_games']:
        raise InterruptedError('Visible evaluation stopped before all requested games; no checkpoint was changed')
    if len(rows) != state['evaluation_games'] or any(int(row['truncated']) for row in rows):
        raise RuntimeError('Incomplete or truncated evaluation: ' + label)
    if [int(row['episode']) for row in rows] != list(range(1, state['evaluation_games'] + 1)):
        raise RuntimeError('Evaluation episode ordering mismatch: ' + label)
    if any(not math.isfinite(float(row['loss'])) or float(row['epsilon']) != 0 for row in rows):
        raise RuntimeError('Evaluation must have finite loss metrics and zero exploration: ' + label)
    scores = sorted(int(row['score']) for row in rows)
    count = len(scores)
    result = {'games': count, 'mean_score': sum(scores) / count,
              'median_score': (scores[count // 2] + scores[(count - 1) // 2]) / 2,
              '1024+': sum(int(row['max_tile']) >= 1024 for row in rows),
              '2048+': sum(int(row['max_tile']) >= 2048 for row in rows),
              'truncated': 0, 'process_seconds': process_seconds}
    timing = re.search(r'Elapsed: ([\d.]+) s \| Moves: (\d+) \| Moves/s: ([\d.]+)', log_path.read_text())
    if not timing:
        raise RuntimeError('Evaluation throughput summary missing: ' + label)
    result.update(seconds=float(timing.group(1)), moves=int(timing.group(2)),
                  moves_per_second=float(timing.group(3)))
    if result['moves'] != sum(int(row['steps']) for row in rows):
        raise RuntimeError('Evaluation move count mismatch: ' + label)
    state.setdefault('results', {})[label] = result
    update(results=state['results'])
    return rows


if state['status'] != 'prepared':
    echo('This fresh-seed validation has already been launched; existing metadata was left unchanged.')
    sys.exit(1)

try:
    checkpoint_value = state.get('checkpoint')
    if not checkpoint_value:
        raise RuntimeError('Root must select run.json checkpoint before launching')
    checkpoint = Path(checkpoint_value).resolve()
    if not checkpoint.is_file():
        raise RuntimeError('Selected checkpoint does not exist: ' + str(checkpoint))
    if state['evaluation_games'] <= 0 or state['evaluation_seed'] < 0 or \
            state['evaluation_seed'] + state['evaluation_games'] - 1 > 4294967295:
        raise RuntimeError('Invalid evaluation count or seed range')
    # Verify the same archive remained unchanged across the two read-only evaluations.
    import hashlib
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    update(status='starting', runner_pid=__import__('os').getpid(), checkpoint=str(checkpoint),
           checkpoint_sha256=before, started_at=datetime.now(timezone.utc).isoformat())
    echo('Fresh-seed frozen-model validation: direct network versus exact batched lookahead.\n'
         f"Each evaluates {state['evaluation_games']} games on identical seeds "
         f"{state['evaluation_seed']} through {state['evaluation_seed'] + state['evaluation_games'] - 1}.\n"
         'Game and neural-network windows and this Terminal remain visible.\n'
         'No learning or checkpoint writes. Ctrl+C, Escape, or closing either game window stops evaluation.\n'
         f'Checkpoint: {checkpoint}\nArtifacts: {run}')
    network = evaluate('network', '--no-lookahead', checkpoint)
    lookahead = evaluate('lookahead', '--lookahead', checkpoint)
    after = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if after != before:
        raise RuntimeError('Checkpoint changed during evaluation; results do not share frozen weights')
    differences = [int(b['score']) - int(a['score']) for a, b in zip(network, lookahead)]
    rng = random.Random(state['bootstrap_seed'])
    means = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                   for _ in range(state['bootstrap_repetitions']))
    lower = int(len(means) * 0.025)
    upper = int(len(means) * 0.975) - 1
    update(status='completed', checkpoint_unchanged=True,
           paired_mean_score_difference=sum(differences) / len(differences),
           paired_bootstrap_95_interval=[means[lower], means[upper]],
           finished_at=datetime.now(timezone.utc).isoformat())
    echo('\nFRESH-SEED VALIDATION COMPLETE\n' + json.dumps({key: state[key] for key in
         ('results', 'paired_mean_score_difference', 'paired_bootstrap_95_interval',
          'checkpoint_unchanged')}, indent=2))
except InterruptedError as error:
    update(status='stopped', reason=str(error), stopped_at=datetime.now(timezone.utc).isoformat())
    echo(str(error))
except Exception as error:
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)
        child.wait()
    update(status='failed', error=str(error))
    (run / 'runner-error.log').write_text(traceback.format_exc())
    echo(traceback.format_exc())
    raise
