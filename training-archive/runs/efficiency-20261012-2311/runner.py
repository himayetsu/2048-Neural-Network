import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
import shutil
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
    tmp = run / 'run.json.tmp'
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(run / 'run.json')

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
        raise InterruptedError('Comparison stopped')
    echo('\n' + phase + '\n' + ' '.join(command))
    start = time.monotonic()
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
    elapsed = time.monotonic() - start
    if stopping:
        raise InterruptedError('Comparison stopped and training checkpoint saved')
    if code:
        raise RuntimeError(f'{phase} exited with {code}')
    return elapsed

def evaluate(label):
    execute([binary, '--eval', '--episodes', str(state['evaluation_games']),
             '--seed', str(state['evaluation_seed']), '--model', str(run / (label + '.pt')),
             '--csv', str(run / (label + '-evaluation.csv')), '--delay-ms', '0'],
            label + '-evaluation')
    with (run / (label + '-evaluation.csv')).open(newline='') as handle:
        games = list(csv.DictReader(handle))
    if len(games) != state['evaluation_games'] or any(int(row['truncated']) for row in games):
        raise RuntimeError('Incomplete or truncated evaluation: ' + label)
    scores = sorted(int(row['score']) for row in games)
    n = len(scores)
    result = {'mean_score': sum(scores) / n,
              'median_score': (scores[n // 2] + scores[(n - 1) // 2]) / 2,
              'games': n,
              '1024+': sum(int(row['max_tile']) >= 1024 for row in games),
              '2048+': sum(int(row['max_tile']) >= 2048 for row in games)}
    state.setdefault('results', {})[label] = result
    update(results=state['results'])
    return games

try:
    if state['status'] != 'prepared':
        raise RuntimeError('This comparison has already been launched')
    update(status='starting', runner_pid=__import__('os').getpid(), started_at=datetime.now(timezone.utc).isoformat())
    echo('Visible comparison: original and efficient training from the same saved model.\n'
         f"Each collects {state['environment_step_budget']:,} moves, then evaluates "
         f"{state['evaluation_games']} identical held-out game seeds.\n"
         'Ctrl+C or Esc stops the comparison and saves the active training checkpoint.\n'
         f'Artifacts: {run}')
    evaluate('frozen')
    for label, options in [('baseline', state['baseline_options']), ('candidate', state['candidate_options'])]:
        shutil.copy2(run / 'frozen.pt', run / (label + '.pt'))
        elapsed = execute([binary, '--episodes', '1000000', '--max-training-steps',
                           str(state['environment_step_budget']), '--model', str(run / (label + '.pt')),
                           '--csv', str(run / (label + '-training.csv')), '--delay-ms', '0'] + options,
                          label + '-training')
        log = (run / (label + '-training.log')).read_text()
        match = re.search(r'Elapsed: ([\d.]+) s \| Moves: (\d+) \| Moves/s: ([\d.]+)', log)
        if not match or int(match.group(2)) != state['environment_step_budget']:
            raise RuntimeError('Incorrect training step budget: ' + label)
        with (run / (label + '-training.csv')).open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        if any(not math.isfinite(float(row['loss'])) for row in rows):
            raise RuntimeError('Non-finite loss: ' + label)
        state.setdefault('training', {})[label] = {
            'seconds': float(match.group(1)), 'moves': int(match.group(2)),
            'moves_per_second': float(match.group(3)), 'process_seconds': elapsed,
            'completed_games': len(rows)}
        update(training=state['training'])
        evaluate(label)
    with (run / 'baseline-evaluation.csv').open(newline='') as handle:
        baseline = list(csv.DictReader(handle))
    with (run / 'candidate-evaluation.csv').open(newline='') as handle:
        candidate = list(csv.DictReader(handle))
    differences = [int(b['score']) - int(a['score']) for a, b in zip(baseline, candidate)]
    rng = random.Random(20261012)
    means = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                   for _ in range(3000))
    update(status='completed', paired_mean_score_difference=sum(differences)/len(differences),
           paired_bootstrap_95_interval=[means[75], means[2924]],
           finished_at=datetime.now(timezone.utc).isoformat())
    echo('\nCOMPARISON COMPLETE\n' + json.dumps({k: state[k] for k in
         ('training', 'results', 'paired_mean_score_difference', 'paired_bootstrap_95_interval')}, indent=2))
except InterruptedError as error:
    update(status='stopped', reason=str(error))
    echo(str(error))
except Exception as error:
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)
        child.wait()
    update(status='failed', error=str(error))
    (run / 'runner-error.log').write_text(traceback.format_exc())
    echo(traceback.format_exc())
    raise
