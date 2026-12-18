import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import traceback

run = Path(__file__).resolve().parent
repo = run.parents[2]
reference = repo / 'build/runs/efficiency-20261012-2311'
binary = str(run / '2048_ai')
state = json.loads((run / 'run.json').read_text())
child = None
stopping = False

def update(**values):
    state.update(values)
    state['updated_at'] = datetime.now(timezone.utc).isoformat()
    temporary = run / 'run.json.tmp'
    temporary.write_text(json.dumps(state, indent=2) + '\n')
    temporary.replace(run / 'run.json')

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
        raise InterruptedError('Validation stopped')
    print('\n' + phase + '\n' + ' '.join(command), flush=True)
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
    if stopping:
        raise InterruptedError('Validation stopped; active training checkpoint saved')
    if code:
        raise RuntimeError(f'{phase} exited with {code}')

def evaluate(label, checkpoint, options):
    execute([binary, '--eval', '--episodes', '500', '--seed', '4000000',
             '--model', str(checkpoint), '--csv', str(run / (label + '.csv')),
             '--delay-ms', '0'] + options, label)
    with (run / (label + '.csv')).open(newline='') as handle:
        games = list(csv.DictReader(handle))
    if len(games) != 500 or any(int(row['truncated']) for row in games):
        raise RuntimeError('Incomplete or truncated evaluation: ' + label)
    scores = sorted(int(row['score']) for row in games)
    state.setdefault('results', {})[label] = {
        'mean_score': sum(scores) / len(scores),
        'median_score': (scores[249] + scores[250]) / 2,
        '1024+': sum(int(row['max_tile']) >= 1024 for row in games),
        '2048+': sum(int(row['max_tile']) >= 2048 for row in games)}
    update(results=state['results'])
    return games

try:
    if state['status'] != 'prepared':
        raise RuntimeError('This validation was already launched')
    update(status='starting', runner_pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat())
    print('Visible lookahead verification and 2M-move training continuation.\n'
          'All evaluations use 500 identical seeds; no evaluation learning.\n'
          f'Artifacts: {run}\nCtrl+C or Esc stops and saves training.', flush=True)
    integrated = evaluate('frozen-lookahead', reference / 'frozen.pt', ['--lookahead'])
    with (reference / 'search-evaluation.csv').open(newline='') as handle:
        prototype = list(csv.DictReader(handle))
    for index, (actual, expected) in enumerate(zip(integrated, prototype), 1):
        for field in ('score', 'max_tile', 'steps', 'truncated'):
            if actual[field] != expected[field]:
                raise RuntimeError(f'Prototype mismatch: game {index}, {field}')
    if len(prototype) != len(integrated):
        raise RuntimeError('Prototype game count mismatch')
    update(prototype_match=True)
    print('Integrated lookahead exactly reproduces all 500 prototype games.', flush=True)
    checkpoint = run / 'candidate.pt'
    shutil.copy2(reference / 'frozen.pt', checkpoint)
    execute([binary, '--episodes', '1000000', '--max-training-steps', '2000000',
             '--model', str(checkpoint), '--csv', str(run / 'training.csv'),
             '--delay-ms', '0', '--lookahead', '--train-every', '8'], 'training')
    log = (run / 'training.log').read_text()
    match = re.search(r'Elapsed: ([\d.]+) s \| Moves: (\d+) \| Moves/s: ([\d.]+)', log)
    if not match or int(match.group(2)) != 2000000:
        raise RuntimeError('Incorrect training move budget')
    with (run / 'training.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if any(not math.isfinite(float(row['loss'])) for row in rows):
        raise RuntimeError('Non-finite training loss')
    update(training={'seconds': float(match.group(1)), 'moves': int(match.group(2)),
                     'moves_per_second': float(match.group(3)), 'completed_games': len(rows)})
    evaluate('trained-lookahead', checkpoint, [])
    evaluate('trained-greedy', checkpoint, ['--no-lookahead'])
    update(status='completed', finished_at=datetime.now(timezone.utc).isoformat())
    print('\nVALIDATION COMPLETE\n' + json.dumps({key: state[key] for key in
          ('prototype_match', 'training', 'results')}, indent=2), flush=True)
except InterruptedError as error:
    update(status='stopped', reason=str(error))
    print(str(error), flush=True)
except Exception as error:
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)
        child.wait()
    update(status='failed', error=str(error))
    (run / 'runner-error.log').write_text(traceback.format_exc())
    print(traceback.format_exc(), flush=True)
    raise
