import csv
from datetime import datetime, timezone
import json
import math
import hashlib
import shutil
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
        raise InterruptedError('Low-rate stability trial stopped')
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
        raise InterruptedError('Low-rate stability trial stopped; active training checkpoint was saved if training had started')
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
        raise InterruptedError('Visible evaluation stopped before all requested games; active training checkpoint was saved if training had started')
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
    echo('This stability trial has already been launched; existing metadata was left unchanged.')
    sys.exit(1)

try:
    source = Path(state['source_checkpoint']).resolve()
    if not source.is_file() or not Path(binary).is_file():
        raise RuntimeError('Root must install the updated executable and source checkpoint before launching')
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    checkpoint = run / 'candidate.pt'
    shutil.copy2(source, checkpoint)
    update(status='starting', runner_pid=__import__('os').getpid(),
           source_checkpoint_sha256=source_hash,
           executable_sha256=hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
           checkpoint=str(checkpoint), started_at=datetime.now(timezone.utc).isoformat())
    echo('Visible stability trial: lower learning rate with the original frozen policy.\n'
         f"Exactly {state['environment_step_budget']:,} additional moves with direct network selection, "
         'one update every eight moves, learning rate 0.00001.\n'
         'Then 500 direct-policy and 500 lookahead games on identical seeds 4,000,000–4,000,499.\n'
         'Game and neural-network windows and this Terminal remain visible; evaluations never learn or save.\n'
         'Ctrl+C, Escape, or closing either game window stops and saves active training.\n'
         f'Artifacts: {run}')
    training_command = [binary, '--episodes', '1000000', '--max-training-steps',
                        str(state['environment_step_budget']), '--model', str(checkpoint),
                        '--csv', str(run / 'training.csv'), '--delay-ms', '0'] + state['training_options']
    state.setdefault('commands', {})['training'] = training_command
    update(commands=state['commands'])
    process_seconds = execute(training_command, 'training')
    log = (run / 'training.log').read_text()
    match = re.search(r'Elapsed: ([\d.]+) s \| Moves: (\d+) \| Moves/s: ([\d.]+)', log)
    if not match:
        raise RuntimeError('Training throughput summary missing')
    moves = int(match.group(2))
    if moves < state['environment_step_budget']:
        raise InterruptedError('Training stopped before the move budget; candidate checkpoint was saved')
    if moves != state['environment_step_budget']:
        raise RuntimeError('Training exceeded the exact move budget')
    if 'Device: cpu' not in log:
        raise RuntimeError('This comparison must use CPU on this Mac')
    with (run / 'training.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not math.isfinite(float(row['loss'])) for row in rows):
        raise RuntimeError('Training metrics are empty or have non-finite loss')
    completed_moves = sum(int(row['steps']) for row in rows)
    if completed_moves > moves:
        raise RuntimeError('Completed-game CSV exceeds the total environment-move count')
    companion = (run / 'candidate.pt.state').read_text().splitlines()
    saved_steps = int(companion[1])
    saved_episodes = int(companion[2])
    if saved_steps - state['initial_steps'] != state['environment_step_budget']:
        raise RuntimeError('Saved checkpoint progress does not match the exact move budget')
    if saved_episodes - state['initial_episodes'] != len(rows):
        raise RuntimeError('Saved checkpoint completed-game count does not match CSV')
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError('Original frozen checkpoint changed during the trial')
    update(training={'seconds':float(match.group(1)), 'moves':moves,
                     'moves_per_second':float(match.group(3)), 'process_seconds':process_seconds,
                     'completed_games':len(rows), 'completed_game_moves':completed_moves,
                     'partial_game_moves':moves-completed_moves, 'saved_steps':saved_steps,
                     'saved_episodes':saved_episodes,
                     'truncated_games':sum(int(row['truncated']) for row in rows)})
    trained_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    evaluate('network', '--no-lookahead', checkpoint)
    evaluate('lookahead', '--lookahead', checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != trained_hash:
        raise RuntimeError('Evaluation unexpectedly changed the trained checkpoint')
    update(status='completed', evaluation_checkpoint_unchanged=True,
           trained_checkpoint_sha256=trained_hash,
           finished_at=datetime.now(timezone.utc).isoformat())
    echo('\nSTABILITY TRIAL COMPLETE\n' + json.dumps({key:state[key] for key in
         ('training','results','evaluation_checkpoint_unchanged')},indent=2))
except InterruptedError as error:
    update(status='stopped', reason=str(error), stopped_at=datetime.now(timezone.utc).isoformat())
    echo(str(error))
except Exception as error:
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)
        child.wait()
    update(status='failed', error=str(error))
    (run/'runner-error.log').write_text(traceback.format_exc())
    echo(traceback.format_exc())
    raise
