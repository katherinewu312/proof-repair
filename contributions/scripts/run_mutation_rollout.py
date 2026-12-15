"""Run the gated Qwen pilot, resumption check, and full four-mutator workflow."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

try:
    from .april_formatter import APRIL_FIELDS
    from .llm_client import DEFAULT_HUGGINGFACE_MODEL
except ImportError:
    from april_formatter import APRIL_FIELDS
    from llm_client import DEFAULT_HUGGINGFACE_MODEL

MUTATORS = ('line.single.v1', 'line.suffix.v1', 'tactic.replace.v1', 'theorem.replace.v1')
CATEGORIES = ('lme', 'mlme', 'tme', 'thme')
PILOT = ('OAI.Dixmier.current_main_theorem', 'OAI.TorsionFreeZeroDivisors.main')
PILOT_FALLBACK = 'OAI.Brennan.main_theorem'



def pilot_passes(counts):
    return all(counts.get('accepted_by_error_type', {}).get(category, 0) > 0 for category in CATEGORIES)


def hashes(directory, pattern):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob(pattern))}


def validate_outputs(directory):
    manifest = json.loads((directory / 'manifest.json').read_text())
    seen = set()
    for category in CATEGORIES:
        path = directory / (category + '.jsonl')
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['output_sha256'][category]:
            raise RuntimeError(f'Output hash mismatch: {path}')
        count = 0
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if set(row) != set(APRIL_FIELDS) or row['error_type'] != category:
                raise RuntimeError(f'Output schema mismatch: {path}')
            for field in ('error', 'state_at_error', 'explanation', 'fix_suggestion'):
                if not isinstance(row[field], str) or not row[field].strip():
                    raise RuntimeError(f'Missing {field}: {path}')
            digest = hashlib.sha256(row['incorrect_proof'].encode()).hexdigest()
            if digest in seen:
                raise RuntimeError(f'Duplicate incorrect proof: {path}')
            seen.add(digest)
            count += 1
        if count != manifest['counts']['accepted_by_error_type'][category]:
            raise RuntimeError(f'Output count mismatch: {path}')
    return manifest['counts']


def command(args, work, output, theorems=()):
    cmd = [sys.executable, '-u', str(Path(__file__).with_name('build_mutation_contributions.py')),
           '--input', str(args.input), '--project-dir', str(args.project_dir),
           '--mutators', *MUTATORS, '--model-provider', 'huggingface',
           '--model', getattr(args, 'model', DEFAULT_HUGGINGFACE_MODEL),
           '--hf-device', getattr(args, 'hf_device', 'cpu'), '--annotation-retries', '0',
           '--hf-revision', args.model_revision, '--workers', '4', '--seed', '0',
           '--lean-timeout', '600', '--proof-state-timeout', '60', '--retriever', 'leanexplore',
           '--work-dir', str(work), '--output-dir', str(output)]
    if theorems:
        cmd.extend(['--max-candidates-per-proof', '1'])
    for theorem in theorems:
        cmd.extend(['--theorem', theorem])
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--project-dir', type=Path, required=True)
    parser.add_argument('--model-revision', required=True)
    parser.add_argument('--model', default=DEFAULT_HUGGINGFACE_MODEL)
    parser.add_argument('--hf-device', choices=('cpu', 'cuda', 'mps', 'auto'), default='cpu')
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--pilot-work', type=Path)
    parser.add_argument('--pilot-output', type=Path)
    parser.add_argument('--wait-pid', type=int)
    args = parser.parse_args()
    for key in ('input', 'project_dir', 'run_root', 'output_root', 'pilot_work', 'pilot_output'):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    if bool(args.pilot_work) != bool(args.pilot_output):
        parser.error('--pilot-work and --pilot-output must be supplied together')
    args.run_root.mkdir(parents=True, exist_ok=True)
    lock = (args.run_root / 'rollout.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('A rollout controller is already running for this run root')
    status_path = args.run_root / 'rollout_status.json'
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    if args.wait_pid is None and previous.get('status') in {'running', 'waiting'}:
        args.wait_pid = previous.get('child_pid')
    status = {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'model_revision': args.model_revision, 'model': args.model,
              'hf_device': args.hf_device, 'controller_pid': os.getpid()}

    def update(**values):
        status.update(values)
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(status_path)
        print(json.dumps(values), flush=True)

    def run_phase(name, cmd):
        log_path = args.run_root / (name + '.log')
        with log_path.open('a') as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            update(status='running', phase=name, child_pid=child.pid, log=str(log_path))
            while child.poll() is None:
                time.sleep(20)
            if child.returncode:
                raise RuntimeError(f'{name} exited {child.returncode}; see {log_path}')

    try:
        if args.wait_pid:
            proc = Path('/proc') / str(args.wait_pid)
            cmdline = proc / 'cmdline'
            if cmdline.exists() and cmdline.read_bytes():
                original = (proc / 'stat').read_text().split()[21]
                if b'build_mutation_contributions.py' not in cmdline.read_bytes():
                    raise RuntimeError('Refusing to wait on an unrelated process')
                update(status='waiting', phase='existing_pilot', child_pid=args.wait_pid)
                while (proc / 'stat').exists():
                    try:
                        fields = (proc / 'stat').read_text().split()
                    except FileNotFoundError:
                        break
                    if fields[2] == 'Z' or fields[21] != original:
                        break
                    time.sleep(20)
        work = args.pilot_work or args.run_root / 'pilot2'
        output = args.pilot_output or args.output_root / 'pilot2'
        cmd = command(args, work, output, PILOT)
        run_phase('pilot2', cmd)
        counts = validate_outputs(output)
        if not pilot_passes(counts):
            # Expand only for generation/compilation misses, not broken annotations.
            annotation_misses = any(
                counts.get('by_mutator', {}).get(mutator, {}).get('annotation_rejected', 0)
                for mutator, category in zip(MUTATORS, CATEGORIES)
                if counts.get('accepted_by_error_type', {}).get(category, 0) == 0
            )
            if annotation_misses:
                update(status='blocked', phase='pilot_gate', pilot_counts=counts,
                       reason='Compact pilot has annotation failures; inspect them before expanding')
                return 2
            names = [*PILOT, PILOT_FALLBACK]
            work, output = args.run_root / 'pilot3', args.output_root / 'pilot3'
            cmd = command(args, work, output, names)
            run_phase('pilot3', cmd)
            counts = validate_outputs(output)
        if not pilot_passes(counts):
            update(status='blocked', phase='pilot_gate', pilot_counts=counts,
                   reason='No fully annotated export for every mutation category; full run was not launched')
            return 2
        before = (hashes(work, '*.jsonl'), hashes(output, '*.jsonl'), hashes(output, 'manifest.json'))
        run_phase('resumption', cmd)
        after = (hashes(work, '*.jsonl'), hashes(output, '*.jsonl'), hashes(output, 'manifest.json'))
        if before != after:
            raise RuntimeError('Identical pilot rerun changed journals or exports')
        update(status='validated', phase='pilot_gate', pilot_counts=counts, resumption_unchanged=True)
        work, output = args.run_root / 'full', args.output_root / 'full'
        run_phase('full', command(args, work, output))
        counts = validate_outputs(output)
        update(status='complete', phase='full', full_counts=counts, output=str(output))
        return 0
    except Exception as error:
        update(status='failed', reason=str(error))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
