"""Time one saved theorem-annotation case; never launch a pilot or full run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

try:
    from .llm_client import DEFAULT_HUGGINGFACE_MODEL, HuggingFaceLocalModel
    from .proof_annotator import (THEOREM_ANNOTATION_PROMPT_VERSION, THEOREM_ANNOTATION_SYSTEM_PROMPT,
                                 theorem_annotation_user_prompt, format_lean_errors, parse_theorem_annotation)
    from .mutation_utils import atomic_json
except ImportError:
    from llm_client import DEFAULT_HUGGINGFACE_MODEL, HuggingFaceLocalModel
    from proof_annotator import (THEOREM_ANNOTATION_PROMPT_VERSION, THEOREM_ANNOTATION_SYSTEM_PROMPT,
                                theorem_annotation_user_prompt, format_lean_errors, parse_theorem_annotation)
    from mutation_utils import atomic_json


def load_case(directory: Path, job_id: str):
    records = []
    for name in ('generations', 'verifications'):
        found = {}
        for line in (directory / (name + '.jsonl')).read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                if record.get('job_id') == job_id:
                    found = record
        if not found:
            raise ValueError(f'{job_id} missing from {name}')
        records.append(found)
    generated, verified = records
    if generated.get('mutator_id') != 'theorem.replace.v1' or generated.get('status') != 'generated':
        raise ValueError('Benchmark requires a generated theorem mutation')
    if verified.get('status') != 'accepted_failure' or not verified.get('errors') or not verified.get('diagnostic'):
        raise ValueError('Benchmark requires saved compiler-confirmed failure evidence')
    original, replacement = generated['original_lemma'], generated['substitute_lemma']
    prompt = theorem_annotation_user_prompt(
        mutated_code=generated['pair']['incorrect_proof'],
        errors_formatted=format_lean_errors(verified['errors']),
        goal_state=verified['diagnostic']['state_at_error'],
        substitute_name=replacement['name'], substitute_statement=replacement['statement'],
        original_name=original['name'], original_statement=original['statement'],
        line=generated['mutation_site']['line'],
    )
    return generated, verified, [dict(role='system', content=THEOREM_ANNOTATION_SYSTEM_PROMPT),
                                 dict(role='user', content=prompt)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-work-dir', type=Path, required=True)
    parser.add_argument('--job-id', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model', default=DEFAULT_HUGGINGFACE_MODEL)
    parser.add_argument('--model-revision', default='main')
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.max_tokens < 1:
        parser.error('threads and max-tokens must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report_path = args.output_dir / 'timing.json'
    report = dict(status='starting', model=args.model, device='cpu', threads=args.threads,
                  job_id=args.job_id, max_new_tokens=args.max_tokens, retries=0,
                  prompt_version=THEOREM_ANNOTATION_PROMPT_VERSION,
                  source_work_dir=str(args.source_work_dir.resolve()),
                  cached_compiler_evidence=True, dataset_exported=False,
                  broader_pipeline_started=False)

    def record(**values):
        report.update(values)
        atomic_json(report_path, report)
        print(json.dumps(values), flush=True)

    try:
        repo = Path(__file__).resolve().parents[2]
        report['code_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
        subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], cwd=repo, check=True, stdout=subprocess.DEVNULL)
        generated, verified, messages = load_case(args.source_work_dir, args.job_id)
        atomic_json(args.output_dir / 'case.json', dict(generation=generated, verification=verified))
        atomic_json(args.output_dir / 'prompt.json', dict(messages=messages))
        for name in ('generations', 'verifications'):
            report[name + '_sha256'] = hashlib.sha256(
                (args.source_work_dir / (name + '.jsonl')).read_bytes()).hexdigest()
        from huggingface_hub import model_info, snapshot_download
        revision = model_info(args.model, revision=args.model_revision).sha
        record(status='downloading', model_revision=revision)
        start = time.perf_counter()
        snapshot_download(args.model, revision=revision)
        record(download_seconds=time.perf_counter() - start, status='loading_model')
        import torch
        torch.set_num_threads(args.threads)
        start = time.perf_counter()
        model = HuggingFaceLocalModel(model=args.model, device='cpu', revision=revision)
        if model.revision != revision:
            raise RuntimeError('Resolved model revision mismatch')
        record(model_load_seconds=time.perf_counter() - start, status='inference',
               dtype=str(next(model.model.parameters()).dtype),
               context_limit=model.model.config.max_position_embeddings,
               rope_scaling=getattr(model.model.config, 'rope_scaling', None),
               cpu_count=os.cpu_count(), torch_version=torch.__version__)
        start = time.perf_counter()
        response = model.complete(messages, args.max_tokens)
        inference_seconds = time.perf_counter() - start
        (args.output_dir / 'response.txt').write_text(response)
        validation_error = None
        parsed = None
        try:
            parsed = parse_theorem_annotation(response, generated['substitute_lemma']['name'],
                                               generated['original_lemma']['name'])
        except ValueError as error:
            validation_error = str(error)
        if parsed is not None:
            atomic_json(args.output_dir / 'annotation.json', parsed)
        divisor = 1024 ** 2 if sys.platform == 'darwin' else 1024
        stats = model.last_generation_stats
        record(status='complete', annotation_valid=parsed is not None, validation_error=validation_error,
               inference_seconds=inference_seconds, generation_stats=stats,
               generation_tokens_per_second=stats['generated_tokens'] / stats['generation_seconds'],
               peak_memory_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor)
        return 0 if parsed is not None else 2
    except Exception as error:
        record(status='failed', error_type=type(error).__name__, error=str(error))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
