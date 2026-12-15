"""Focused rollout configuration and upstream theorem-JSON regressions."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from contributions.scripts.llm_client import DEFAULT_HUGGINGFACE_MODEL
from contributions.scripts.run_mutation_rollout import command, PILOT, MUTATORS
from contributions.scripts.benchmark_theorem_annotation import load_case
from contributions.scripts.proof_annotator import parse_theorem_annotation, THEOREM_ANNOTATION_PROMPT_VERSION


class Qwen7BRolloutTests(unittest.TestCase):
    def args(self, device='cpu'):
        return SimpleNamespace(input=Path('input'), project_dir=Path('lean'),
                               model=DEFAULT_HUGGINGFACE_MODEL, hf_device=device, model_revision='pinned')

    def test_default_is_official_7b(self):
        self.assertEqual(DEFAULT_HUGGINGFACE_MODEL, 'Qwen/Qwen2.5-Coder-7B-Instruct')

    def test_pilot_is_compact_but_full_is_uncapped(self):
        self.assertEqual(len(PILOT), 2)
        pilot = command(self.args(), Path('pilot-work'), Path('pilot-output'), PILOT)
        full = command(self.args(), Path('full-work'), Path('full-output'))
        self.assertEqual(pilot[pilot.index('--max-candidates-per-proof') + 1], '1')
        self.assertNotIn('--max-candidates-per-proof', full)
        self.assertNotIn('--theorem', full)
        self.assertTrue(all(mutator in pilot and mutator in full for mutator in MUTATORS))
        for cmd in (pilot, full):
            self.assertEqual(cmd[cmd.index('--model') + 1], DEFAULT_HUGGINGFACE_MODEL)
            self.assertEqual(cmd[cmd.index('--annotation-retries') + 1], '0')
            self.assertEqual(cmd[cmd.index('--hf-revision') + 1], 'pinned')

    def test_explicit_gpu_choice_is_forwarded(self):
        cmd = command(self.args('cuda'), Path('work'), Path('out'))
        self.assertEqual(cmd[cmd.index('--hf-device') + 1], 'cuda')

    def test_coworker_backtick_fix_is_preserved(self):
        raw = json.dumps(dict(explanation='The wrong lemma has incompatible hypotheses.',
                              fix_suggestion='Replace `wrong` with `right` to match the goal.'))
        parsed = parse_theorem_annotation(raw, 'wrong', 'right')
        self.assertIn('`wrong`', parsed['fix_suggestion'])
        self.assertEqual(THEOREM_ANNOTATION_PROMPT_VERSION, 'thm-json-repair-v1')
        with self.assertRaises(ValueError):
            parse_theorem_annotation('Extra prose\n' + raw, 'wrong', 'right')

    def test_benchmark_uses_current_prompt_and_requires_verified_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generated = dict(job_id='probe', mutator_id='theorem.replace.v1', status='generated',
                             original_lemma=dict(name='right', statement='True'),
                             substitute_lemma=dict(name='wrong', statement='False'),
                             pair=dict(incorrect_proof='theorem probe : True := by exact wrong'),
                             mutation_site=dict(line=1))
            verified = dict(job_id='probe', status='accepted_failure',
                            errors=[dict(line=1, col=0, message='type mismatch')],
                            diagnostic=dict(state_at_error='⊢ True'))
            (root / 'generations.jsonl').write_text(json.dumps(generated) + '\n')
            path = root / 'verifications.jsonl'
            path.write_text(json.dumps(verified) + '\n')
            _, _, messages = load_case(root, 'probe')
            self.assertIn('Return ONLY one JSON object', messages[1]['content'])
            self.assertIn('correct_name: right', messages[1]['content'])
            verified['status'] = 'rejected'
            path.write_text(json.dumps(verified) + '\n')
            with self.assertRaises(ValueError):
                load_case(root, 'probe')


if __name__ == '__main__': unittest.main()
