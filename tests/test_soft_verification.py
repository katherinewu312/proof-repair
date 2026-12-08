"""Regression tests for compiler evidence surviving optional feedback failures."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
from contributions.scripts.lean_verifier import (
    collect_failure_feedback, MISSING_PROOF_STATE, LeanEnvSession,
)
from contributions.scripts.mutate_theorem import classify_compile


def response(error=True, state=None):
    pos = NS(line=2, column=2)
    message = NS(severity='error', data='type mismatch', start_pos=pos, end_pos=pos)
    tactic = NS(start_pos=pos, end_pos=pos, goals=state, used_constants=[])
    return NS(messages=[message] if error else [], tactics=[tactic] if state else [], infotree=None, env=0)


class SoftVerificationTests(unittest.TestCase):
    def test_oversized_model_input_is_not_truncated(self):
        from contributions.scripts.llm_client import check_context_window, ModelContextExceeded
        check_context_window(100, 20, 120)
        with self.assertRaises(ModelContextExceeded):
            check_context_window(100, 21, 120)

    def test_success_never_requests_feedback(self):
        run = Mock()
        result = collect_failure_feedback(response(False), run, Mock(), 0, 'by\n  rfl')
        self.assertTrue(result.ok)
        run.assert_not_called()

    def test_timeout_falls_back_and_retains_error(self):
        run = Mock(side_effect=[TimeoutError(), response(state='⊢ True')])
        recover = Mock()
        result = collect_failure_feedback(response(), run, recover, 10, '\n' * 11 + '  bad')
        self.assertEqual(result.state_at_error, '⊢ True')
        self.assertEqual(result.first_error.line, 12)
        self.assertEqual(result.line_at_error, 'bad')
        self.assertEqual(result.first_error.message, 'type mismatch')
        self.assertEqual(result.feedback_status, 'tactic_list')
        recover.assert_called_once()

    def test_missing_state_is_exportable_compiler_failure(self):
        result = collect_failure_feedback(response(), Mock(side_effect=[TimeoutError(), BrokenPipeError()]),
                                          Mock(), 0, 'by\n  bad')
        self.assertEqual(result.state_at_error, MISSING_PROOF_STATE)
        self.assertIsNotNone(result.diagnostic())
        self.assertIsNone(classify_compile(result))
        self.assertEqual(result.feedback_status, 'missing')

    def test_tree_state_short_circuits_fallback(self):
        run = Mock(return_value=response(state='⊢ True'))
        result = collect_failure_feedback(response(), run, Mock(), 0, 'by\n  bad')
        self.assertEqual(result.feedback_status, 'tactics_tree')
        run.assert_called_once_with(infotree='tactics')

    def test_placeholder_survives_all_export_categories(self):
        from contributions.scripts.april_formatter import format_april_record, APRIL_FIELDS
        from contributions.scripts.proof_annotator import annotation_user_prompt
        original = {"correct_proof": "original", "src_hash": "hash", "source": "openai_math", "source_file": "Probe.lean"}
        pair = {"correct_proof": "original", "incorrect_proof": "broken"}
        diagnostic = {"line": 1, "col": 0, "error": "type mismatch", "line_at_error": "broken",
                      "state_at_error": MISSING_PROOF_STATE}
        for category in ("lme", "mlme", "tme", "thme"):
            row = format_april_record(original, pair, error_type=category,
                                      verification={"diagnostic": diagnostic},
                                      annotation={"explanation": "bad type", "fix_suggestion": "use the correct type"})
            self.assertEqual(tuple(row), APRIL_FIELDS)
            self.assertEqual(row["state_at_error"], MISSING_PROOF_STATE)
        self.assertIn(MISSING_PROOF_STATE, annotation_user_prompt("broken", MISSING_PROOF_STATE, "broken", "type mismatch"))

    def test_file_timeout_recovers_and_next_proof_succeeds(self):
        class Server:
            def __init__(self): self.calls = 0
            def run(self, request, timeout):
                self.calls += 1
                if self.calls == 1: raise TimeoutError()
                return response(False)
            def kill(self): pass
        server = Server()
        session = LeanEnvSession(__import__('pathlib').Path('.'), 1, server_factory=lambda: server)
        session._file_command = lambda **kw: kw
        self.assertTrue(session.compile_file('by\n  rfl').timed_out)
        self.assertTrue(session.compile_file('by\n  rfl').ok)

    def test_declaration_rebuilds_prefix_after_feedback_timeout(self):
        session = LeanEnvSession(__import__('pathlib').Path('.'), 1)
        session._command = lambda **kw: kw
        session._prefix_env = Mock(side_effect=[1, 1, 2])
        session._run = Mock(side_effect=[response(), TimeoutError(), response(state='⊢ True')])
        session.restart = Mock()
        result = session.compile_declaration('key', 'prefix', 'by\n  bad', 5, '\n'*6+'  bad')
        self.assertEqual(result.first_error.line, 7)
        self.assertEqual(result.state_at_error, '⊢ True')
        self.assertEqual(session._run.call_args.args[0]['env'], 2)

if __name__ == '__main__': unittest.main()
