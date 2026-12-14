"""Generate and validate natural-language diagnostics for failing Lean proofs."""
from __future__ import annotations

import json
import re
import sys
from typing import Any, Mapping, Sequence


ANNOTATION_PROMPT_VERSION = "april-appendix-c1-diagnostic-json-repair-v2"
ANNOTATION_SYSTEM_PROMPT = (
    "You are a Lean 4 programmer diagnosing one failing proof. Assume you ONLY\n"
    "see the incorrect proof text, the infoview state near the failure, and\n"
    "Lean's error message."
)


def annotation_user_prompt(
    incorrect_proof: str,
    state: str,
    line_at_error: str,
    error: str,
) -> str:
    return f'''Explain why the incorrect proof fails and how to correct it using only the
incorrect proof, infoview state, and error.
Return ONLY one JSON object with exactly these two fields:
{{
"explanation": "1--3 sentences explaining the concrete reason the proof fails",
"fix_suggestion": "1 sentence with a high-level fix (no code)"
}}
No code blocks. No extra fields. Both fields must be non-empty.

INCORRECT PROOF:
```lean4
{incorrect_proof}
```

INFOVIEW STATE:
{state}

LINE AT ERROR:
{line_at_error}

LEAN ERROR:
{error}'''


def parse_annotation(response: str) -> dict[str, str]:
    candidate = response.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(?P<body>.*?)\n```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group("body").strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ValueError("annotation response is not a JSON object") from error
    if not isinstance(value, dict) or set(value) != {"explanation", "fix_suggestion"}:
        raise ValueError("annotation must have exactly explanation and fix_suggestion")
    for key in ("explanation", "fix_suggestion"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"annotation field {key} must be a nonempty string")
        value[key] = value[key].strip()
    return value


THEOREM_ANNOTATION_PROMPT_VERSION = "thm-json-repair-v1"
THEOREM_ANNOTATION_SYSTEM_PROMPT = (
    "You are a Lean 4 programmer diagnosing one failing proof.\n"
    "You will see the incorrect proof, its state/error, and a cheatsheet of\n"
    "metadata detailing the intended (correct) theorem versus the one that was\n"
    "substituted (incorrect).\n"
    "Use this metadata to explain the failure."
)
THEOREM_ANNOTATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "fix_suggestion": {"type": "string"},
    },
    "required": ["explanation", "fix_suggestion"],
    "additionalProperties": False,
}


def format_lean_errors(errors: Sequence[Mapping[str, Any]]) -> str:
    lines = [f"line {error['line']}, col {error['col']}: {error['message']}" for error in errors]
    return "\n".join(lines) if lines else "(none)"


def fix_prefix(substitute_name: str, original_name: str) -> str:
    return f"Replace {substitute_name} with {original_name}"


def theorem_annotation_user_prompt(
    *,
    mutated_code: str,
    errors_formatted: str,
    goal_state: str | None,
    substitute_name: str,
    substitute_statement: str | None,
    original_name: str,
    original_statement: str | None,
    line: int,
) -> str:
    return f'''Explain why the proof fails by contrasting the incorrect vs intended
theorem.
Return ONLY one JSON object with exactly these two fields:
{{
"explanation": "1--3 sentences explaining the concrete reason the proof fails",
"fix_suggestion": "Start with: {fix_prefix(substitute_name, original_name)}, and briefly say why that resolves the mismatch."
}}
No code blocks. No extra fields. Both fields must be non-empty.

INCORRECT PROOF:
```lean4
{mutated_code}
```

INFOVIEW STATE:
{goal_state or "(unavailable)"}

LEAN ERRORS:
{errors_formatted}

CHEATSHEET:
incorrect_name: {substitute_name}
incorrect_statement: {substitute_statement or "(unavailable)"}
correct_name: {original_name}
correct_statement: {original_statement or "(unavailable)"}
substitution_line: {line}'''


def parse_theorem_annotation(response: str, substitute_name: str, original_name: str) -> dict[str, str]:
    value = parse_annotation(response)
    for key, text in value.items():
        if "```" in text:
            raise ValueError(f"annotation field {key} contains a code block")
    prefix = fix_prefix(substitute_name, original_name)
    if not value["fix_suggestion"].replace("`", "").startswith(prefix):
        raise ValueError(f"fix_suggestion must begin with {prefix!r}")
    return value




def request_annotation(model: Any, prompt: list[dict[str, str]], args: argparse.Namespace, state: dict[str, bool]) -> str:
    if state["structured"]:
        try:
            return model.complete_json(prompt, THEOREM_ANNOTATION_SCHEMA, args.annotation_max_tokens, name="thm_annotation")
        except RuntimeError as error:
            if "status=400" not in str(error):
                raise
            state["structured"] = False
            print("warning: structured output rejected (HTTP 400); using plain completions", file=sys.stderr)
    return model.complete(prompt, args.annotation_max_tokens)
