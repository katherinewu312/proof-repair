"""Prepared theorem jobs for the shared mutation runner.

Keeps occurrence enumeration, deterministic selection and Lean environment reuse
separate from the pair-only mutator. No standalone CLI, annotation or export.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Mapping, Sequence

try:
    from .lean_verifier import CompileResult, LeanEnvSession, PrefixError, TacticSpan
    from .lemma_retrieval import (
        DEFAULT_PACKAGES,
        QUERY_STRATEGIES,
        CachedRetriever,
        LeanExploreLocalRetriever,
        LeanExploreRetriever,
        NameOverlapRetriever,
    )
    from .mutate_theorem import (
        ERROR_TYPE,
        OCCURRENCE_POLICIES,
        LeanConstant,
        LemmaOccurrence,
        NeighborFilter,
        TargetSpans,
        choose_occurrences,
        choose_substitute,
        classify_compile,
        declaration_text,
        filter_neighbors,
        identifier_tokens,
        lemma_card,
        normalize_proof,
        resolution_queries,
        select_occurrences,
        target_spans,
        mutate_proof,
    )
    from .mutation_adapters import THEOREM_REPLACE
    from .mutation_utils import LockedJournal, record_rejection, require_string, sha256_text
except ImportError:  # Direct script execution.
    from lean_verifier import CompileResult, LeanEnvSession, PrefixError, TacticSpan
    from lemma_retrieval import (
        DEFAULT_PACKAGES,
        QUERY_STRATEGIES,
        CachedRetriever,
        LeanExploreLocalRetriever,
        LeanExploreRetriever,
        NameOverlapRetriever,
    )
    from mutate_theorem import (
        ERROR_TYPE,
        OCCURRENCE_POLICIES,
        LeanConstant,
        LemmaOccurrence,
        NeighborFilter,
        TargetSpans,
        choose_occurrences,
        choose_substitute,
        classify_compile,
        declaration_text,
        filter_neighbors,
        identifier_tokens,
        lemma_card,
        normalize_proof,
        resolution_queries,
        select_occurrences,
        target_spans,
        mutate_proof,
    )
    from mutation_adapters import THEOREM_REPLACE
    from mutation_utils import LockedJournal, record_rejection, require_string, sha256_text


@dataclass
class Journals:
    baseline: LockedJournal
    occurrences: LockedJournal
    mutations: LockedJournal
    verifications: LockedJournal
    rejections: LockedJournal
    neighbors: LockedJournal


class ThreadLocalSessions:
    def __init__(self, factory: Callable[[], Any]) -> None:
        self.factory = factory
        self.local = threading.local()
        self.created: list[Any] = []
        self.lock = threading.Lock()

    def get(self) -> Any:
        session = getattr(self.local, "session", None)
        if session is None:
            session = self.factory()
            self.local.session = session
            with self.lock:
                self.created.append(session)
        return session

    def close(self) -> None:
        for session in self.created:
            restart = getattr(session, "restart", None)
            if callable(restart):
                restart()


def mutation_job_id(src_hash: str, occurrence_index: int, attempt: int) -> str:
    return f"{ERROR_TYPE}:{src_hash}:{occurrence_index}:{attempt}"


def compile_variant(
    correct: str, variant: str, spans: TargetSpans, mode: str, session: Any, key: str
) -> CompileResult:
    """Compile the original or a mutation in the chosen mode."""
    if mode == "file":
        return session.compile_file(variant)
    delta = len(variant) - len(correct)
    return session.compile_declaration(
        key, correct[:spans.split], declaration_text(variant, spans, delta), spans.line_offset, variant
    )


def compile_summary(result: CompileResult) -> dict[str, Any]:
    value = result.to_dict()
    value["errors"] = value["errors"][:5]
    value["ok"] = result.ok
    return value


def resolve_names(
    row: Mapping[str, Any], spans: TargetSpans, mode: str, names: Sequence[str], session: Any
) -> dict[str, list[LeanConstant]]:
    source = row["correct_proof"]
    if mode == "env":
        raw = session.resolve(row["src_hash"], source[:spans.split], names)
    else:
        raw = session.resolve(row["src_hash"], source[:spans.declaration_end], names, inline=True)
    return {query: [LeanConstant.from_dict(match) for match in matches] for query, matches in raw.items()}


def baseline_check(row: Mapping[str, Any], spans: TargetSpans, args: argparse.Namespace, session: Any) -> dict[str, Any]:
    src_hash = row["src_hash"]
    if row.get("contains_sorry_or_admit"):
        return {"src_hash": src_hash, "status": "rejected", "reason": "target_contains_sorry_or_admit"}
    modes = ("env", "file") if args.compile_mode == "env" else ("file",)
    attempts: dict[str, Any] = {}
    result = CompileResult()
    for mode in modes:
        result = compile_variant(row["correct_proof"], row["correct_proof"], spans, mode, session, src_hash)
        attempts[mode] = compile_summary(result)
        if result.ok and not result.uses_sorry:
            return {
                "src_hash": src_hash,
                "status": "valid",
                "compile_mode": mode,
                "attempts": attempts,
                "tactics": [asdict(tactic) for tactic in result.tactics],
            }
    if result.timed_out:
        reason = "baseline_timeout"
    elif result.ok and result.uses_sorry:
        reason = "baseline_uses_sorry"
    else:
        reason = "baseline_failed"
    return {"src_hash": src_hash, "status": "rejected", "reason": reason, "attempts": attempts}


def occurrence_phase(
    row: Mapping[str, Any], spans: TargetSpans, baseline: Mapping[str, Any], args: argparse.Namespace, session: Any
) -> dict[str, Any]:
    src_hash = row["src_hash"]
    tokens = identifier_tokens(row, spans)
    try:
        resolutions = resolve_names(row, spans, baseline["compile_mode"], resolution_queries(tokens), session)
    except (TimeoutError, PrefixError) as error:
        session.restart()
        reason = "timeout" if isinstance(error, TimeoutError) else "repl_crash"
        return {"src_hash": src_hash, "status": "rejected", "reason": reason, "detail": str(error)[:300]}
    tactics = [
        TacticSpan(**{**tactic, "used_constants": tuple(tactic.get("used_constants", ()))})
        for tactic in baseline.get("tactics", [])
    ]
    occurrences, skipped = select_occurrences(
        row["correct_proof"], tokens, resolutions, tactics, packages=args.packages
    )
    return {
        "src_hash": src_hash,
        "status": "extracted",
        "tokens": len(tokens),
        "lemma_occurrences": len(occurrences),
        "skipped_tokens": skipped,
        "occurrences": [occurrence.to_dict() for occurrence in occurrences],
    }


def neighbor_phase(
    row: Mapping[str, Any],
    spans: TargetSpans,
    baseline: Mapping[str, Any],
    selected: Sequence[LemmaOccurrence],
    args: argparse.Namespace,
    session: Any,
    retriever: Any,
    journals: Journals,
) -> dict[int, NeighborFilter | str]:
    """Retrieve and filter neighbours; returns a NeighborFilter or a rejection reason per occurrence."""
    src_hash = row["src_hash"]
    pending = [o for o in selected if journals.mutations.get(mutation_job_id(src_hash, o.occurrence_index, 0)) is None]
    if not pending:
        return {}
    candidates: dict[int, list[str]] = {}
    for occurrence in pending:
        if args.force_substitute:
            candidates[occurrence.occurrence_index] = [args.force_substitute]
        else:
            found = retriever.neighbors(occurrence.lemma.name, occurrence.lemma.statement, args.neighbors_k)
            candidates[occurrence.occurrence_index] = [candidate.name for candidate in found]
    names = sorted({name for values in candidates.values() for name in values})
    resolutions: dict[str, list[LeanConstant]] = {}
    if names:
        try:
            resolutions = resolve_names(row, spans, baseline["compile_mode"], names, session)
        except (TimeoutError, PrefixError) as error:
            session.restart()
            reason = "timeout" if isinstance(error, TimeoutError) else "repl_crash"
            return {occurrence.occurrence_index: reason for occurrence in pending}
    outcome: dict[int, NeighborFilter | str] = {}
    for occurrence in pending:
        names_for = candidates[occurrence.occurrence_index]
        if not names_for:
            outcome[occurrence.occurrence_index] = "no_neighbors"
            continue
        outcome[occurrence.occurrence_index] = filter_neighbors(
            occurrence.lemma,
            names_for,
            resolutions,
            drop_namespace_variants=not args.keep_namespace_variants,
            drop_deprecated_aliases=not args.keep_deprecated_aliases,
            forced=bool(args.force_substitute),
        )
    return outcome


def rejected_generation(
    job_id: str,
    row: Mapping[str, Any],
    occurrence: LemmaOccurrence,
    attempt: int,
    reason: str,
    neighbor_filter: NeighborFilter | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "job_id": job_id,
        "src_hash": row["src_hash"],
        "status": "rejected",
        "mutator_id": THEOREM_REPLACE,
        "error_type": "thme",
        "reason": reason,
        "occurrence_index": occurrence.occurrence_index,
        "attempt_index": attempt,
        "original_lemma": lemma_card(occurrence.lemma, occurrence.token),
        "substitute_lemma": None,
    }
    if neighbor_filter is not None:
        record["neighbors_considered"] = list(neighbor_filter.considered)
        record["neighbors_dropped"] = [list(item) for item in neighbor_filter.dropped]
    return record


def build_mutation(
    record: Mapping[str, Any],
    occurrence: LemmaOccurrence,
    replacement: LeanConstant,
    neighbor_filter: NeighborFilter,
    *,
    attempt: int,
    global_seed: int,
    derived: int,
) -> dict[str, Any]:
    """Mutation record with correct and mutated proof."""
    pair = mutate_proof(record, occurrence=occurrence, replacement=replacement)
    correct, incorrect = pair["correct_proof"], pair["incorrect_proof"]
    return {
        "src_hash": require_string(record, "src_hash"),
        "error_type": ERROR_TYPE,
        "occurrence_index": occurrence.occurrence_index,
        "attempt_index": attempt,
        "global_seed": global_seed,
        "derived_seed": derived,
        "correct_proof": correct,
        "incorrect_proof": incorrect,
        "length_delta": len(incorrect) - len(correct),
        "original_lemma": lemma_card(occurrence.lemma, occurrence.token),
        "substitute_lemma": lemma_card(replacement),
        "mutation_site": {
            "line": occurrence.line,
            "col_start": occurrence.col_start,
            "col_end": occurrence.col_end,
            "occurrence_index": occurrence.occurrence_index,
            "start_char": occurrence.start,
            "end_char": occurrence.end,
        },
        "neighbors_considered": list(neighbor_filter.considered),
        "neighbors_after_filter": neighbor_filter.kept_names,
        "neighbors_dropped": [list(item) for item in neighbor_filter.dropped],
    }


def generate_job(
    row: Mapping[str, Any],
    occurrence: LemmaOccurrence,
    attempt: int,
    filters: Mapping[int, NeighborFilter | str],
    tried: Sequence[str],
    args: argparse.Namespace,
    journals: Journals,
) -> dict[str, Any]:
    src_hash = row["src_hash"]
    job_id = mutation_job_id(src_hash, occurrence.occurrence_index, attempt)
    if attempt == 0:
        outcome = filters[occurrence.occurrence_index]
        if isinstance(outcome, str):
            return rejected_generation(job_id, row, occurrence, attempt, outcome)
        neighbor_filter = outcome
    else:
        first = journals.mutations.get(mutation_job_id(src_hash, occurrence.occurrence_index, 0))
        assert first is not None and "neighbor_filter" in first
        neighbor_filter = NeighborFilter.from_dict(first["neighbor_filter"])
    choice = choose_substitute(
        neighbor_filter.kept,
        global_seed=args.seed,
        src_hash=src_hash,
        occurrence_index=occurrence.occurrence_index,
        attempt=attempt,
        exclude=tried,
    )
    if choice is None:
        return rejected_generation(job_id, row, occurrence, attempt, "no_neighbors_after_filter", neighbor_filter)
    replacement, derived = choice
    mutation = build_mutation(
        row, occurrence, replacement, neighbor_filter, attempt=attempt, global_seed=args.seed, derived=derived
    )
    mutation.update({
        "mutator_id": THEOREM_REPLACE,
        "error_type": "thme",
        "pair": {"correct_proof": mutation["correct_proof"], "incorrect_proof": mutation["incorrect_proof"]},
        "job_id": job_id,
        "status": "generated",
        "neighbor_filter": neighbor_filter.to_dict(),
        "incorrect_sha256": sha256_text(mutation["incorrect_proof"]),
    })
    return mutation


def verify_job(
    row: Mapping[str, Any],
    spans: TargetSpans,
    mode: str,
    generated: Mapping[str, Any],
    accepted_texts: set[str],
    args: argparse.Namespace,
    session: Any,
) -> dict[str, Any]:
    base = {"job_id": generated["job_id"], "src_hash": row["src_hash"], "compile_mode": mode}
    if normalize_proof(generated["incorrect_proof"]) in accepted_texts:
        return {**base, "status": "rejected", "reason": "duplicate"}
    result = compile_variant(row["correct_proof"], generated["incorrect_proof"], spans, mode, session, row["src_hash"])
    reason = classify_compile(result, reject_unknown_identifier=not args.keep_unknown_identifier)
    if reason is not None:
        return {**base, "status": "rejected", "reason": reason, "compile": compile_summary(result)}
    diagnostic = result.diagnostic()
    assert diagnostic is not None and result.first_error is not None
    return {
        **base,
        "status": "accepted_failure",
        "errors": [asdict(error) for error in result.errors],
        "first_error": asdict(result.first_error),
        "diagnostic": asdict(diagnostic),
        "feedback_status": result.feedback_status,
        "feedback_errors": list(result.feedback_errors),
    }


def mutation_phase(
    row: Mapping[str, Any],
    spans: TargetSpans,
    baseline: Mapping[str, Any],
    selected: Sequence[LemmaOccurrence],
    filters: Mapping[int, NeighborFilter | str],
    args: argparse.Namespace,
    session: Any,
    journals: Journals,
) -> None:
    """Generate and verify each occurrence; retry while it still compiles."""
    src_hash = row["src_hash"]
    mode = baseline["compile_mode"]
    accepted_texts: set[str] = set()
    for occurrence in selected:
        tried: list[str] = []
        for attempt in range(args.retry_if_compiles + 1):
            job_id = mutation_job_id(src_hash, occurrence.occurrence_index, attempt)
            generated = journals.mutations.get(job_id)
            if generated is None:
                generated = generate_job(row, occurrence, attempt, filters, tried, args, journals)
                journals.mutations.append(generated)
                if generated["status"] != "generated":
                    record_rejection(journals.rejections, job_id, "generation", generated["reason"])
            if generated["status"] != "generated":
                break
            tried.append(generated["substitute_lemma"]["resolved_name"])
            verified = journals.verifications.get(job_id)
            if verified is None:
                verified = verify_job(row, spans, mode, generated, accepted_texts, args, session)
                journals.verifications.append(verified)
                if verified["status"] != "accepted_failure":
                    record_rejection(journals.rejections, job_id, "verification", verified["reason"])
            if verified["status"] == "accepted_failure":
                accepted_texts.add(normalize_proof(generated["incorrect_proof"]))
                break
            if verified.get("reason") != "still_compiles":
                break


def process_proof(
    row: Mapping[str, Any], args: argparse.Namespace, session: Any, retriever: Any, journals: Journals
) -> None:
    src_hash = row["src_hash"]
    session.begin_proof(src_hash)
    try:
        spans = target_spans(row)
    except ValueError as error:
        if journals.baseline.get(src_hash) is None:
            journals.baseline.append({
                "src_hash": src_hash, "status": "rejected", "reason": "invalid_record", "detail": str(error),
            })
            record_rejection(journals.rejections, "baseline:" + src_hash, "baseline", "invalid_record")
        return
    baseline = journals.baseline.get(src_hash)
    if baseline is None:
        baseline = baseline_check(row, spans, args, session)
        journals.baseline.append(baseline)
        if baseline["status"] != "valid":
            record_rejection(journals.rejections, "baseline:" + src_hash, "baseline", baseline["reason"])
    if baseline["status"] != "valid":
        return
    found = journals.occurrences.get(src_hash)
    if found is None:
        found = occurrence_phase(row, spans, baseline, args, session)
        journals.occurrences.append(found)
        if found["status"] != "extracted":
            record_rejection(journals.rejections, "occurrences:" + src_hash, "occurrences", found["reason"])
    if found["status"] != "extracted":
        return
    occurrences = [LemmaOccurrence.from_dict(value) for value in found["occurrences"]]
    selected = choose_occurrences(
        occurrences,
        src_hash=src_hash,
        global_seed=args.seed,
        policy=args.occurrence_policy,
        max_candidates=args.max_candidates_per_proof,
        lemma=args.lemma,
    )
    filters = neighbor_phase(row, spans, baseline, selected, args, session, retriever, journals)
    mutation_phase(row, spans, baseline, selected, filters, args, session, journals)


def make_retriever(args: argparse.Namespace, session_factory: Callable[[], Any]) -> Any:
    if args.retriever == "leanexplore":
        return LeanExploreRetriever(
            packages=args.packages, query_strategy=args.query_strategy, timeout=args.leanexplore_timeout
        )
    if args.retriever == "leanexplore-local":
        return LeanExploreLocalRetriever(packages=args.packages, query_strategy=args.query_strategy)
    path = args.declarations_file or (args.work_dir / "theorem_names.txt")
    if not path.is_file():
        session = session_factory()
        try:
            count = session.export_theorem_names("declarations-export", args.declarations_header, path, args.packages)
        finally:
            session.restart()
        print(f"Exported {count} theorem names to {path}", file=sys.stderr)
    return NameOverlapRetriever(path)



def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prefix-timeout", type=float, help="Seconds for the per-proof prefix (default 4x --lean-timeout)")
    parser.add_argument(
        "--compile-mode", choices=("env", "file"), default="env",
        help="env: elaborate the text before the declaration once (falls back to file per proof); file: whole file each time",
    )
    # Retrieval.
    parser.add_argument(
        "--retriever", choices=("leanexplore", "leanexplore-local", "name-overlap"), default="leanexplore"
    )
    parser.add_argument("--neighbors-k", type=int, default=5)
    parser.add_argument("--query-strategy", choices=QUERY_STRATEGIES, default="name")
    parser.add_argument("--packages", nargs="+", default=list(DEFAULT_PACKAGES),
                        help="Library packages whose lemmas may be mutated and retrieved")
    parser.add_argument("--leanexplore-timeout", type=float, default=30.0)
    parser.add_argument("--declarations-file", type=Path,
                        help="name-overlap only: one theorem name per line (exported from Lean when missing)")
    parser.add_argument("--declarations-header", default="import Mathlib",
                        help="name-overlap only: Lean header used to export the declarations file")
    # Occurrences and substitution.
    parser.add_argument("--occurrence-policy", choices=OCCURRENCE_POLICIES, default="each")
    parser.add_argument("--max-candidates-per-proof", type=int)
    parser.add_argument("--lemma", help="Only mutate occurrences of this lemma")
    parser.add_argument("--force-substitute", help="Debugging: skip retrieval and use this substitute (needs --lemma)")
    parser.add_argument("--retry-if-compiles", type=int, default=0,
                        help="Try up to this many other candidates when a mutation still compiles (paper: 0)")
    parser.add_argument("--keep-unknown-identifier", action="store_true",
                        help="Keep mutations whose only errors are unknown identifiers")
    parser.add_argument("--keep-namespace-variants", action="store_true")
    parser.add_argument("--keep-deprecated-aliases", action="store_true")


SETTINGS = (
    "prefix_timeout", "compile_mode", "retriever", "neighbors_k", "query_strategy",
    "packages", "leanexplore_timeout", "declarations_file", "declarations_header",
    "occurrence_policy", "max_candidates_per_proof", "lemma", "force_substitute",
    "retry_if_compiles", "keep_unknown_identifier", "keep_namespace_variants",
    "keep_deprecated_aliases",
)


def settings(args: argparse.Namespace) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Path) else value
            for key in SETTINGS for value in [getattr(args, key)]}


def validate_args(args: argparse.Namespace) -> None:
    for key, minimum in (("neighbors_k", 1), ("retry_if_compiles", 0)):
        if getattr(args, key) < minimum:
            raise ValueError(f"--{key.replace('_', '-')} must be at least {minimum}")
    if args.max_candidates_per_proof is not None and args.max_candidates_per_proof < 1:
        raise ValueError("--max-candidates-per-proof must be at least 1")
    if args.force_substitute and not args.lemma:
        raise ValueError("--force-substitute requires --lemma")


def run_jobs(rows, args, *, baseline, generations, verifications, rejections,
             session_factory=None, retriever=None) -> dict[str, Any]:
    """Prepare and verify occurrence jobs in the shared runner's journals.

    Verification stays adjacent to substitution because a still-compiling result
    controls whether the existing algorithm chooses another candidate.
    """
    journals = Journals(
        baseline=baseline,
        occurrences=LockedJournal(args.work_dir / "occurrences.jsonl", "src_hash"),
        mutations=generations,
        verifications=verifications,
        rejections=rejections,
        neighbors=LockedJournal(args.work_dir / "neighbors.jsonl", "key"),
    )
    if session_factory is None:
        def session_factory():
            return LeanEnvSession(args.project_dir, args.lean_timeout, prefix_timeout=args.prefix_timeout, proof_state_timeout=args.proof_state_timeout)
    if retriever is None:
        retriever = make_retriever(args, session_factory)
    retriever = CachedRetriever(retriever, journals.neighbors, query_strategy=args.query_strategy)
    sessions = ThreadLocalSessions(session_factory)
    try:
        if args.workers == 1:
            for row in rows:
                process_proof(row, args, sessions.get(), retriever, journals)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [executor.submit(lambda row=row: process_proof(
                    row, args, sessions.get(), retriever, journals)) for row in rows]
                for future in as_completed(futures):
                    future.result()
    finally:
        sessions.close()
    return {
        "settings": settings(args),
        "retriever_backend": retriever.backend_id,
        "retriever_version": retriever.version,
        "seed_namespace": ERROR_TYPE,
        "baseline_valid": sum(r.get("status") == "valid" for r in baseline.records.values()),
        "baseline_rejected": sum(r.get("status") == "rejected" for r in baseline.records.values()),
        "lemma_occurrences": sum(r.get("lemma_occurrences", 0) for r in journals.occurrences.records.values()),
    }
