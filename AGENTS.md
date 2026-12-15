# Proof Repair Contributor Guide

## Project purpose

This repository studies supervised repair of failing Lean 4 proofs. The current
work reproduces and extends the mutation pipeline from **Learning to Repair Lean
Proofs from Compiler Feedback** (APRIL), using verified theorem declarations
from the OpenAI Math repository as new source material.

Authoritative context:

- APRIL paper: https://arxiv.org/pdf/2602.02990
- APRIL dataset and record format: https://huggingface.co/datasets/uw-math-ai/APRIL
- OpenAI Math repository: https://github.com/openai/math
- OpenAI Math formalization catalogue:
  https://github.com/openai/math/blob/main/lean/formalization.yaml
- Lean-Interact: https://github.com/augustepoiroux/LeanInteract

## Repository map

- `scripts/extract_openai_math.py` extracts one source unit per catalogued
  OpenAI Math target into `data/raw/openai_math/originals.jsonl`.
- `contributions/scripts/` contains mutation generators contributed by the
  project team.
- `contributions/scripts/mutate_line.py` is a dataset-neutral API that turns
  in-memory proof records into dictionaries containing exactly `correct_proof`
  and `incorrect_proof`.
- `contributions/scripts/mutation_orchestrator.py` owns mutation-independent
  jobs, pair validation, and deterministic sampling.
- `contributions/scripts/mutation_adapters.py` registers mutator implementations
  and maps each implementation ID to an APRIL error type.
- `contributions/scripts/build_mutation_contributions.py` owns the OpenAI Math
  verification, annotation, checkpoint, and export workflow.
- `contributions/scripts/proof_datasets.py`, `llm_client.py`,
  `proof_annotator.py`, and `april_formatter.py` respectively own dataset
  loading, external model access, diagnostic annotation, and APRIL record
  construction.
- `contributions/openai-math-line-mutations/` is the tracked destination for
  accepted LME and MLME JSONL records and their manifest.
- `runs/` contains ignored resumable checkpoints, model responses, verification
  results, and rejected attempts.
- `external/openai-math/lean/` is the ignored sparse checkout used to verify
  OpenAI Math sources and mutations.
- `scripts/APRIL/` handles the released APRIL benchmark and is not the verifier
  for OpenAI Math examples.

## Lean environments

The Lean projects are intentionally independent. Always run a proof in the
environment belonging to its dataset.

- Repository root: Lean 4.28.0 and its root Mathlib dependency.
- `verifier/`: APRIL's Lean 4.22.0-rc4 environment.
- `external/openai-math/lean/`: the OpenAI Math checkout's pinned toolchain
  (currently Lean 4.34.1, but the checkout is authoritative).

Never verify an OpenAI Math mutation with the root project or `verifier/`.
Use Lean-Interact configured with the local OpenAI Math project, and preserve
the source commit and verifier fingerprint in generated records.

## Setup and routine commands

Run commands from the repository root unless noted otherwise.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Follow `README.md` to sparse-clone OpenAI Math and run:

```bash
python scripts/extract_openai_math.py
```

Mutation generation is documented in `README.md`. Use `--theorem` or a small
`--limit` before a full paid model run. API keys belong in environment variables
only and must never appear in source files, JSONL outputs, manifests, logs, or
commits.

## Dataset invariants

Every exported LME or MLME record must satisfy all of the following:

1. The unmodified `correct_proof` compiles in the pinned OpenAI Math checkout.
2. The `incorrect_proof` fails in that same environment.
3. Only text within the extracted target theorem's `proof_span` is mutated; its
   statement and every auxiliary declaration remain byte-for-byte unchanged.
4. Generated replacements contain neither `sorry` nor `admit`.
5. Accepted incorrect proofs are unique within and across resumable runs.
6. Compiler location and diagnostic must come from Lean-Interact. Try a tactic
   info tree, then tactic records for the local goal. If both fail after a
   compiler-confirmed error, export "Could not retrieve proof state." and audit
   the retrieval failure. Never count timeouts as compiler failures.
7. Final records contain only the published APRIL union schema. Reproducibility
   metadata belongs in the manifest and ignored audit journals.
8. Random choices use the shared seed derivation policy, and model provenance
   is recorded outside mutation pairs and APRIL rows.

Do not export partially generated, unverifiable, compiling, duplicate, or
unannotated attempts. A missing proof state is allowed for a compiler-confirmed failure. Preserve them only in ignored audit checkpoints.

## Line-mutation protocol

- One `originals.jsonl` record is one source unit. Do not discover auxiliary
  lemmas or manufacture intermediate subproofs as part of mutation generation.
- LME uniformly samples one eligible physical proof line after the main `by`,
  redacts it with indentation preserved, and asks the configured model for
  exactly one replacement line with no semicolon.
- MLME uniformly samples a suffix cutoff. The removed suffix must contain at
  least one eligible nonblank proof line and no more than half of those lines.
- The default is one attempt per source unit and mutation type. Higher attempt
  counts are an explicit dataset-expansion choice, not a claim about APRIL's
  unpublished generation history.
- The paper's failed random-middle-block MLME experiment must not be
  reintroduced into the accepted protocol.

## Git workflow

All code changes must use a Git workflow. Before editing, confirm the target
is in the intended Git repository and inspect its working tree. Make changes
on main (explicitly approved by the team), review and test the diff, commit
and push before transferring a committed Git bundle to AWS using SCP. Do not patch deployed code directly on AWS or copy
uncommitted code there. Preserve unrelated user changes. Read-only diagnostics
may run remotely without changing application code.

## Living decisions and caveats

- **2026-12-15 — Qwen 7B rollout.** Local mutation and annotation defaults use
  `Qwen/Qwen2.5-Coder-7B-Instruct`, pinned by resolved revision for AWS runs.
  Keep native context configuration; do not enable YaRN or quantization silently.
  Benchmark one saved compiler-confirmed theorem failure on CPU and report its
  timing before launching a pilot or full run; hardware choice is a user checkpoint.
  The compact pilot uses Dixmier and TorsionFreeZeroDivisors, all four mutators,
  at most one theorem occurrence per source, and zero redundant annotation retries.
  The full run has no theorem-occurrence cap. Preserve `thm-json-repair-v1` and
  the coworker's backtick-tolerant fix-prefix validation.

- Local model requests exceeding the pinned model context window must be
  journaled as rejected attempts, including during annotation. Never truncate
  source proofs silently or switch providers to handle oversized inputs.

- **2026-10-27 — Model fidelity.** The paper names DeepSeek-V3-0324 for
  explanations/fix suggestions and uses DeepSeek for line and multi-line error
  generation. Paper-faithful runs require the exact
  `deepseek-ai/DeepSeek-V3-0324` checkpoint. A replacement must be explicit and
  must be recorded as a methodological deviation; never silently alias a newer
  `deepseek-chat` model.
- **2026-10-27 — Reproducible randomness.** Locations are uniformly sampled by
  an independent PRNG derived from the global seed, `src_hash`, mutator ID, and
  attempt index. The mutator ID is distinct from APRIL's error type so multiple
  algorithms in one category remain independent and input-order invariant.
- **2026-10-27 — Source unit.** The existing extractor's catalogue entry is the
  mutation unit even when its complete source file contains other declarations.
- **2026-10-27 — Incomplete paper appendix.** arXiv v2 ends mid-paragraph in
  Appendix E and publishes no separate MLME generation prompt. The repository's
  MLME prompt is therefore a minimal, versioned suffix-completion adaptation of
  the published LME prompt and must be stored verbatim in the run manifest.
- **2026-10-27 — Diagnostic prompt typo.** Appendix C.1's JSON example omits
  the closing quote on `fix_suggestion`. The versioned implementation closes
  that quote so the paper's simultaneous JSON-only requirement is satisfiable;
  all other diagnostic instruction wording is retained.
- **2026-10-27 — Auxiliary admissions.** Some extracted files contain `sorry`
  in declarations outside the catalogued target. These do not disqualify a
  source unit: the no-`sorry`/`admit` invariant applies to the extracted target
  `proof_span` and to generated replacement text, while full-file verification
  still requires no Lean errors.
- **2026-10-27 — Mutation/API boundary.** Line mutation is dataset-neutral:
  `mutate_line.py` accepts proof records and returns proof pairs. APRIL schema
  construction and the OpenAI Math end-to-end workflow must remain outside
  that module so other datasets can reuse the mutation algorithm.
- **2026-11-10 — Generic orchestration.** Every mutator returns exactly
  `correct_proof` and `incorrect_proof`. The caller retains source identity,
  while adapters separately declare an implementation-level `mutator_id` and
  an APRIL `error_type`. Verification, annotation, and formatting are shared
  across LME, MLME, TME, and future registered mutators.
- **2026-11-03 — OpenAI proof of concept.** Until DeepSeek-V3-0324 credentials
  are available, pilot runs use `gpt-6-luna` through the OpenAI Responses API
  with medium reasoning. Every output and manifest must retain the exact model
  identifier and record this as a protocol deviation.
- **2026-11-09 — Local proof of concept.** The pipeline may run the public,
  ungated `Qwen/Qwen2.5-Coder-1.5B-Instruct` checkpoint locally through
  Hugging Face. This requires no API key, is not paper-faithful, and must be
  recorded with provider `huggingface`, endpoint `local`, and its model/device
  provenance.
- **2026-12-14 - Theorem explanation prompt.** The theorem explanation prompt
  (`thm-json-repair-v1`) now uses the wording of the Appendix C.2 prompt
  instead of `thm-reference-card-v1`. The old prompt described the two fields
  of a JSON object in a dash list, without showing the JSON, and Qwen answered
  with Markdown headings. The JSON example differs from Appendix C.2: keys and
  values are in quotes, and the real lemma names replace `(incorrect_name)` and
  `(correct_name)`.
- **2026-12-14 - Backticks in fix suggestions.** The check that a theorem
  `fix_suggestion` starts with `Replace X with Y` now ignores backticks, so
  `` Replace `X` with `Y` `` also passes. Qwen often wrapped the names in
  backticks.

Update this section whenever new implementation facts, deviations, verifier
constraints, or data-quality findings would help the next contributor avoid
repeating investigation.
