# SQBM claim-to-artifact map

Resolve paths from the workspace. Inspect the exact artifact immediately before
writing a number. This map routes inspection; it does not certify every stored
result or turn old status prose into current measured evidence.

| Claim | Sources to inspect |
|---|---|
| Reported simulator/compiler observations | `deliverables/report/sections/03_evaluation.tex`, its explicit artifact bindings, and the owning task's retained evidence |
| Reviewed simulator examples | `standardized-quantum-benchmarks/results/examples/`, `results/GENERATION_LOG.md` when present, and `results/README.md` |
| Reviewed compiler examples | `standardized-quantum-benchmarks/results/compiler-examples/`, its manifests/logs, and `docs/compiler-reproduction.md` |
| Scientific acceptance, measurements, seed/bit-order contracts | `standardized-quantum-benchmarks/crates/`, `schemas/`, `benchmarks/`, and the corresponding tests |
| Scope, implementation state, unresolved gates | `standardized-quantum-benchmarks/docs/STATUS.md`, `ROADMAP.md`, and the specific milestone/task TASK.md, PLAN.md, REPORT.md |
| Reproduction/environment | The relevant task's invocation/manifests, pinned requirements, hashes, host/schedule fields, and reproduction guide |
| Related work | `deliverables/report/research-library-index.md`, `research-library.bib`, and actual local papers under `research/sources/` |
| Terminology/architecture context | `wiki/glossary.md`, `wiki/architecture/`, then verify against current code/contracts |

Paths such as `results/` and `docs/` in a task are normally implementation-root
paths; older records may use the former `projects/` workspace. Resolve the
artifact rather than copying an obsolete path or fabricating a replacement.
Ignored evidence is still evidence on disk; absence from Git is not proof of
failure, and presence of a folder is not proof of a verified result. Missing
full datasets cannot be replaced by a few reviewed examples for aggregate claims.

Keep these distinct, following the report AGENTS.md and current verified records:

- Simulator/compilation results may support their recorded observations on the
  declared cases, SDK versions, host, seeds, and timing boundaries.
- Runtime golden vectors/schema tests support local contract behavior, not
  runtime throughput, latency, or live SDK execution measurements.
- Proposed hardware and mitigation protocols are not executed experiments.

The existing report describes 120 measured simulator passes and 420 measured
compiler samples. Those are claims to trace, not constants to insert whenever
numbers are missing. Never infer hardware validation, remote-CI success,
quantum advantage, or universal SDK superiority from local software checks.
For derived quantities, preserve units, denominator, warmup policy, and source
bindings; record the derivation beside the table or in the task record. Retain
negative results and limitations. No experiment rerun is authorized by this skill.
