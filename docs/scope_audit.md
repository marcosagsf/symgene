# Scope Audit — v0.3.0 (JOSS preparation)

Date: 2026-12-12

Goal (per dev roadmap, 12 Dec task): for the JOSS release, public code that is
exercised by *neither* a test *nor* an example/notebook is a liability
(maintenance debt + coverage risk). This document walks every module and
records, for each, whether it is covered by a test, by an example/notebook, and
whether it is part of the public API — then a decision: **KEEP / MERGE /
REMOVE**, with a written justification for every non-KEEP.

Baseline: `290 passed, 1 skipped`, TOTAL coverage **89%** (`pytest --cov`).

## Summary of decisions

- The heavy pruning already happened in v0.3.0 (LLM, advisor, neural
  surrogate, classifier, lexicase, scheduler were removed). As a result **no
  current package module is a pure liability** — every module below has a test
  and/or an example.
- One deferred decision from the 08-dec task is **closed here**: the
  `SurrogateBase` ABC → **KEEP** (justification below).
- One genuine cleanup to execute in the 17-dec prune: **MERGE** the duplicated
  `save_result`/`load_result` helpers into a single source of truth.
- Three coverage gaps noted; only `results.py` is actioned now (15-dec task),
  the other two are justified as acceptable.
- Local untracked cruft (`tests/advisor/`, `tests/llm/` leftover `__pycache__`,
  `docs/_build/`) is **not** tracked by git, so there is nothing to remove from
  the repository — only a local `pyclean`/`git clean` housekeeping note.

## Module table

Legend — Test: covered by a test. Ex: used by an example or notebook.
Pub: part of the public API (`__all__` of `symgene` or a public subpackage).
Cov: line coverage from the baseline run.

| Module | Test | Ex | Pub | Cov | Decision |
|---|---|---|---|---|---|
| `__init__.py` | ✓ | ✓ | ✓ | 83% | KEEP |
| `regressor.py` | ✓ | — | ✓ | 94% | KEEP |
| `evolver.py` | ✓ | ✓ | ✓ | 95% | KEEP |
| `population.py` | ✓ | ✓ | ✓ | 92% | KEEP |
| `primitive_set.py` | ✓ | ✓ | ✓ | 94% | KEEP |
| `fitness.py` | ✓ | ✓ | ✓ | 100% | KEEP |
| `results.py` | ✓ | ✓ | ✓ | **61%** | KEEP + refactor (15-dec) |
| **benchmarks/** | | | | | |
| `koza.py` | ✓ | — | ✓ | 100% | KEEP |
| `nguyen.py` | ✓ | — | ✓ | 100% | KEEP |
| `optimization.py` | ✓ | ✓ | ✓ | 95% | KEEP |
| `tabular.py` | ✓ | ✓ | ✓ | **50%** | KEEP (gap = network paths, see below) |
| `feynman.py` | ✓ | — | ✓ | 100% | KEEP |
| `heat_transfer.py` | ✓ | — | ✓ | 100% | KEEP (see note) |
| **selection/** | | | | | |
| `tournament / roulette / rank` | ✓ | ✓ | ✓ | 100% | KEEP |
| `gene_selection.py` | ✓ | — | ✓ | 100% | KEEP |
| `nsga2.py` | ✓ | ✓ | ✓ | 92% | KEEP |
| **combiners/** | | | | | |
| `ridge.py` | ✓ | ✓ | ✓ | 100% | KEEP |
| `lasso.py` | ✓ | ✓ | ✓ | 93% | KEEP |
| `linear.py` | ✓ | ✓ | ✓ | **76%** | KEEP (gap = OLS fallback branch) |
| `base.py` | ✓ | — | ✓ | 95% | KEEP |
| **primitives/** (12 files) | ✓ | ✓ | ✓ | 88–100% | KEEP — all 8 families feed `catalog._build_all` |
| **operators/** (crossover/mutation/migration) | ✓ | ✓ | ✓ | 93–97% | KEEP |
| **metrics/** (regression/complexity/diversity) | ✓ | ✓ | ✓ | 100% | KEEP |
| **callbacks/** (base/early_stopping/logger) | ✓ | ✓ | ✓ | 100% | KEEP |
| **optimization/** (pso/base) | ✓ | ✓ | ✓ | 98–100% | KEEP |
| **surrogate/** | | | | | |
| `mggp_surrogate.py` | ✓ | ✓ | ✓ | 100% | KEEP |
| `base.py` (`SurrogateBase` ABC) | ✓ | — | ✓ | 100% | KEEP — closes deferred decision |
| **visualization/** (expression/population_stats) | ✓ | ✓ | ✓ | 98–99% | KEEP |
| **io/** | | | | | |
| `checkpoint.py` | ✓ | — | ✓ | 78% | KEEP |
| `serialization.py` | ✓ | — | ✓ | 100% | **MERGE** (dup helpers, see below) |
| `export.py` | ✓ | — | ✓ | 100% | KEEP |

## Written justifications (non-KEEP and deferred items)

### MERGE — `io/serialization.py` ↔ `symgene/__init__.py`
`save_result()` / `load_result()` are defined **twice**: once in
`symgene/io/serialization.py` and again, byte-for-byte equivalent, in
`symgene/__init__.py`. Two sources of truth for the same public helper is a
maintenance hazard. Decision: keep `symgene.io.serialization` as the single
implementation and have `symgene/__init__.py` re-export it.
**Done (17-dec prune):** `symgene/__init__.py` now does
`from symgene.io.serialization import save_result, load_result`; the duplicate
definitions were removed.

### KEEP (deferred) — `SurrogateBase` ABC
The 08-dec task flagged this as possible YAGNI (one concrete implementation,
`SymGeneSurrogate`). Decision: **KEEP**. The paper (`paper.md`) documents the
surrogate interface as the user-facing extension point, and the ABC is small
(43 lines), fully covered, and gives the surrogate layer a stable contract for
the post-JOSS neural backends (v1.0.0). Removing it now would force a paper
edit and weaken the "pluggable surrogate" narrative for a marginal LOC saving.

### KEEP (noted) — `benchmarks/heat_transfer.py` (`dittus_boelter`)
Public, fully tested, but has no dedicated example and its original intended
consumer (the removed `AIGuidedEvolver` benchmark loop) is gone. Kept because:
it is a self-contained analytic SR benchmark (18 lines), ties the library to
the author's nuclear-engineering domain, and costs nothing to maintain. If a
JOSS reviewer objects to an orphan benchmark, the fallback is to defer it to
the post-JOSS line — recorded here so the call is explicit.

### Coverage gaps accepted
- `tabular.py` (50%): the uncovered lines are the `fetch_openml` / `pmlb`
  download paths, which require network access and are deliberately not hit in
  CI. The offline datasets and the public surface are tested. Acceptable.
- `combiners/linear.py` (76%): uncovered lines are the degenerate OLS fallback
  (singular design matrix). Low-risk; may add a targeted test later, not a
  blocker.

### Housekeeping (no commit needed)
`tests/advisor/` and `tests/llm/` contain only stale `__pycache__` left over
from the v0.3.0 source removals, and `docs/_build/` is a local Sphinx build.
None are tracked by git (all under `__pycache__/` / `build/` ignore rules), so
there is nothing to remove from the repository — only `git clean -xdf docs`
and a `pyclean tests` locally.
