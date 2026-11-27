Examples
========

The ``examples/`` directory contains eight self-contained scripts covering the
main use cases, from basic symbolic regression to surrogate-assisted and
multi-objective optimization. Companion Jupyter notebooks with figures and full
execution output live under ``notebooks/``.

Run any script after installation:

.. code-block:: bash

   python examples/01_mggp_forrester_koza.py

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Script
     - Benchmark
     - Features demonstrated
   * - `01_mggp_forrester_koza.py <https://github.com/marcosagsf/symgene/blob/main/examples/01_mggp_forrester_koza.py>`_
     - Forrester 1D + Koza-1
     - ``SymGeneEvolver``, multi-population, custom primitive, callbacks
   * - `02_surrogate_himmelblau.py <https://github.com/marcosagsf/symgene/blob/main/examples/02_surrogate_himmelblau.py>`_
     - Himmelblau 2D
     - Surrogate + PSO, Lasso combiner, degree-2 regression
   * - `03_surrogate_ackley.py <https://github.com/marcosagsf/symgene/blob/main/examples/03_surrogate_ackley.py>`_
     - Ackley 2D
     - Surrogate + PSO, Ridge combiner, tournament selection
   * - `04_mggp_nguyen10_doublewell.py <https://github.com/marcosagsf/symgene/blob/main/examples/04_mggp_nguyen10_doublewell.py>`_
     - Nguyen-10 + Double Well
     - Rank selection, missing-variable penalty, scheduling, early stopping
   * - `05_schwefel_custom_pset.py <https://github.com/marcosagsf/symgene/blob/main/examples/05_schwefel_custom_pset.py>`_
     - Schwefel 2D
     - Custom primitives with ``sympy_fn``, ``to_latex()``, ``to_callable()``
   * - `09_tabular_benchmarks.py <https://github.com/marcosagsf/symgene/blob/main/examples/09_tabular_benchmarks.py>`_
     - UCI / PMLB tabular
     - ``TabularBenchmark``, real-data regression
   * - `10_multiobjective_mggp.py <https://github.com/marcosagsf/symgene/blob/main/examples/10_multiobjective_mggp.py>`_
     - Nguyen-7
     - ``NSGA2Selection``, accuracy vs. complexity Pareto front
   * - `11_surrogate_comparison.py <https://github.com/marcosagsf/symgene/blob/main/examples/11_surrogate_comparison.py>`_
     - Ackley 2D
     - ``SymGeneSurrogate`` vs. ``MLPSurrogate`` on the same PSO budget

The notebooks are browsable directly on GitHub:
`notebooks/ <https://github.com/marcosagsf/symgene/tree/main/notebooks>`_.
