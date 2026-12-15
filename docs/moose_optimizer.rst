Multi-Operator Optimization with MOOSE
======================================

``MooseOptimizer`` optimizes a whole LazyFrame pipeline for one accuracy target.
It calibrates every operator on a sample, then chooses

- the order of the operators, including on which side of a join each one runs,
- for each ``sem_filter``, whether to use a cascade and with which proxy (the
  helper LM, or an early exit from the main LM and at which layer),
- for each ``sem_join``, whether to compare embeddings before asking the main
  LM, and
- the two cascade thresholds of each such filter and join,

so that the pipeline is as cheap as possible while its result keeps a
precision and a recall target relative to the oracle plan: the pipeline as
written, with every operator run by the main LM.

A cascade learned one operator at a time has to give each operator the full
target, and the errors of several operators multiply. MOOSE splits one target
over the operators, spending accuracy where it saves the most cost.

Quick Start
-----------

.. code-block:: python

    import lotus
    from lotus.ast import LazyFrame
    from lotus.ast.optimizer import MooseOptimizer
    from lotus.models import LM

    lotus.settings.configure(
        lm=LM(model="gpt-4o"),
        helper_lm=LM(model="gpt-4o-mini"),
    )

    pipeline = (
        LazyFrame()
        .sem_map("Summarize the {ticket} in at most five words", suffix="summary")
        .sem_filter("The {ticket} reports a defect, not a feature request")
        .sem_filter("The {ticket} concerns billing or payments")
    )

    optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9)
    optimized = pipeline.optimize([optimizer], train_data=sample_df)

    print(optimizer.report)
    result = optimized.execute(df)

``train_data`` is the calibration sample. The guarantee holds for data the
sample was drawn from uniformly; a few hundred rows are usually needed before
any cascade can be certified. Pass the whole table with ``sample_ratio`` to let
the optimizer draw the sample.

What the Guarantee Says
-----------------------

Let the reference result be what the oracle plan returns. With probability at
least ``1 - failure_probability``, at least ``precision_target`` of the rows
the optimized pipeline returns are in the reference result; and, separately
with the same probability, it returns at least ``recall_target`` of the
reference result.

- Thresholds are certified with Clopper-Pearson bounds on the sample, corrected
  for the number of thresholds and proxies tried.
- ``failure_probability`` is split evenly over the operators that get a
  cascade.
- The bounds of consecutive operators multiply, and so do the bounds of the two
  inputs of a join. This assumes that an operator run with the main LM does not
  amplify the errors of its input.
- A ``concat`` is as accurate as its least accurate input. With
  ``drop_duplicates=True`` see `Unions`_.
- After choosing a plan the optimizer derives its bounds again from these
  rules alone, and keeps the pipeline unchanged if they miss the target.

Parameters
----------

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Meaning
   * - ``precision_target``, ``recall_target``
     - required
     - Targets for the whole pipeline
   * - ``failure_probability``
     - ``0.2``
     - Per target, split evenly over the operators that get a cascade
   * - ``cost_metric``
     - ``"seconds"``
     - What to minimise, see below
   * - ``reorder``
     - ``True``
     - ``False`` keeps the written order and only picks cascades
   * - ``proxies``
     - ``None``
     - Proxy kinds to consider; by default every kind the settings provide
   * - ``sample_ratio``, ``sample_seed``
     - ``None``, ``42``
     - Calibrate on a uniform subsample of ``train_data``
   * - ``table_cardinalities``
     - ``None``
     - Rows at execution, if different from ``train_data``: a number, or one
       per table, keyed like ``train_data``
   * - ``join_sample_ratio``
     - ``0.05``
     - Share of the pairs of a join's two samples that the main LM labels (at
       least 200 pairs)
   * - ``assume_whole_table_preserves_accuracy``
     - ``False``
     - Choose cascades for filters and joins that run before a top-K, ``head``
       or dedup
   * - ``calibration_path``
     - ``None``
     - Save the calibration, or reuse a saved one
   * - ``max_threshold_levels``, ``budget_buckets``, ``max_states``
     - ``64``, ``192``, ``2_000_000``
     - Solver settings

Cost
----

``cost_metric`` says what one call of an operator costs.

- ``"seconds"``: wall time, measured during calibration.
- ``"dollars"``: the price of the tokens used. Raises for a model without a
  price, such as a locally served one.
- A mapping such as ``{"lm": 1.0, "helper_lm": 0.1, "rm": 0.001}``: the cost of
  one call to each model, in any unit. Without ``"rm"``, embeddings are free.
- A function ``fn(node, model) -> float``: the same, per operator.

.. code-block:: python

    def cost(node, model):
        if model == "helper_lm":
            return 0.1
        return 3.0 if "contract" in getattr(node, "user_instruction", "") else 1.0

    optimizer = MooseOptimizer(0.9, 0.9, cost_metric=cost)

With a declared cost nothing is timed, so the same sample always gives the
same plan.

Which Operators Move
--------------------

Only ``sem_filter`` and ``sem_join`` have thresholds to choose. Other operators
run as written; the optimizer only decides where they go.

- Two operators keep their order when one reads a column the other writes or
  removes.
- ``sem_map``, ``sem_extract`` and the judges treat each row on its own and move
  freely within those column dependencies. A map that no filter depends on is
  moved after the filters, where it runs on fewer rows.
- ``drop`` and ``rename`` of columns move the same way. A column selection
  ``lf[["a", "b"]]`` drops every other column, so only filters cross it.
- ``sem_search``, ``sem_topk``, ``sem_dedup``, ``head``, ``tail``,
  ``nlargest``, ``nsmallest`` and ``drop_duplicates`` depend on which rows are
  present. A filter never crosses them; a map does.
- A pandas ``filter`` is exact and free. Its function is not inspected, so it
  only moves across semantic filters.
- Nothing moves across any other pandas method, or across ``sem_agg``.

Filters and joins that run before a top-K, ``head`` or dedup stay on the main
LM by default: if the input of a top-K misses some rows, the missing rows may
be exactly the top K. ``assume_whole_table_preserves_accuracy=True`` gives them
cascades anyway. Those that run before an operator the optimizer knows nothing about
always stay on the main LM.

Joins
-----

A pipeline may contain any number of ``sem_join``, inner ``merge`` and
``sem_sim_join`` operators, and a join's right input may be a DataFrame or
another LazyFrame with operators and joins of its own.

.. code-block:: python

    lotus.settings.configure(lm=lm, helper_lm=helper, rm=rm, vs=FaissVS())

    pipeline = (
        LazyFrame()
        .sem_join(teams, "The {ticket} should be handled by the team that {team}")
        .sem_filter("The {ticket} reports a defect, not a feature request")
        .sem_filter("The {team} is on call at night")
    )
    optimized = pipeline.optimize([MooseOptimizer(0.9, 0.9)], train_data=sample_df)

- An operator that reads the columns of one table may run on that table
  before the join, or on the joined rows after it. Here both filters move
  before the join, the second one into the join's right input, so the join
  compares fewer pairs. The optimizer weighs this against running a costly
  operator on a table most of whose rows the join would drop.
- The order of several joins is chosen the same way. An operator that reads
  columns of two tables waits for the join between them.
- ``sem_join`` is calibrated like a filter, on a uniform sample of the pairs of its
  two inputs' samples. Its proxy is the similarity of the two columns'
  embeddings, so it needs ``rm`` and ``vs`` in the settings. Pairs the proxy
  is sure of are accepted or rejected; the main LM sees the rest. Matches are
  usually rare among pairs, so certifying a join takes more labelled pairs
  than a filter takes rows: raise ``join_sample_ratio`` if the join stays on
  the main LM.
- An inner ``merge`` on named columns is an exact join. It costs nothing, and
  operators move across it like across a ``sem_join``.
- ``sem_sim_join`` gives each left row its ``K`` nearest right rows, whatever
  the other left rows are. Operators on the left table move across it; its
  right input is used as written.
- A join whose inputs share column names renames them (``name:left``,
  ``name:right``, or the ``merge`` suffixes). Nothing moves across such a join.
- Before a ``head`` or ``tail`` every join stays where it was written and on
  the main LM, because a join's row order depends on the plan.
- A pandas ``filter`` and a column selection do not cross joins.
- The result has the columns of the written plan, in the same order. Its rows
  may come in another order when joins were moved.

Each source table needs calibration data. Pass ``train_data`` as a mapping
from each source LazyFrame to its sample, exactly as for ``execute``:

.. code-block:: python

    tickets, teams = LazyFrame(), LazyFrame()
    pipeline = tickets.sem_join(teams.sem_filter("The {team} is on call at night"), "...")
    optimized = pipeline.optimize(
        [MooseOptimizer(0.9, 0.9)], train_data={tickets: ticket_sample, teams: team_sample}
    )

A right input given as a DataFrame is its own calibration data.

Unions
------

``LazyFrame.concat`` of several pipelines is optimized branch by branch, and the
operators after it as usual.

.. code-block:: python

    urgent = LazyFrame.concat(
        [
            tickets.sem_filter("The {ticket} reports data loss"),
            tickets.sem_filter("The {ticket} comes from an enterprise customer"),
        ],
        drop_duplicates=True,
    )

- By default ``concat`` keeps duplicates, and its result is as accurate as its
  least accurate branch: every branch gets the same target.
- ``drop_duplicates=True`` drops duplicate rows from the result. A correct row
  found by two branches then counts once while their wrong rows still add up,
  so the branches' bounds combine as ``1 / (1/b_1 + ... + 1/b_k - (k - 1))``.
  The optimizer splits the allowed error between the branches where it saves
  the most cost. This bound assumes that no branch returns the same row twice.
- A column-wise ``concat`` (``axis=1``) is an operator the optimizer knows
  nothing about.

Early Exit
----------

With an ``EarlyExitLM`` as ``lm`` and an ``EarlyExitProxy`` as ``helper_lm``
(see :doc:`early_exit`), the proxy of each filter and join is an early exit
from the main LM:

.. code-block:: python

    from lotus.models import EarlyExitLM, EarlyExitProxy

    lm = EarlyExitLM(model="Qwen/Qwen3-8B", api_base="http://127.0.0.1:8000")
    lotus.settings.configure(lm=lm, helper_lm=EarlyExitProxy(lm))

    optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9)
    optimized = pipeline.optimize([optimizer], train_data=sample_df)

- Calibration runs one full forward per sample row and filter, and per sampled
  pair and join. It gives the model's answer and trains one exit head per
  candidate layer.
- Every candidate layer is a separate proxy in the search, so each filter and
  join gets its own exit layer and thresholds.
- A join's head is scored on each sampled pair by a head that trained on no
  pair with the same left row or the same right row, because the join will run
  on rows the sample does not hold and a head does better on pairs of rows it
  has seen. A table given as a DataFrame in the pipeline (``sem_join(df, ...)``)
  is the table the join runs on, so its rows are not held out. The bound
  itself still counts the sampled pairs as independent.
- With ``rm`` and ``vs`` set, a join can use either proxy: an exit layer on
  every pair, or the embeddings, with the full model on the pairs they leave
  open. Embeddings cost per row and an exit per pair; the search takes the
  cheaper of the two for the join's place in the plan.
- With ``cost_metric="seconds"`` an exit costs the time to reach its layer,
  plus the time to finish the model for the share of rows that continue. With a
  declared cost ``c`` per call, a row that stops after ``L`` of ``N`` layers
  costs ``c * L / N`` and a row that continues costs ``c``.
- The reference answer of a filter or join is the model's choice between its
  two answer tokens; every row or pair is decided that way, including those of
  an operator that the plan leaves on the full model.

The Report
----------

``optimizer.report`` describes the chosen plan: the operators in execution
order and, for each, its cost per input row, its selectivity (the share of
input rows it keeps), and for a cascade the proxy, the thresholds and the
certified bounds. For a join the cost and the selectivity are per pair of input
rows. The report also gives the execution cost of the plan
(``report.execution_cost``) next to that of the oracle plan
(``report.oracle_plan_cost``), both divided by the rows of the table the
pipeline starts from.

.. code-block:: text

    MOOSE plan (exhaustive): certified precision 0.914, recall 0.921, each with failure probability 0.2
    execution cost per row 0.52 (oracle plan: 3)
    1. sem_filter('The {ticket} concerns billing or payments')  cost=0.19 selectivity=0.400  proxy=helper_lm reject<=0.12 accept>=0.93 precision>=0.957 recall>=0.962
    2. sem_filter('The {ticket} reports a defect, not a feature reque...')  cost=0.22 selectivity=0.660  proxy=helper_lm reject<=0.08 accept>=0.9 precision>=0.955 recall>=0.957
    3. sem_map('Summarize the {ticket} in at most five words')  cost=1 selectivity=1.000

Trying Several Targets
----------------------

Calibration is the only step that calls a model. Save it to solve the same
pipeline for another target without further calls:

.. code-block:: python

    strict = MooseOptimizer(0.95, 0.95, calibration_path="tickets_calibration.json")
    plan_a = pipeline.optimize([strict], train_data=sample_df)

    loose = MooseOptimizer(0.8, 0.8, calibration_path="tickets_calibration.json")
    plan_b = pipeline.optimize([loose])

How Thresholds Are Applied
--------------------------

A filter with a cascade gets ``cascade_args`` with ``calibrate_proxy_scores=False``, so
the helper's raw probability is compared with the thresholds: a row is
accepted at ``score >= filter_pos_cascade_threshold``, rejected at
``score <= filter_neg_cascade_threshold`` and sent to the main LM otherwise.
The default quantile calibration ranks scores within a batch, which would make
thresholds learned on the sample meaningless on another table.

A join with a cascade gets ``cascade_args`` with ``join_cascade_strategy="search_filter"``
and the two join thresholds, applied to the embedding similarity of each pair
in the same way.
