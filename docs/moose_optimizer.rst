Multi-Operator Optimization with MOOSE
======================================

``MooseOptimizer`` tunes a whole LazyFrame pipeline for one accuracy target.
It profiles every operator on a sample, then chooses

- the order of the operators,
- for each ``sem_filter``, whether to use a cascade and with which proxy (the
  helper LM, or an early exit from the main LM and at which layer), and
- the two cascade thresholds of each such filter,

so that the pipeline is as cheap as possible while its result keeps a
precision and a recall target relative to running every operator with the
main LM.

A cascade tuned one operator at a time has to give each operator the full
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

Let the reference result be what the pipeline returns when the main LM
answers every row. With probability at least ``1 - failure_probability``, at
least ``precision_target`` of the rows the optimized pipeline returns are in
the reference result; and, separately with the same probability, it returns at
least ``recall_target`` of the reference result.

- Thresholds are certified with Clopper-Pearson bounds on the sample, corrected
  for the number of thresholds and proxies tried.
- ``failure_probability`` is split evenly over the tuned operators.
- The bounds of consecutive operators multiply. This assumes that an operator
  run with the main LM does not amplify the errors of its input.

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
     - Per target, split evenly over the tuned operators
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
     - Profile on a uniform subsample of ``train_data``
   * - ``table_sizes``
     - ``None``
     - Rows at execution, if different from ``train_data``
   * - ``assume_whole_table_preserves_accuracy``
     - ``False``
     - Tune filters that run before a top-K, ``head`` or dedup
   * - ``profile_path``
     - ``None``
     - Save the profile, or reuse a saved one
   * - ``max_threshold_levels``, ``budget_buckets``, ``max_states``
     - ``64``, ``96``, ``2_000_000``
     - Solver settings

Cost
----

``cost_metric`` says what one call of an operator costs.

- ``"seconds"``: wall time, measured while profiling.
- ``"dollars"``: the price of the tokens used. Raises for a model without a
  price, such as a locally served one.
- A mapping such as ``{"lm": 1.0, "helper_lm": 0.1, "rm": 0.001}``: the cost of
  one call to each model, in any unit.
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

Only ``sem_filter`` has thresholds to tune. Other operators run as written;
the optimizer only decides where they go.

- Two operators keep their order when one reads a column the other writes or
  removes.
- ``sem_map``, ``sem_extract``, the judges and column selections treat each row
  on its own and move freely within those column dependencies. A map that no
  filter depends on is moved after the filters, where it runs on fewer rows.
- ``sem_search``, ``sem_topk``, ``sem_dedup``, ``head``, ``tail``,
  ``nlargest``, ``nsmallest`` and ``drop_duplicates`` depend on which rows are
  present. A filter never crosses them; a map does.
- A pandas ``filter`` is exact and free. Its function is not inspected, so it
  only moves across semantic filters.
- Nothing moves across any other pandas method, or across ``sem_agg``.

Filters that run before a top-K, ``head`` or dedup stay on the main LM by
default: if the input of a top-K misses some rows, the missing rows may be
exactly the top K. ``assume_whole_table_preserves_accuracy=True`` tunes them
anyway. Filters that run before an operator the optimizer knows nothing about
always stay on the main LM.

Early Exit
----------

With an ``EarlyExitLM`` as ``lm`` and an ``EarlyExitProxy`` as ``helper_lm``
(see :doc:`early_exit`), the proxy of each filter is an early exit from the
main model:

.. code-block:: python

    from lotus.models import EarlyExitLM, EarlyExitProxy

    lm = EarlyExitLM(model="Qwen/Qwen3-8B", api_base="http://127.0.0.1:8000")
    lotus.settings.configure(lm=lm, helper_lm=EarlyExitProxy(lm))

    optimizer = MooseOptimizer(precision_target=0.9, recall_target=0.9)
    optimized = pipeline.optimize([optimizer], train_data=sample_df)

- Profiling runs one full forward per sample row and filter. It gives the
  model's answer and trains one exit head per candidate layer.
- Every candidate layer is a separate proxy in the search, so each filter gets
  its own exit layer and thresholds.
- With ``cost_metric="seconds"`` a point costs the time to reach its layer,
  plus the time to finish the model for the share of rows that continue. With a
  declared cost ``c`` per call, a row that stops after ``L`` of ``N`` layers
  costs ``c * L / N`` and a row that continues costs ``c``.
- The reference answer of a filter is the model's choice between its two
  answer tokens; every row is decided that way, including the rows of a filter
  that the plan leaves on the full model.

The Report
----------

``optimizer.report`` describes the chosen plan: the operators in execution
order and, for each, its cost per input row, the share of rows it keeps, and
for a cascade the proxy, the thresholds and the certified bounds. It also
gives the expected cost per source row next to that of the written plan on the
main LM.

.. code-block:: text

    MOOSE plan (exhaustive): certified precision 0.914, recall 0.921, each with failure probability 0.2
    expected cost per row 0.52 (oracle plan as written: 3)
    1. sem_filter('The {ticket} concerns billing or payments')  cost=0.19 keep=0.4  proxy=helper_lm reject<=0.12 accept>=0.93 precision>=0.957 recall>=0.962
    2. sem_filter('The {ticket} reports a defect, not a feature reque...')  cost=0.22 keep=0.66  proxy=helper_lm reject<=0.08 accept>=0.9 precision>=0.955 recall>=0.957
    3. sem_map('Summarize the {ticket} in at most five words')  cost=1 keep=1.000

Trying Several Targets
----------------------

Profiling is the only step that calls a model. Save the profile to tune the
same pipeline for another target without further calls:

.. code-block:: python

    strict = MooseOptimizer(0.95, 0.95, profile_path="tickets_profile.json")
    plan_a = pipeline.optimize([strict], train_data=sample_df)

    loose = MooseOptimizer(0.8, 0.8, profile_path="tickets_profile.json")
    plan_b = pipeline.optimize([loose])

How Thresholds Are Applied
--------------------------

A tuned filter gets ``cascade_args`` with ``calibrate_proxy_scores=False``, so
the helper's raw probability is compared with the thresholds: a row is
accepted at ``score >= filter_pos_cascade_threshold``, rejected at
``score <= filter_neg_cascade_threshold`` and sent to the main LM otherwise.
The default quantile calibration ranks scores within a batch, which would make
thresholds learned on the sample meaningless on another table.
