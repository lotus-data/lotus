Early-Exit Cascades
===================

A cascade needs a cheap proxy. ``ProxyModel.HELPER_LM`` uses a second,
smaller model. ``ProxyModel.EARLY_EXIT`` uses the main model itself: a small
head reads the hidden state of an intermediate layer and decides the rows it
is sure about. A row it is not sure about continues through the remaining
layers, so the work done for the proxy is not repeated for the oracle.

Compared with a helper LM this needs one model in memory instead of two, and
an uncertain row costs one forward pass instead of a proxy pass plus an oracle
pass.

Serving the Model
-----------------

Early exit needs access to the model's layers, so the model is served by
LOTUS's own server:

.. code-block:: bash

    pip install 'lotus-ai[early_exit]'
    python -m lotus.early_exit.server --model Qwen/Qwen3-8B --port 8000 --device cuda:0

Options: ``--revision``, ``--host`` (default ``127.0.0.1``), ``--port``,
``--device``, ``--dtype`` (``bfloat16`` on a GPU), ``--batch-size`` and
``--adapter``.

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - ``--adapter``
     - Models
     - Reads
   * - ``qwen3``
     - Qwen3 text models, such as ``Qwen/Qwen3-8B``
     - text
   * - ``llava-next``
     - LLaVA-NeXT, such as ``llava-hf/llama3-llava-next-8b-hf``
     - text and images
   * - ``smolvlm``
     - SmolVLM, such as ``HuggingFaceTB/SmolVLM2-2.2B-Instruct``
     - text and images

Without ``--adapter`` the server picks ``llava-next`` or ``smolvlm`` when the
model id contains that name, and ``qwen3`` otherwise. The image models' own
processors need ``torchvision``, and SmolVLM's also ``num2words``.

With an image model, a filter on an image column works the same way: a row's
images go through the vision tower once, and the exit is in the text decoder.

.. code-block:: python

    from lotus.dtype_extensions import ImageArray

    df = pd.DataFrame({"photo": ImageArray(paths)})
    df.sem_filter("The {photo} shows a damaged parcel", cascade_args=cascade_args)

Using It
--------

.. code-block:: python

    import lotus
    from lotus.models import EarlyExitLM, EarlyExitProxy
    from lotus.types import CascadeArgs, ProxyModel

    lm = EarlyExitLM(model="Qwen/Qwen3-8B", api_base="http://127.0.0.1:8000")
    lotus.settings.configure(lm=lm, helper_lm=EarlyExitProxy(lm))

    cascade_args = CascadeArgs(
        proxy_model=ProxyModel.EARLY_EXIT,
        recall_target=0.9,
        precision_target=0.9,
        sampling_percentage=0.3,
        failure_probability=0.1,
    )
    result, stats = df.sem_filter(
        "The {ticket} reports a defect, not a feature request",
        cascade_args=cascade_args,
        return_stats=True,
    )

``EarlyExitLM`` is an ordinary ``LM`` for every other operator: ``sem_map``,
``sem_agg`` and the rest are answered by greedy generation on the same server.
``EarlyExitProxy`` only holds configuration, and must be built from the model
that is set as ``lm``.

What Is Learned
---------------

On the first call LOTUS draws a uniform sample of the table
(``sampling_percentage``) and learns three things on it:

1. **The head.** One forward pass over the sample gives the model's own answer
   for each row, which is the label, and the hidden states of every candidate
   layer. One small MLP per layer is trained on them. Each row is scored by a
   head that did not train on it, and a layer whose head cannot rank the rows
   (validation AUC below 0.55) is dropped.
2. **The thresholds**, for each remaining layer, with the same procedure as
   other cascades.
3. **The layer**: the one with the lowest estimated time per row, counting the
   layers every row runs plus the rest of the model for the uncertain share.

The sample rows keep the full model's answer; all other rows go through the
cascade. If no layer is cheaper than the full model, every row runs the full
model.

``stats["cascade_args"]`` holds what was learned. Passing it back skips the
learning:

.. code-block:: python

    learned = stats["cascade_args"]
    print(learned.early_exit_layer, learned.early_exit_head)
    print(learned.filter_neg_cascade_threshold, learned.filter_pos_cascade_threshold)

    result = other_df.sem_filter("...", cascade_args=learned)

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Set in ``CascadeArgs``
     - Learned at run time
   * - nothing
     - head, layer and thresholds
   * - ``early_exit_layer`` and ``early_exit_head``
     - thresholds only
   * - layer, head and both thresholds
     - nothing

With LazyFrames, ``CascadeOptimizer`` learns once on ``train_data`` and stores
the result on the node, as it does for other cascades. ``MooseOptimizer`` goes
further: it picks the exit layer and thresholds of every filter and join
jointly, for one target on the whole pipeline (see :doc:`moose_optimizer`).

Joins
-----

``sem_join`` takes the same ``CascadeArgs``. Every pair of rows is one prompt,
and what is learned is learned on a sample of the pairs:

.. code-block:: python

    cascade_args = CascadeArgs(proxy_model=ProxyModel.EARLY_EXIT, recall_target=0.9, precision_target=0.9)
    matches, stats = papers.sem_join(
        reviewers, "The {abstract} is in the area of {expertise}", cascade_args=cascade_args, return_stats=True
    )

With a ``join_cascade_strategy`` and its two thresholds set as well, the
embeddings decide the pairs they are sure of first, and only the rest go
through the early-exit cascade.

Configuring the Proxy
---------------------

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - ``EarlyExitProxy`` field
     - Default
     - Meaning
   * - ``lm``
     - required
     - The ``EarlyExitLM`` to exit from
   * - ``exit_layers``
     - ``None``
     - Candidate layers, each the number of layers run before the exit
   * - ``exit_layer_stride``
     - ``4``
     - Without ``exit_layers``: every multiple of the stride below the depth
   * - ``head``
     - ``HeadConfig()``
     - Head search and training settings
   * - ``head_dir``
     - ``None``
     - Where trained heads are saved (a temporary directory by default)

``lotus.early_exit.HeadConfig`` controls the head: the hidden widths searched
(``layer1``, ``layer2``), the folds, epochs, learning rate, patience, and the
minimum validation AUC.

How the Answer Is Read
----------------------

The model's answer is the comparison of its two answer tokens
(``output_tokens``, by default ``True`` and ``False``) at the position where
the answer starts. LOTUS's default filter prompt asks for the format
``Answer: <answer>``, so the early-exit cascade starts the model's turn with
``Answer:`` and reads the next token. With your own ``system_prompt`` nothing
is added: write it so that the answer is the first token.

Chain-of-thought strategies are not supported: there the answer comes after
the reasoning.
