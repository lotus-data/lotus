from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

import lotus
from lotus.cache import operator_cache
from lotus.early_exit.filter import early_exit_filter
from lotus.templates import task_instructions
from lotus.types import (
    CascadeArgs,
    LMOutput,
    LogprobsForFilterCascade,
    ProxyModel,
    ReasoningStrategy,
    SemanticFilterOutput,
)
from lotus.utils import show_safe_mode

from .cascade_utils import calibrate_llm_logprobs, importance_sampling, learn_cascade_thresholds
from .postprocessors import filter_postprocess


def sem_filter(
    docs: list[dict[str, Any]],
    model: lotus.models.LM,
    user_instruction: str,
    default: bool = True,
    examples_multimodal_data: list[dict[str, Any]] | None = None,
    examples_answers: list[bool] | None = None,
    cot_reasoning: list[str] | None = None,
    strategy: ReasoningStrategy | None = None,
    logprobs: bool = False,
    safe_mode: bool = False,
    show_progress_bar: bool = True,
    progress_bar_desc: str = "Filtering",
    additional_cot_instructions: str = "",
    system_prompt: str | None = None,
    output_tokens: tuple[str, str] = ("True", "False"),
    **model_kwargs: Any,
) -> SemanticFilterOutput:
    """
    Filters a list of documents based on a natural language instruction using a language model.

    This function applies a natural language filter condition to each document in the
    input list, returning boolean values indicating whether each document passes the filter.
    It supports few-shot learning through examples and various reasoning strategies.

    Args:
        docs (list[dict[str, Any]]): The list of documents to filter. Each document
            should be a dictionary containing multimodal information (text, images, etc.).
        model (lotus.models.LM): The language model instance to use for filtering.
            Must be properly configured with appropriate API keys and settings.
        user_instruction (str): The natural language instruction that defines the
            filter condition. Should describe what criteria documents must meet.
        default (bool, optional): The default value to use when the model output
            cannot be parsed as a boolean. Defaults to True.
        examples_multimodal_data (list[dict[str, Any]] | None, optional): Example
            documents for few-shot learning. Each example should have the same
            structure as the input docs. Defaults to None.
        examples_answers (list[bool] | None, optional): Expected boolean outputs for
            the example documents. Should have the same length as examples_multimodal_data.
            Defaults to None.
        cot_reasoning (list[str] | None, optional): Chain-of-thought reasoning
            for the example documents. Used when strategy includes COT reasoning.
            Defaults to None.
        strategy (ReasoningStrategy | None, optional): The reasoning strategy to use.
            Can be None, COT, or ZS_COT. Defaults to None.
        logprobs (bool, optional): Whether to return log probabilities for the
            model outputs. Useful for confidence estimation. Defaults to False.
        safe_mode (bool, optional): Whether to enable safe mode with cost estimation.
            Defaults to False.
        show_progress_bar (bool, optional): Whether to show a progress bar during
            processing. Defaults to True.
        progress_bar_desc (str, optional): Description for the progress bar.
            Defaults to "Filtering".
        additional_cot_instructions (str, optional): Additional instructions for
            chain-of-thought reasoning. Defaults to "".
        system_prompt (str | None, optional): Optional system prompt to use
            instead of the default filter instruction. Defaults to None.

    Returns:
        SemanticFilterOutput: An object containing the boolean filter outputs, raw
            outputs, explanations (if applicable), and log probabilities (if requested).

    Raises:
        ValueError: If the model is not properly configured or if there are
            issues with the input parameters.

    Example:
        >>> docs = [{"text": "Positive review"}, {"text": "Negative review"}]
        >>> model = LM(model="gpt-4o")
        >>> result = sem_filter(docs, model, "Is this a positive sentiment?")
        >>> print(result.outputs)  # [True, False]
    """
    inputs = []
    for doc in docs:
        prompt = lotus.templates.task_instructions.filter_formatter(
            model,
            doc,
            user_instruction,
            examples_multimodal_data,
            examples_answers,
            cot_reasoning,
            strategy,
            reasoning_instructions=additional_cot_instructions,
            system_prompt=system_prompt,
            output_tokens=output_tokens,
        )
        lotus.logger.debug(f"input to model: {prompt}")
        inputs.append(prompt)
    kwargs: dict[str, Any] = {"logprobs": logprobs}

    if safe_mode:
        estimated_total_calls = len(docs)
        estimated_total_cost = sum(model.count_tokens(input) for input in inputs)
        show_safe_mode(estimated_total_cost, estimated_total_calls)

    lm_output: LMOutput = model(
        inputs, show_progress_bar=show_progress_bar, progress_bar_desc=progress_bar_desc, **kwargs, **model_kwargs
    )

    postprocess_output = filter_postprocess(lm_output.outputs, model, default, output_tokens=output_tokens)
    lotus.logger.debug(f"outputs: {postprocess_output.outputs}")
    lotus.logger.debug(f"raw_outputs: {postprocess_output.raw_outputs}")
    lotus.logger.debug(f"explanations: {postprocess_output.explanations}")

    if safe_mode:
        model.print_total_usage()

    return SemanticFilterOutput(
        raw_outputs=postprocess_output.raw_outputs,
        outputs=postprocess_output.outputs,
        explanations=postprocess_output.explanations,
        logprobs=lm_output.logprobs if logprobs else None,
    )


def learn_filter_cascade_thresholds(
    sample_multimodal_data: list[dict[str, Any]],
    lm: lotus.models.LM,
    formatted_usr_instr: str,
    default: bool,
    cascade_args: CascadeArgs,
    proxy_scores: list[float],
    sample_correction_factors: NDArray[np.float64],
    examples_multimodal_data: list[dict[str, Any]] | None = None,
    examples_answers: list[bool] | None = None,
    cot_reasoning: list[str] | None = None,
    strategy: ReasoningStrategy | None = None,
    additional_cot_instructions: str = "",
    system_prompt: str | None = None,
    output_tokens: tuple[str, str] = ("True", "False"),
    **model_kwargs: Any,
) -> tuple[float, float]:
    """
    Automatically learns optimal cascade thresholds for filter operations.

    This function uses a sample of data to determine the best threshold values
    for cascade filtering, which combines a fast proxy model with a more accurate
    but slower language model. It searches across different threshold combinations
    to find the one that gives the best accuracy.

    Args:
        sample_multimodal_data (list[dict[str, Any]]): Sample documents to use
            for threshold learning. Should be representative of the full dataset.
        lm (lotus.models.LM): The language model to use as the oracle for
            determining ground truth labels.
        formatted_usr_instr (str): The formatted user instruction for filtering.
        default (bool): The default value to use when parsing fails.
        cascade_args (CascadeArgs): Configuration arguments for the cascade
            including recall target, precision target, sampling percentage, etc.
        proxy_scores (list[float]): Scores from the proxy model for each sample.
            Should have the same length as sample_multimodal_data.
        sample_correction_factors (NDArray[np.float64]): Correction factors for
            importance sampling. Should have the same length as sample_multimodal_data.
        examples_multimodal_data (list[dict[str, Any]] | None, optional): Example
            documents for few-shot learning. Defaults to None.
        examples_answers (list[bool] | None, optional): Expected boolean outputs
            for the example documents. Defaults to None.
        cot_reasoning (list[str] | None, optional): Chain-of-thought reasoning
            for the example documents. Defaults to None.
        strategy (ReasoningStrategy | None, optional): The reasoning strategy to use.
            Defaults to None.
        additional_cot_instructions (str, optional): Additional instructions for
            chain-of-thought reasoning. Defaults to "".

    Returns:
        tuple[float, float]: A tuple containing the learned low and high thresholds
            for the cascade filter.

    Raises:
        Exception: If there's an error during the threshold learning process.

    Example:
        >>> sample_data = [{"text": "doc1"}, {"text": "doc2"}]
        >>> proxy_scores = [0.8, 0.3]
        >>> thresholds = learn_filter_cascade_thresholds(
        ...     sample_data, model, "Is positive?", True, cascade_args,
        ...     proxy_scores, correction_factors
        ... )
        >>> print(thresholds)  # (0.3, 0.8)
    """

    try:
        large_outputs = sem_filter(
            sample_multimodal_data,
            lm,
            formatted_usr_instr,
            default=default,
            examples_multimodal_data=examples_multimodal_data,
            examples_answers=examples_answers,
            cot_reasoning=cot_reasoning,
            strategy=strategy,
            safe_mode=False,
            progress_bar_desc="Running oracle for threshold learning",
            additional_cot_instructions=additional_cot_instructions,
            system_prompt=system_prompt,
            output_tokens=output_tokens,
            **model_kwargs,
        ).outputs

        best_combination, _ = learn_cascade_thresholds(
            proxy_scores=proxy_scores,
            oracle_outputs=large_outputs,
            sample_correction_factors=sample_correction_factors,
            cascade_args=cascade_args,
        )

        lotus.logger.info(f"Learned cascade thresholds: {best_combination}")
        return best_combination

    except Exception as e:
        lotus.logger.error(f"Error while learning filter cascade thresholds: {e}")
        raise e


@pd.api.extensions.register_dataframe_accessor("sem_filter")
class SemFilterDataframe:
    """
    Apply semantic filtering over a DataFrame.

    This method performs semantic filtering on the DataFrame content using
    a natural language instruction. It can process specific columns identified
    in the instruction and supports few-shot learning through examples.

    Args:
        user_instruction (str): The natural language instruction that defines
            the filter condition. Should describe what criteria rows must meet.
        return_raw_outputs (bool, optional): Whether to include raw model
            outputs in the output DataFrame. Useful for debugging.
            Defaults to False.
        return_explanations (bool, optional): Whether to include explanations
            in the output DataFrame. Useful for debugging and understanding
            model reasoning, when using chain-of-thought. Defaults to False.
        return_all (bool, optional): Whether to return all rows (including
            filtered out ones) or only the rows that pass the filter.
            Defaults to False.
        default (bool, optional): The default value to use when the model
            output cannot be parsed as a boolean. Defaults to True.
        suffix (str, optional): The suffix for the output column names.
            Defaults to "_filter".
        examples (pd.DataFrame | None, optional): Example DataFrame for
            few-shot learning. Should have the same column structure as the
            input DataFrame plus an "Answer" column. Defaults to None.
        helper_examples (pd.DataFrame | None, optional): Additional helper
            examples for cascade filtering. Defaults to None.
        strategy (ReasoningStrategy | None, optional): The reasoning strategy
            to use. Can be None, COT, or ZS_COT. Defaults to None.
        cascade_args (CascadeArgs | None, optional): Configuration for cascade
            filtering. Includes parameters like recall_target, precision_target,
            sampling_percentage, and failure_probability. Defaults to None.
        return_stats (bool, optional): Whether to return filtering statistics
            along with the filtered DataFrame. Defaults to False.
        safe_mode (bool, optional): Whether to enable safe mode with cost
            estimation. Defaults to False.
        progress_bar_desc (str, optional): Description for the progress bar.
            Defaults to "Filtering".
        additional_cot_instructions (str, optional): Additional instructions
            for chain-of-thought reasoning. Defaults to "".
        system_prompt (str | None, optional): Optional system prompt to use
            instead of the default filter instruction. Defaults to None.

    Returns:
        pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]: A DataFrame
            containing the original data plus the filter results, or a tuple
            containing the DataFrame and statistics if return_stats is True.

    Raises:
        ValueError: If the language model is not configured, if specified
            columns don't exist in the DataFrame, or if the examples DataFrame
            doesn't have the required "Answer" column.

    Example:
        >>> import pandas as pd
        >>> import lotus
        >>> from lotus.models import LM
        >>> lotus.settings.configure(lm=LM(model="gpt-4o-mini"))

        >>> df = pd.DataFrame({
                'text': ['Great product!', 'Terrible service'],
                'rating': [5, 1]
            })

        # Example 1: simple filtering
        >>> df.sem_filter("The review {text} and {rating} reflect's a positive sentiment ")
        Filtering: 100%|██████████████████████████████████████████████████████████████████ 2/2 LM calls [00:00<00:00,  2.06it/s]
                    text  rating
        0  Great product!      5

        # Example 2: with zero-shot chain-of-thought (ZS-COT) reasoning
        >>> from lotus.types import ReasoningStrategy
        >>> df.sem_filter("The review {text} and {rating} reflect's a positive sentiment ", strategy=ReasoningStrategy.ZS_COT, return_explanations=True, return_all=True)
        Filtering: 100%|██████████████████████████████████████████████████████████████████ 4/4 LM calls [00:01<00:00,  3.66it/s]
                                                        Text  filter_label explanation_filter
        0             I had two apples, then I gave away one          True
        1                         My friend gave me an apple          True
        2                      I gave away both of my apples         False
        3  I gave away my apple, then a friend gave me hi...         False

    """

    def __init__(self, pandas_obj: Any):
        """
        Initialize the semantic filtering accessor.

        Args:
            pandas_obj (Any): The pandas DataFrame object to attach the accessor to.
        """
        self._validate(pandas_obj)
        self._obj = pandas_obj

    @staticmethod
    def _validate(obj: Any) -> None:
        """
        Validate that the object is a pandas DataFrame.

        Args:
            obj (Any): The object to validate.

        Raises:
            AttributeError: If the object is not a pandas DataFrame.
        """
        # verify that the Series has the correct type
        if not isinstance(obj, pd.DataFrame):
            raise AttributeError("Must be a DataFrame")

    @operator_cache
    def __call__(
        self,
        user_instruction: str,
        return_raw_outputs: bool = False,
        return_explanations: bool = False,
        return_all: bool = False,
        default: bool = True,
        suffix: str = "_filter",
        examples: pd.DataFrame | None = None,
        helper_examples: pd.DataFrame | None = None,
        strategy: ReasoningStrategy | None = None,
        cascade_args: CascadeArgs | None = None,
        return_stats: bool = False,
        safe_mode: bool = False,
        progress_bar_desc: str = "Filtering",
        additional_cot_instructions: str = "",
        system_prompt: str | None = None,
        output_tokens: tuple[str, str] = ("True", "False"),
        **model_kwargs: Any,
    ) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
        if lotus.settings.lm is None:
            raise ValueError(
                "The language model must be an instance of LM. Please configure a valid language model using lotus.settings.configure()"
            )

        stats: dict[str, Any] = {}
        lotus.logger.debug(user_instruction)
        main_col_li = lotus.nl_expression.parse_cols(user_instruction)
        lotus.logger.debug(main_col_li)
        helper_strategy = strategy

        # Check that all columns in the main instruction exist.
        for column in main_col_li:
            if column not in self._obj.columns:
                raise ValueError(f"Column {column} not found in DataFrame")

        main_multimodal_data = task_instructions.df2multimodal_info(self._obj, main_col_li)
        lotus.logger.debug(main_multimodal_data)
        formatted_main_usr_instr = lotus.nl_expression.nle2str(user_instruction, main_col_li)

        helper_col_li = main_col_li
        helper_multimodal_data = main_multimodal_data
        helper_instruction = user_instruction
        formatted_helper_usr_instr = formatted_main_usr_instr

        if cascade_args is not None and cascade_args.proxy_model == ProxyModel.HELPER_LM:
            helper_instruction = cascade_args.helper_filter_instruction or user_instruction
            helper_col_li = lotus.nl_expression.parse_cols(helper_instruction)

            # Check that all columns in the helper instruction exist.
            for column in helper_col_li:
                if column not in self._obj.columns:
                    raise ValueError(f"Column {column} not found in DataFrame")

            helper_multimodal_data = task_instructions.df2multimodal_info(self._obj, helper_col_li)
            formatted_helper_usr_instr = lotus.nl_expression.nle2str(helper_instruction, helper_col_li)

        examples_multimodal_data = None
        examples_answers = None
        cot_reasoning = None
        if examples is not None:
            assert "Answer" in examples.columns, "Answer must be a column in examples dataframe"
            examples_multimodal_data = task_instructions.df2multimodal_info(examples, main_col_li)
            examples_answers = examples["Answer"].tolist()

            if strategy == ReasoningStrategy.COT and "Reasoning" in examples.columns:
                cot_reasoning = examples["Reasoning"].tolist()

        pos_cascade_threshold, neg_cascade_threshold = (
            cascade_args.filter_pos_cascade_threshold if cascade_args is not None else None,
            cascade_args.filter_neg_cascade_threshold if cascade_args is not None else None,
        )
        # Few-shot data for helper LM calls, when a helper-LM cascade is active.
        helper_examples_multimodal_data = None
        helper_examples_answers = None
        helper_cot_reasoning = None
        if cascade_args is not None and cascade_args.proxy_model == ProxyModel.HELPER_LM:
            if helper_examples is not None:
                assert "Answer" in helper_examples.columns, "Answer must be a column in examples dataframe"
                helper_examples_multimodal_data = task_instructions.df2multimodal_info(helper_examples, helper_col_li)
                helper_examples_answers = helper_examples["Answer"].tolist()
                if helper_strategy == ReasoningStrategy.COT and "Reasoning" in helper_examples.columns:
                    helper_cot_reasoning = helper_examples["Reasoning"].tolist()

        proxy_model: ProxyModel | None = None
        helper_output: SemanticFilterOutput | None = None
        early_exit = cascade_args is not None and cascade_args.proxy_model == ProxyModel.EARLY_EXIT
        if cascade_args and not early_exit:
            for token_str in output_tokens:
                token_ids = lotus.settings.lm.encode_text(token_str)
                if len(token_ids) != 1:
                    raise ValueError(
                        f"Output token '{token_str}' encodes to {len(token_ids)} tokens with the main LM. "
                        f"Cascade requires each output token to be a single token."
                    )

            proxy_model = cascade_args.proxy_model
            # Get the proxy scores
            if proxy_model == ProxyModel.HELPER_LM:
                if not isinstance(lotus.settings.helper_lm, lotus.models.LM):
                    raise ValueError("Helper LM must be set in settings")

                for token_str in output_tokens:
                    token_ids = lotus.settings.helper_lm.encode_text(token_str)
                    if len(token_ids) != 1:
                        raise ValueError(
                            f"Output token '{token_str}' encodes to {len(token_ids)} tokens with the helper LM. "
                            f"Cascade requires each output token to be a single token."
                        )

                if helper_strategy == ReasoningStrategy.COT or helper_strategy == ReasoningStrategy.ZS_COT:
                    raise ValueError("CoT not supported for helper models in cascades.")

                helper_output = sem_filter(
                    helper_multimodal_data,
                    lotus.settings.helper_lm,
                    formatted_helper_usr_instr,
                    default=default,
                    examples_multimodal_data=helper_examples_multimodal_data,
                    examples_answers=helper_examples_answers,
                    cot_reasoning=helper_cot_reasoning,
                    logprobs=True,
                    strategy=helper_strategy,
                    safe_mode=safe_mode,
                    show_progress_bar=True,
                    progress_bar_desc="Running helper LM",
                    system_prompt=system_prompt,
                    output_tokens=output_tokens,
                    **model_kwargs,
                )
                _, helper_logprobs = helper_output.outputs, helper_output.logprobs
                assert helper_logprobs is not None
                formatted_helper_logprobs: LogprobsForFilterCascade = (
                    lotus.settings.helper_lm.format_logprobs_for_filter_cascade(
                        helper_logprobs, output_tokens=output_tokens
                    )
                )
                proxy_scores = formatted_helper_logprobs.positive_probs
                if cascade_args.calibrate_proxy_scores:
                    proxy_scores = calibrate_llm_logprobs(proxy_scores, cascade_args)
            elif proxy_model == ProxyModel.EMBEDDING_MODEL:
                if not lotus.settings.rm:
                    raise ValueError("RM must be set in settings")

                # TODO: How to handle multiple columns?
                search_df = self._obj.sem_search(
                    main_col_li[0],
                    formatted_main_usr_instr,
                    K=len(self._obj),
                    return_scores=True,
                )
                proxy_scores = search_df["vec_scores_sim_score"].tolist()

            if pos_cascade_threshold is None or neg_cascade_threshold is None:
                if (
                    cascade_args.recall_target is None
                    or cascade_args.precision_target is None
                    or cascade_args.failure_probability is None
                ):
                    raise ValueError(
                        "Recall target, precision target, and confidence need to be specified for learned thresholds."
                    )

                sample_indices, correction_factors = importance_sampling(proxy_scores, cascade_args)
                sample_df = self._obj.loc[sample_indices]
                sample_multimodal_data = task_instructions.df2multimodal_info(sample_df, main_col_li)
                sample_proxy_scores = [proxy_scores[i] for i in sample_indices]
                sample_correction_factors = correction_factors[sample_indices]

                pos_cascade_threshold, neg_cascade_threshold = learn_filter_cascade_thresholds(
                    sample_multimodal_data=sample_multimodal_data,
                    lm=lotus.settings.lm,
                    formatted_usr_instr=formatted_main_usr_instr,
                    default=default,
                    cascade_args=cascade_args,
                    proxy_scores=sample_proxy_scores,
                    sample_correction_factors=sample_correction_factors,
                    examples_multimodal_data=examples_multimodal_data,
                    examples_answers=examples_answers,
                    cot_reasoning=cot_reasoning,
                    strategy=strategy,
                    additional_cot_instructions=additional_cot_instructions,
                    system_prompt=system_prompt,
                    output_tokens=output_tokens,
                    **model_kwargs,
                )
            stats["cascade_args"] = cascade_args.model_copy(deep=True)
            stats["cascade_args"].filter_pos_cascade_threshold = pos_cascade_threshold
            stats["cascade_args"].filter_neg_cascade_threshold = neg_cascade_threshold

        if early_exit:
            assert cascade_args is not None
            # The proxy is the main LM's own first layers: the server stops the rows an exit head
            # is confident about and continues the others from the layer they stopped at.
            prompts = [
                task_instructions.filter_formatter(
                    lotus.settings.lm,
                    doc,
                    formatted_main_usr_instr,
                    examples_multimodal_data,
                    examples_answers,
                    system_prompt=system_prompt,
                    output_tokens=output_tokens,
                )
                for doc in main_multimodal_data
            ]
            exit_outputs, exit_stats = early_exit_filter(prompts, cascade_args, output_tokens, system_prompt, strategy)
            stats.update(exit_stats)
        elif pos_cascade_threshold is not None and neg_cascade_threshold is not None:
            stats["filters_resolved_by_helper_model"] = 0
            stats["filters_resolved_by_large_model"] = 0

            high_conf_idxs = set()
            proxy_outputs = [False] * len(main_multimodal_data)

            # Set proxy_outputs where confidence is high
            for idx_i in range(len(proxy_scores)):
                true_prob = proxy_scores[idx_i]
                if true_prob >= pos_cascade_threshold or true_prob <= neg_cascade_threshold:
                    high_conf_idxs.add(idx_i)
                    proxy_outputs[idx_i] = (
                        True
                        if true_prob >= pos_cascade_threshold
                        else False
                        if true_prob <= neg_cascade_threshold
                        else proxy_outputs[idx_i]
                    )

            lotus.logger.info(f"Num routed to smaller model: {len(high_conf_idxs)}")
            stats["num_routed_to_helper_model"] = len(high_conf_idxs)

            outputs: list[bool] = [False] * len(main_multimodal_data)
            raw_outputs: list[str] = [""] * len(main_multimodal_data)
            explanations: list[str | None] = [None] * len(main_multimodal_data)

            for idx in high_conf_idxs:
                outputs[idx] = proxy_outputs[idx]

            # If using helper LM, get raw outputs and explanations
            if proxy_model == ProxyModel.HELPER_LM:
                assert helper_output is not None
                assert all(isinstance(x, str) for x in helper_output.explanations) or all(
                    x is None for x in helper_output.explanations
                )
                for idx in high_conf_idxs:
                    raw_outputs[idx] = helper_output.raw_outputs[idx]
                    explanations[idx] = helper_output.explanations[idx]

            # Send low confidence samples to large LM if any
            low_conf_idxs = sorted([i for i in range(len(proxy_outputs)) if i not in high_conf_idxs])
            low_conf_multimodal_data = [main_multimodal_data[idx] for idx in low_conf_idxs]
            if low_conf_idxs:
                large_output = sem_filter(
                    low_conf_multimodal_data,
                    lotus.settings.lm,
                    formatted_main_usr_instr,
                    default=default,
                    examples_multimodal_data=examples_multimodal_data,
                    examples_answers=examples_answers,
                    cot_reasoning=cot_reasoning,
                    strategy=strategy,
                    safe_mode=safe_mode,
                    progress_bar_desc="Running predicate evals with oracle LM",
                    additional_cot_instructions=additional_cot_instructions,
                    system_prompt=system_prompt,
                    output_tokens=output_tokens,
                    **model_kwargs,
                )

                for idx, large_idx in enumerate(low_conf_idxs):
                    outputs[large_idx] = large_output.outputs[idx]
                    raw_outputs[large_idx] = large_output.raw_outputs[idx]
                    explanations[large_idx] = large_output.explanations[idx]

            stats["filters_resolved_by_helper_model"] += len(high_conf_idxs)
            stats["filters_resolved_by_large_model"] += len(low_conf_idxs)

        else:
            output = sem_filter(
                main_multimodal_data,
                lotus.settings.lm,
                formatted_main_usr_instr,
                default=default,
                examples_multimodal_data=examples_multimodal_data,
                examples_answers=examples_answers,
                cot_reasoning=cot_reasoning,
                strategy=strategy,
                safe_mode=safe_mode,
                show_progress_bar=True,
                progress_bar_desc=progress_bar_desc,
                additional_cot_instructions=additional_cot_instructions,
                system_prompt=system_prompt,
                output_tokens=output_tokens,
                **model_kwargs,
            )
            outputs = output.outputs
            raw_outputs = output.raw_outputs
            explanations = output.explanations

        if early_exit:
            outputs = exit_outputs
            raw_outputs = [output_tokens[0] if kept else output_tokens[1] for kept in outputs]
            explanations = [None] * len(outputs)

        if not return_all:
            # find indices where output is True
            ids = [i for i, x in enumerate(outputs) if x]
            idx_ids = [self._obj.index[i] for i, x in enumerate(outputs) if x]
            lotus.logger.debug(f"ids: {ids}")
            lotus.logger.debug(f"idx_ids: {idx_ids}")

            [outputs[i] for i in ids]
            filtered_explanations = [explanations[i] for i in ids]
            filtered_raw_outputs = [raw_outputs[i] for i in ids]
            lotus.logger.debug(f"filtered_raw_outputs: {filtered_raw_outputs}")

            new_df = self._obj.iloc[ids]
            new_df.attrs["index_dirs"] = self._obj.attrs.get("index_dirs", None)
        else:

            def get_out_col_name(df, col_name):
                if col_name in df.columns:
                    i = 1
                    while f"{col_name}_{i}" in new_df.columns:
                        i += 1
                    return f"{col_name}_{i}"
                else:
                    return col_name

            new_df = self._obj.copy()
            new_df[get_out_col_name(new_df, suffix)] = outputs
            filtered_explanations = explanations
            filtered_raw_outputs = raw_outputs

        # return rows where output is True
        if return_explanations and return_raw_outputs:
            new_df["explanation" + suffix] = filtered_explanations
            new_df["raw_output" + suffix] = filtered_raw_outputs
        elif return_explanations:
            new_df["explanation" + suffix] = filtered_explanations
        elif return_raw_outputs:
            new_df["raw_output" + suffix] = filtered_raw_outputs

        if return_stats:
            return new_df, stats

        return new_df
