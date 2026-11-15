import logging
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from megatron.core import mpu, tensor_parallel
from megatron.core.config import set_experimental_flag
from megatron.core.num_microbatches_calculator import init_num_microbatches_calculator
from megatron.training.global_vars import _build_tokenizer, set_args
from transformers.utils import HF_MODULES_CACHE

logger = logging.getLogger(__name__)


def _set_random_seed(
    seed_: int,
    data_parallel_random_init: bool = False,
    te_rng_tracker: bool = False,
    inference_rng_tracker: bool = False,
    use_cudagraphable_rng: bool = False,
):
    """Set random seed for reproducability."""
    # Ensure that different pipeline MP stages get different seeds.
    seed = seed_ + (100 * mpu.get_pipeline_model_parallel_rank())
    # Ensure different data parallel ranks get different seeds
    if data_parallel_random_init:
        seed = seed + (10 * mpu.get_data_parallel_rank(with_context_parallel=False))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tensor_parallel.model_parallel_cuda_manual_seed(seed, te_rng_tracker, inference_rng_tracker, use_cudagraphable_rng)


def _initialize_distributed(args, get_embedding_ranks=None, get_position_embedding_ranks=None):
    """Initialize torch.distributed and core model parallel."""
    # Set the tensor model-parallel, pipeline model-parallel, and
    # data-parallel communicators.
    mpu.initialize_model_parallel(
        args.tensor_model_parallel_size,
        args.pipeline_model_parallel_size,
        args.virtual_pipeline_model_parallel_size,
        pipeline_model_parallel_comm_backend=args.pipeline_model_parallel_comm_backend,
        context_parallel_size=args.context_parallel_size,
        hierarchical_context_parallel_sizes=args.hierarchical_context_parallel_sizes,
        expert_model_parallel_size=args.expert_model_parallel_size,
        num_distributed_optimizer_instances=args.num_distributed_optimizer_instances,
        expert_tensor_parallel_size=args.expert_tensor_parallel_size,
        distributed_timeout_minutes=args.distributed_timeout_minutes,
        nccl_communicator_config_path=args.nccl_communicator_config_path,
        order="tp-cp-ep-dp-pp" if not args.use_tp_pp_dp_mapping else "tp-cp-ep-pp-dp",
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        create_gloo_process_groups=args.enable_gloo_process_groups,
    )


def _setup_sm120_mxfp8(args):
    """Run TE's MXFP8 recipe on SM12x. Must happen before any TE module or TransformerConfig is built."""
    if args.fp8_param_gather:
        raise ValueError(
            "--fp8-param-gather is not supported with --fp8-recipe mxfp8 on SM12x GPUs: the SM120 GEMM "
            "patch and slime's MXFP8 weight sync are only verified with BF16 model parameters."
        )
    from .sm120_mxfp8 import apply_sm120_mxfp8_patch

    apply_sm120_mxfp8_patch()
    logger.info("Applied the SM120 MXFP8 patch to Transformer Engine")

    # TE keeps each quantized weight (row- and column-wise MXFP8 copies, about the size of the BF16
    # weight) across steps, although the first micro batch of every forward/backward re-quantizes it.
    # When the trainer is offloaded between steps that cache is offloaded, pinned and restored for
    # nothing, and holding it for all layers at once raises the training peak. Without it TE quantizes
    # the weight on every call, so under full recompute only the layer being computed holds a copy; the
    # extra quantization overlaps with communication. Measured on an 8-layer Qwen3.5-35B-A3B
    # (4 GPUs, TP2/EP4): step 67.9 -> 58.2 s, training peak -3.8 GiB, actor_train unchanged.
    # offload_train is a slime argument; Megatron-only callers (e.g. test harnesses) do not set it.
    if getattr(args, "offload_train", False):
        args.disable_parameter_transpose_cache = True
        logger.info("Disabled TE's quantized weight cache: the trainer is offloaded between steps")


def _patch_grouped_linear_empty_extra_state():
    """TE saves an empty extra state for stateless recipes such as MXFP8, but Megatron's
    TEGroupedLinear._split_extra_state still decodes and indexes it when saving a checkpoint.
    Hand the empty state to every GEMM instead."""
    from megatron.core.extensions.transformer_engine import TEGroupedLinear

    split_extra_state = TEGroupedLinear._split_extra_state

    def _split_extra_state(self, state):
        if isinstance(state, torch.Tensor) and state.numel() == 0:
            return [state] * self.num_gemms
        return split_extra_state(self, state)

    TEGroupedLinear._split_extra_state = _split_extra_state


def init(args):
    set_args(args)
    if args.enable_experimental:
        logger.info("Enable megatron experimental")
        set_experimental_flag(True)

    # TE disables MXFP8 on SM12x; the patch has to be in place before any TE module is built.
    if args.fp8 and args.fp8_recipe == "mxfp8" and torch.cuda.get_device_capability() >= (12, 0):
        _setup_sm120_mxfp8(args)
    if args.fp8 and args.fp8_recipe == "mxfp8":
        _patch_grouped_linear_empty_extra_state()

    # Pytorch distributed.
    _initialize_distributed(args)

    # Random seeds for reproducibility.
    if args.rank == 0:
        logger.info(f"> setting random seeds to {args.seed} ...")
    _set_random_seed(
        args.seed,
        args.data_parallel_random_init,
        args.te_rng_tracker,
        args.inference_rng_tracker,
    )
    # HF copies remote tokenizer code into a shared cache before importing it.
    # Protect both operations so another rank cannot import a partial file.
    tokenizer_lock = nullcontext()
    if args.tokenizer_type == "HuggingFaceTokenizer":
        Path(HF_MODULES_CACHE).mkdir(parents=True, exist_ok=True)
        tokenizer_lock = FileLock(str(Path(HF_MODULES_CACHE) / "slime-tokenizer.lock"))
    with tokenizer_lock:
        _build_tokenizer(args)
    # We won't use this. initialize to pass some validation in megatron.
    init_num_microbatches_calculator(
        args.rank,
        args.rampup_batch_size,
        args.global_batch_size,
        args.micro_batch_size,
        args.data_parallel_size,
        args.decrease_batch_size_if_needed,
    )

    if args.deterministic_mode:
        if args.rank == 0:
            logger.info("> running in deterministic mode")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)

    if args.tp_comm_overlap:
        from megatron.training.initialize import _initialize_tp_communicators

        _initialize_tp_communicators()

    if getattr(args, "custom_megatron_init_path", None):
        from slime.utils.misc import load_function

        custom_init = load_function(args.custom_megatron_init_path)
        custom_init(args)


# TODO shall we use a simpler method to determine which rank to init wandb?
def is_megatron_main_rank():
    return (
        mpu.get_data_parallel_rank(with_context_parallel=True) == 0
        and mpu.get_tensor_model_parallel_rank() == 0
        and mpu.get_pipeline_model_parallel_rank() == mpu.get_pipeline_model_parallel_world_size() - 1
    )
