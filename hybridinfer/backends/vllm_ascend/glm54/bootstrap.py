"""A worker owns platform initialization only; no model runner is created."""


def make_config(model_dir, ordinal, port, mtp=0):
    from vllm.engine.arg_utils import EngineArgs

    if ordinal not in range(8) or not 1024 <= port <= 65530 or mtp not in (0, 7):
        raise ValueError("invalid GLM54 topology or MTP width")
    args = EngineArgs(
        model=model_dir, tensor_parallel_size=8, data_parallel_size=1,
        data_parallel_size_local=1, enable_expert_parallel=True,
        distributed_executor_backend="mp", pipeline_parallel_size=1,
        dtype="bfloat16", quantization="ascend", kv_cache_dtype="fp8",
        language_model_only=True, enforce_eager=True, async_scheduling=False,
        enable_chunked_prefill=True, enable_prefix_caching=False,
        max_model_len=8192, max_num_batched_tokens=2048, max_num_seqs=4,
        gpu_memory_utilization=0.90, seed=42,
        speculative_config=(dict(method="mtp", num_speculative_tokens=mtp,
                                 enforce_eager=True, quantization="ascend") if mtp else None))
    cfg = args.create_engine_config()
    pc = cfg.parallel_config
    dp = 0
    pc.data_parallel_rank = pc.data_parallel_rank_local = pc.data_parallel_index = dp
    pc.data_parallel_master_ip = "127.0.0.1"
    pc.data_parallel_master_port = port
    pc._data_parallel_master_port_list = []
    pc._coord_store_port = 0
    if (pc.tensor_parallel_size, pc.data_parallel_size, pc.world_size_across_dp,
            pc.enable_expert_parallel) != (8, 1, 8, True):
        raise RuntimeError("GLM54 requires TP8 DP1 EP8")
    if cfg.model_config.architecture != "GlmLoopForConditionalGeneration":
        raise ValueError(f"unexpected architecture {cfg.model_config.architecture}")
    return cfg


def start_platform(cfg, ordinal, port):
    import torch.distributed as dist
    from vllm.config import set_current_vllm_config
    from vllm.distributed import get_dp_group, get_tp_group, get_ep_group
    from vllm.v1.worker.workspace import init_workspace_manager
    from vllm_ascend.worker.worker import NPUWorker, register_ascend_fla_customop
    from vllm_ascend.ascend_forward_context import set_mc2_mask, set_mc2_tokens_capacity
    from vllm_ascend.ops.rotary_embedding import set_cos_and_sin

    tp = ordinal
    with set_current_vllm_config(cfg):
        # _init_device adjusts both the local device and TP-local HCCL rank for DP.
        # Public init_device would also construct an NPUModelRunner.
        worker = NPUWorker(vllm_config=cfg, rank=tp, local_rank=tp,
                           distributed_init_method=f"tcp://127.0.0.1:{port}",
                           is_driver_worker=tp == 0)
        worker.device = device = worker._init_device()
        if getattr(worker, "model_runner", None) is not None:
            raise RuntimeError("unexpected runner in direct path")
        topology = (dist.get_rank(), device.index, get_tp_group().world_size,
                    get_dp_group().world_size, get_ep_group().world_size)
        if topology != (ordinal, ordinal, 8, 1, 8):
            raise RuntimeError(f"rank mapping mismatch {topology}")
        register_ascend_fla_customop()
        init_workspace_manager(device, 1, 2 if cfg.speculative_config else 1)
        width = 1 + cfg.num_spec_tokens_for_verification
        set_cos_and_sin(cfg, 4, width, cfg.model_config.dtype, device)
        set_mc2_tokens_capacity(cfg, 4, width)
        set_mc2_mask(cfg, device)
    return worker
