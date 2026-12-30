"""One active sequence per DP. Physical pages are disjoint across KV groups."""
from ..pages import Group, Pages


def bind_cache(cfg, device, budget, draft=None):
    from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, plan_kv_cache
    from vllm.v1.worker.gpu.attn_utils import bind_kv_caches, init_attn_backend
    import vllm_ascend.worker.v2.attn_utils as attn

    layers = [attn.get_kv_cache_layer_configs(cfg)]
    supported = get_supported_kv_cache_layouts(get_current_attn_backends(cfg))
    layout = resolve_kv_cache_layout(cfg, [[x.name for x in supported]], layers[0].values())
    specs = get_global_kv_cache_groups(cfg, layers)
    cfg.adjust_dcp_kv_cache_interleave_size(specs)
    _, (cache,) = plan_kv_cache(cfg, layers, [budget], specs)
    cache.kv_cache_layout = layout.name
    cfg.cache_config.num_gpu_blocks = cache.num_blocks
    names = draft.names if draft else None
    groups, _, sizes = init_attn_backend(cache, cfg, device, draft_layer_names=names)
    all_groups = list(groups)
    if draft:
        from vllm.config import set_current_vllm_config
        draft_attn_cfg = draft.speculator.attn_vllm_config
        with set_current_vllm_config(draft_attn_cfg):
            draft.groups, _, _ = init_attn_backend(cache, draft_attn_cfg, device,
                                                   active_layer_names=names, kernel_block_sizes=sizes)
        all_groups.extend(draft.groups)
    capacity = cfg.model_config.max_model_len
    layout_groups = [Group(g.block_size, g.block_table_width(cfg, capacity),
                           False, g.sliding_window_reach) for g in cache.kv_cache_groups]
    if len(layout_groups) < 2:
        raise ValueError("GLM54 needs both full and window KV")
    flat = [a for gs in all_groups for a in gs]
    attn.initialize_kernel_block_table_buffers(iter(flat), 4, [g.width for g in layout_groups])
    views = attn.allocate_kv_cache_main(cache, device, layout, sizes)
    bind_kv_caches(views, cfg.compilation_config.static_forward_context, cache, cfg, flat)

    def clear(ids):
        # Null page may be read by padding lanes.
        for name, value in views.items():
            for t in (value if isinstance(value, (list, tuple)) else (value,)):
                if t is not None and t.ndim and t.shape[0] % cache.num_blocks == 0:
                    stride = t.shape[0] // cache.num_blocks
                    for i in ids:
                        t.narrow(0, i*stride, stride).zero_()

    pages=Pages(layout_groups, cache.num_blocks, capacity, device,clear,max_step=capacity)
    def storage_signature():
        def signature(t):
            if t is None:return None
            if isinstance(t,(list,tuple)):return [signature(v) for v in t]
            return (t.untyped_storage().data_ptr(),t.storage_offset(),list(t.shape),list(t.stride()),str(t.dtype))
        return [(str(k),signature(v)) for k,v in sorted(views.items(),key=lambda item:str(item[0]))]
    pages.storage_signature=storage_signature
    return cache, groups, pages
