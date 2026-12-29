"""GLM-5.4 B1 execution. TP ranks share one stream of accepted tokens per DP."""
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist

from .bootstrap import make_config, start_platform
from .kv import bind_cache


class DirectRank:
    @torch.inference_mode()
    def __init__(self, config):
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.model_loader import get_model

        self.rank = int(config["ordinal"])
        self.dp = 0
        self.closed = False
        self.steps = 0
        port = int(config["port"])
        self.mtp = int(config.get("mtp", 0))
        self.cfg = cfg = make_config(config["model_dir"], self.rank, port, self.mtp)
        self.worker = start_platform(cfg, self.rank, port)
        self.device = self.worker.device
        print("GLM54_PLATFORM", self.rank, self.device, flush=True)
        with set_current_vllm_config(cfg):
            self.model = get_model(vllm_config=cfg).eval()
            print("GLM54_LOADED", self.rank, type(self.model).__name__, flush=True)
            self.draft = None
            if self.mtp:
                from .mtp import load_draft
                self.draft = load_draft(cfg, self.model, self.device)
            self.cache, self.groups, self.pages = bind_cache(
                cfg, self.device, int(config.get("kv_bytes", 12 << 30)), self.draft)
        print("GLM54_BOUND", self.rank, self.cache.num_blocks, self.pages.groups, flush=True)

    def health(self):
        return not self.closed and dist.is_initialized()

    def close(self):
        self.closed = True

    def forward(self, ids, start, owner, *, prefill=False, hidden=None,
                draft_index=0, verify=False, last_only=True):
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
        from vllm_ascend.ops.rotary_embedding import update_cos_sin
        from vllm_ascend.worker.v2.attn_utils import build_attn_metadata, build_attn_state


        drafting = hidden is not None
        cfg = self.draft.speculator.attn_vllm_config if drafting else self.cfg
        module = self.draft.model if drafting else self.model
        groups = self.draft.groups if drafting else self.groups
        n = len(ids)
        end = start + n
        pos = torch.arange(start, end, dtype=torch.long, device=self.device)
        slots = self.pages.slots(pos, start, n)
        lens = np.array([end], np.int32)
        query = torch.tensor([0, n], dtype=torch.int32)
        scheduled = np.array([n], np.int32)
        valid = np.ones(1, np.int32) if verify else scheduled
        with set_current_vllm_config(cfg):
            if not (verify and getattr(self, "static_target", False)):
                update_cos_sin(pos)
            state = build_attn_state(cfg, lens, 1, scheduled, valid, self.cache)
            meta = build_attn_metadata(
                attn_groups=groups, kv_cache_config=self.cache, parallel_config=cfg.parallel_config,
                num_reqs=1, num_actual_reqs=1, num_tokens=n, num_actual_tokens=n, num_input_tokens=n,
                query_start_loc_cpu=query, query_start_loc_gpu=query.to(self.device),
                max_query_len=n, seq_lens=torch.from_numpy(lens).to(self.device), seq_lens_np=lens,
                max_seq_len=self.pages.capacity, positions=pos, attn_state=state,
                num_computed_tokens_cpu=torch.tensor([start], dtype=torch.int32),
                is_prefilling=torch.tensor([prefill], dtype=torch.bool),
                block_tables=self.pages.tables, slot_mappings=slots, causal=True)
            mapping = build_slot_mappings_by_layer(slots, self.cache)
            route = nullcontext()
            if drafting:
                from vllm_ascend.ascend_forward_context import mrv2_draft_routing_context
                route = mrv2_draft_routing_context(self.draft.cfg)
            with route, set_forward_context(
                    meta, self.cfg, num_tokens=n,
                    slot_mapping=mapping, skip_compiled=True, query_start_loc_cpu=query):
                kw = dict(input_ids=ids, positions=pos, inputs_embeds=None, intermediate_tensors=None)
                if drafting:
                    kw.update(hidden_states=hidden, spec_step_idx=draft_index)
                result = self.verify_target(**kw) if verify else module(**kw)
                h = result[0] if isinstance(result, tuple) else result
                projected = h[-1:] if last_only else h
                logits = (module.compute_logits(projected, spec_step_idx=draft_index)
                          if drafting else module.compute_logits(projected))
                self.steps += 1
                if logits is None:
                    raise RuntimeError("GLM requires TP logits on each rank")
                feedback = result[1] if drafting and isinstance(result, tuple) else h
                return feedback, logits.argmax(-1)

    def verify_target(self, **kw):
        return self.model(**kw)

    def greedy(self, prompt, limit, owner):
        for start in range(0, len(prompt), 2048):
            part = prompt[start:start+2048]
            _, token = self.forward(part, start, owner, prefill=True)
            self.pages.commit(start, len(part))
        out = [token]
        for _ in range(limit-1):
            start = self.pages.committed
            _, token = self.forward(token, start, owner)
            self.pages.commit(start, 1)
            out.append(token)
        return torch.cat(out)

    @torch.inference_mode()
    def infer(self, request):
        ids, limit = request["token_ids"], request["max_new_tokens"]
        owner = request.get("dp", 0)
        if not self.health() or owner != 0 or not ids or type(limit) is not int or limit < 1:
            raise ValueError("invalid GLM request or closed worker")
        if not request.get("ignore_eos", False):
            raise ValueError("offline fixed-output replay requires ignore_eos=True")
        if any(type(i) is not int or not 0 <= i < self.cfg.model_config.get_vocab_size() for i in ids):
            raise ValueError("invalid input token")
        reserved = len(ids) + limit + self.mtp
        prompt = torch.tensor(ids, dtype=torch.long, device=self.device)
        with self.pages.reserve(reserved):
            if self.mtp:
                from .mtp import generate
                out = generate(self, prompt, limit, owner)
            else:
                out = self.greedy(prompt, limit, owner)
            return dict(topology="tp8-dp1-ep8", token_ids=out.tolist(), dp=owner, rank=self.rank, forwards=self.steps,
                        rounds=getattr(self, 'rounds', []))
