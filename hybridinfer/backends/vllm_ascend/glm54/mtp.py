"""Greedy verification. Each TP rank records its own predictions."""
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class Draft:
    speculator: object
    cfg: object
    model: object
    names: set
    groups: object = None


def load_draft(cfg, target, device):
    from vllm.distributed.parallel_state import single_pp_stage
    from vllm.v1.worker.workspace import use_workspace_lane
    from vllm_ascend.worker.v2.spec_decode import init_speculator
    from vllm_ascend.worker.v2.utils import torch_cuda_wrapper

    with torch_cuda_wrapper():
        spec = init_speculator(cfg, device)
    with use_workspace_lane(1), single_pp_stage():
        spec.load_model(target)
    if not spec.draft_attn_layer_names or type(spec.model).__name__ != "Glm54MTP":
        raise ValueError(f"unexpected prediction layer: {type(spec.model)}")
    return Draft(spec, spec.draft_vllm_config, spec.model.eval(), spec.draft_attn_layer_names)


def accepted_prefix(candidates, target):
    """A mismatch still commits the target's correction. The last row is the bonus."""
    if candidates.ndim != 1 or target.ndim != 1 or len(target) != len(candidates) + 1:
        raise ValueError("one target prediction required per input including the anchor")
    return (candidates == target[:-1]).to(torch.int32).cumprod(0).sum().reshape(1)


def generate(worker, prompt, limit, owner):
    """Each position holds an input, not the prediction at that position."""
    from vllm.distributed.parallel_state import single_pp_stage
    from vllm.v1.worker.workspace import use_workspace_lane

    def draft(ids, pos, hidden, step=0):
        with use_workspace_lane(1), single_pp_stage():
            return worker.forward(ids, pos, owner, hidden=hidden,
                                  draft_index=step, prefill=pos < len(prompt))

    return verified_decode(worker, prompt, limit, owner, draft, agree_on_prefix)


def agree_on_prefix(candidates, target):
    # Verify all predictions before changing the shape of the next collective.
    packet = torch.cat((accepted_prefix(candidates, target), target))
    check = torch.cat([packet, -packet])
    dist.all_reduce(check, op=dist.ReduceOp.MAX)
    if not torch.equal(check[:len(packet)], -check[len(packet):]):
        raise RuntimeError("TP ranks disagree on verification")
    return int(packet[0].item())


def verified_decode(worker, prompt, limit, owner, draft, confirm):
    """The same state machine is exercised by deterministic CPU tests."""
    for start in range(0, len(prompt), 2048):
        part = prompt[start:start+2048]
        h, anchor = worker.forward(part, start, owner, prefill=True)
        worker.pages.commit(start, len(part))
        if start + len(part) == len(prompt) and getattr(worker, "on_commit", None):
            worker.on_commit(anchor)
        follow = prompt[start+len(part):start+len(part)+1]
        shifted = torch.cat((part[1:], follow if follow.numel() else anchor))
        hidden, first = draft(shifted, start, h)

    output = [anchor]
    produced = 1
    worker.rounds = []
    while produced < limit:
        pos = worker.pages.committed
        proposals = [first]
        for i in range(1, worker.mtp):
            hidden, token = draft(proposals[-1], pos+i-1, hidden[-1:], i)
            proposals.append(token)
        assemble = getattr(worker,"assemble_target",torch.cat)
        ids = assemble([anchor] + proposals)
        h, target = worker.forward(ids, pos, owner, verify=True, last_only=False)
        accepted = confirm(ids[1:], target)
        advance = min(limit-produced, accepted+1)
        committed = target[:advance]
        output.append(committed)
        worker.pages.commit(pos, advance)
        if getattr(worker, "on_commit", None):
            worker.on_commit(committed)
        produced += advance
        worker.rounds.append((pos, worker.mtp, accepted, advance))
        if produced == limit:
            break
        # Advance draft KV only through verified hidden states. The rejected
        # suffix is outside the next live seq_len and gets overwritten.
        hidden, first = draft(committed, pos, h[:advance])
        anchor = committed[-1:]
    return torch.cat(output)
