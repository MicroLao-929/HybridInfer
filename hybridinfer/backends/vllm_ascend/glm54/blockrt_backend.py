"""HybridInfer GLM-5.4 hybrid target: static BlockRT graphs at real Loop boundaries.

No class patching: only the MTP7 target verification path enters the alternate
forward.  Attention, experts, final norm and the draft model use Ascend kernels.
"""
import os
from pathlib import Path

import torch

from .rank import DirectRank


class ResidualGraph:
    """One static MK session computing x+r, optionally followed by (x+r)-input."""

    def __init__(self, tensors):
        from blockrt.runtime.tracer import DAGCapture
        import blockrt.ops.ascendc  # register the actual Ascend C implementations

        self.args = tuple(torch.empty_like(t, memory_format=torch.contiguous_format)
                          for t in tensors)
        with DAGCapture() as cap:
            out = torch.ops.mk_ascendc.add(self.args[0], self.args[1])
            if len(tensors) == 3:
                out = torch.ops.mk_ascendc.add(out, self.args[2])
            cap.retain_output(out)
        self.dag = cap.build(dynamic_shape=False, device_id=out.device.index)
        if (self.dag._session is None or self.dag._stages or not self.dag._static_scheduling
                or len(self.dag._nodes) != len(tensors)-1):
            raise RuntimeError("expected real static BlockRT Session, no eager fallback")
        self.output = out
        self.count = 0

    def __call__(self, *values):
        for buf, live in zip(self.args, values, strict=True):
            if buf.shape != live.shape or buf.dtype != live.dtype or buf.device != live.device:
                raise ValueError("BlockRT operand layout changed")
            buf.copy_(live)
        before = getattr(self.dag, "_static_replay_count", 0)
        self.dag.run()
        if self.dag._static_replay_count != before + 1:
            raise RuntimeError("missing BlockRT replay")
        # Intermediate buffers are reused on the next submission. Keep the
        # value live through the following gate and any outstanding consumers.
        result = self.output.clone()
        if self.count == 0:
            reference = values[0] + values[1]
            if len(values) == 3:
                reference = reference + values[2]
            if not torch.equal(result, reference):
                raise ArithmeticError("BlockRT failed the real-input BF16 witness")
        self.count += 1
        return result


class BlockRTRank(DirectRank):
    def __init__(self, config):
        if config.get("mtp") != 7:
            raise ValueError("GLM54 BlockRT path requires MTP7")
        super().__init__(config)
        self.core = self.model.language_model.model
        if type(self.core).__name__ != "Glm54Model":
            raise TypeError("GLM54 text model not found")
        self.graphs = {}
        self.verifications = 0
        self.cycles = len(self.core.damp_gates)
        if not self.cycles:
            raise ValueError("missing GLM54 loop gates")

    def _sum(self, *operands):
        if any(t is None or t.dtype != torch.bfloat16 or t.ndim != 2
               or t.shape != operands[0].shape or t.shape[0] != 8 for t in operands):
            raise ValueError("unexpected GLM54 MTP7 residual shape")
        key = len(operands)
        if key not in self.graphs:
            self.graphs[key] = ResidualGraph(operands)
            print("GLM54_MK_SESSION", self.rank, key-1, tuple(operands[0].shape),
                  os.environ["MEGA_KERNEL_HOME"], flush=True)
        return self.graphs[key](*operands)

    def verify_target(self, input_ids, positions, **_):
        from vllm_ascend.models.glm54.attention import use_loop_indices
        from vllm_ascend.models.glm54.loop import use_model_rope

        model = self.core
        h = model.embed_input_ids(input_ids)
        layout = model.loop_layout
        start, end = layout.start, layout.first_loop_end
        if not start or positions.ndim != 1 or len(positions) != 8:
            raise ValueError("requires full, unpadded GLM54 verification")
        with (use_model_rope(positions, model.rope_frequency, model.rope_axes,
                             h.dtype, model.rope_layer_names), use_loop_indices()):
            h, r = model._run_layers(positions, h, None, 0, start)
            h = self._sum(h, r)
            for i, gate in enumerate(model.damp_gates):
                offset = i * layout.loop_layers
                y, r = model._run_layers(positions, h.clone(), None, start+offset, end+offset)
                # Keep the intermediate BF16 rounding at the residual boundary.
                delta = self._sum(y, r, -h)
                beta = gate.proj(torch.nn.functional.rms_norm(h, (h.shape[-1],))).sigmoid()
                h = self._sum(h, beta * delta)
            h, r = model._run_layers(positions, h, None, layout.coda_start, model.end_layer)
            h = model.norm(h) if r is None else model.norm(h, r)[0]
            self.verifications += 1
            return model._finish_region(h, None, len(positions))

    def infer(self, request):
        before = self.verifications
        old = {k: graph.count for k, graph in self.graphs.items()}
        row = super().infer(request)
        n = self.verifications - before
        counts = {k: graph.count-old.get(k,0) for k,graph in self.graphs.items()}
        if not n or n != len(row["rounds"]) or counts != {2:n*(self.cycles+1), 3:n*self.cycles}:
            raise RuntimeError("incomplete MK takeover")
        row["mk"] = dict(verify=n, cycles=self.cycles, residual=counts[2],
                         residual_delta=counts[3], nodes=counts[2]+2*counts[3])
        return row


def create(config):
    return BlockRTRank(config)
