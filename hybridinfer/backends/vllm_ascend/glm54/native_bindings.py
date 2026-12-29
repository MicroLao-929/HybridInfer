"""Borrow the existing GLM Target. This module never calls a model loader."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LogicalLayer:
    slot: int
    physical: int
    module: object
    original: object
    main: object
    window: object | None


class NativeTarget:
    def __init__(self,model):
        core=model.language_model.model
        plan=core.loop_layout
        if (len(core.layers)!=106 or len(core.damp_gates)!=2 or
                (plan.start,plan.first_loop_end,plan.coda_start,plan.physical_layers)!=(26,54,82,78)):
            raise ValueError('expected GLM54 26/28/28/24 layout')
        self.core=core
        self.layers=tuple(self._bind(slot) for slot in range(106))
        if len({id(item.original) for item in self.layers})!=78:
            raise ValueError('expected 78 original modules')
        self.embedding=core.embed_tokens
        self.norm=core.norm
        self.gates=tuple(core.damp_gates)

    def _bind(self,slot):
        core=self.core
        layer=core.layers[slot]
        physical=core.loop_layout.physical_layer(slot)
        dual=54<=slot<82
        original=core.layers[slot-28] if dual else layer
        main=original.self_attn.mla_attn.mla_attn
        window=None
        if dual:
            window=layer.self_attn.mla_attn
            for attr in ('mlp','input_layernorm','post_attention_layernorm'):
                if getattr(layer,attr) is not getattr(original,attr):
                    raise ValueError(f'logical slot {slot} duplicated {attr}')
            if window is main or window.impl.source is not main or window.impl.window!=128:
                raise ValueError(f'wrong Loop2 source or window at {slot}')
        return LogicalLayer(slot,physical,layer,original,main,window)

    def validate(self,model):
        if (model.language_model.model is not self.core or self.embedding is not self.core.embed_tokens
                or self.norm is not self.core.norm or self.gates!=tuple(self.core.damp_gates)):
            raise ValueError('native model replaced')
        for item in self.layers:
            if item!=self._bind(item.slot):
                raise ValueError(f'logical binding changed at {item.slot}')

    def describe(self):
        return [dict(slot=t.slot,physical=t.physical,main=t.main.layer_name,
                     window=t.window.layer_name if t.window is not None else None)
                for t in self.layers]
