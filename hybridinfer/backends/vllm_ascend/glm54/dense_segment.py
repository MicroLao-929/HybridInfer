"""Development-only region covering the tail of a dense layer and next input norm."""
from contextlib import ExitStack,contextmanager
import torch


class DenseBoundary:
    def __init__(self,core,slot,rank):
        from blockrt.models.glm54.external import FrozenWeights, require_session
        from blockrt.models.glm54.dense import Dense
        from blockrt.models.glm54.norm import Norm
        from blockrt.runtime.tracer import DAGCapture
        if slot not in (0,1,2):
            raise ValueError("expected an original GLM54 dense layer")
        self.slot=slot
        self.layer=core.layers[slot]
        self.after=self.layer.post_attention_layernorm
        self.before=core.layers[slot+1].input_layernorm
        self.ffn=Dense(self.layer.mlp)
        self.post=Norm.from_layer(self.after)
        self.next=Norm.from_layer(self.before)
        self.weights=FrozenWeights(self.native())
        self.x=torch.empty((8,6144),device=self.after.weight.device,dtype=torch.bfloat16)
        self.r=torch.empty_like(self.x)
        with DAGCapture() as cap,self.weights.guard():
            self.normalized,self.skip=self.post.record(self.x,self.r)
            self.output=self.ffn.record(self.normalized)[-1]
            self.attn,self.residual=self.next.record(self.output,self.skip)
            for t in (self.normalized,self.skip,self.output,self.attn,self.residual):
                cap.retain_output(t)
        self.graph=cap.build(dynamic_shape=False,device_id=rank)
        require_session(self.graph,9)
        self.weights.validate(self.graph,self.native())

    def native(self):
        return dict(self.ffn.native(),post_gamma=self.after.weight,post_beta=self.after.bias,
                    next_gamma=self.before.weight,next_beta=self.before.bias)

    @contextmanager
    def activate(self):
        events=[]
        def post(x,residual):
            if events or x.shape!=self.x.shape or residual.shape!=self.r.shape:
                raise RuntimeError('unexpected residual boundary')
            self.weights.validate(self.graph,self.native())
            self.x.copy_(x)
            self.r.copy_(residual)
            before=getattr(self.graph,'_static_replay_count',0)
            self.graph.run()
            torch.npu.synchronize()
            if self.graph._static_replay_count!=before+1:
                raise RuntimeError('missed dense submission')
            events.append('post')
            return self.normalized,self.skip
        def consume_mlp(x):
            if events!=['post'] or x.data_ptr()!=self.normalized.data_ptr():
                raise RuntimeError('unconsumed normalized hidden state')
            events.append('mlp')
            return self.output
        def consume_next(x,residual):
            if (events!=['post','mlp'] or x.data_ptr()!=self.output.data_ptr()
                    or residual.data_ptr()!=self.skip.data_ptr()):
                raise RuntimeError('wrong cross-layer edge')
            events.append('next')
            return self.attn,self.residual
        with ExitStack() as stack:
            for module,fn in [(self.after,post),(self.layer.mlp,consume_mlp),(self.before,consume_next)]:
                if 'forward' in vars(module):
                    raise RuntimeError('cannot replace existing instance hook')
                module.forward=fn
                stack.callback(delattr,module,'forward')
            yield
            if events!=['post','mlp','next']:
                raise RuntimeError('incomplete dense chain')
            self.weights.validate(self.graph,self.native())
