"""Development-only Token IDs -> TP embedding -> first layer norm."""
from contextlib import contextmanager
import torch


class EntrySegment:
    def __init__(self,model,rank):
        from blockrt.runtime.tracer import DAGCapture
        from blockrt.models.glm54.entry import Embedding
        from blockrt.models.glm54.norm import Norm
        from blockrt.models.glm54.external import require_session
        self.core=core=model.language_model.model
        self.embedding=Embedding.from_model(core)
        self.first=core.layers[0].input_layernorm
        if getattr(self.first,'bias_loaded',False):
            raise ValueError('unexpected plain norm bias')
        self.norm=Norm(self.first.weight,self.first.variance_epsilon)
        self.ids=torch.empty(8,dtype=torch.int64,device=core.embed_tokens.weight.device)
        with DAGCapture() as cap,self.embedding.binding.guard(),self.norm.binding.guard():
            self.embedded=self.embedding.record(self.ids)
            self.normalized,_=self.norm.record(self.embedded)
            cap.retain_output(self.embedded)
            cap.retain_output(self.normalized)
        self.graph=cap.build(dynamic_shape=False,device_id=rank)
        require_session(self.graph,6)
        self.validate()

    def validate(self):
        self.embedding.binding.validate(self.graph,{'embedding':self.core.embed_tokens.weight})
        self.norm.binding.validate(self.graph,{'gamma':self.first.weight})

    @contextmanager
    def activate(self,token_ids):
        if token_ids.numel()!=8 or token_ids.device!=self.ids.device:
            raise ValueError('invalid T8 input')
        if 'forward' in vars(self.core.embed_tokens) or 'forward' in vars(self.first):
            raise RuntimeError('unexpected model handler')
        self.validate()
        self.ids.copy_(token_ids)
        before=getattr(self.graph,'_static_replay_count',0)
        self.graph.run()
        torch.npu.synchronize()
        if self.graph._static_replay_count!=before+1:
            raise RuntimeError('missing input Session')
        calls=[]
        def embed(input_,*args,**kwargs):
            if calls or input_.numel()!=8 or not torch.equal(input_.long(),self.ids):
                raise ValueError('wrong input ids or invocation count')
            calls.append('embed')
            return self.embedded
        def normalize(x,*args,**kwargs):
            if calls!=['embed'] or x.data_ptr()!=self.embedded.data_ptr():
                raise ValueError('unexpected norm input')
            calls.append('norm')
            return self.normalized
        self.core.embed_tokens.forward=embed
        self.first.forward=normalize
        try:
            yield
            if calls!=['embed','norm']:
                raise RuntimeError('unconsumed entry segment')
            self.validate()
        finally:
            del self.first.forward
            del self.core.embed_tokens.forward
