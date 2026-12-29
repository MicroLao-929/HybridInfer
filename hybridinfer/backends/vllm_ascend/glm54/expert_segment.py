"""Opt-in M4 milestone. Two local expert subgraphs, native dispatch and combine."""
from contextlib import ExitStack, contextmanager
from .native_bindings import NativeTarget


class ExpertSegment:
    def __init__(self,model,rank,artifacts,slots=(3,4)):
        from blockrt.models.glm54.experts import LocalExperts
        from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod
        self.rank=rank
        self.target=NativeTarget(model)
        self.pairs={}
        self.graphs={}
        self.rounds=0
        self.history=[]
        for idx in slots:
            block=self.target.layers[idx].original.mlp
            candidates={}
            for module in block.modules():
                wrapper=getattr(module,'quant_method',None)
                method=getattr(wrapper,'quant_method',None)
                if (isinstance(method,AscendW4A4MXFP4DynamicFusedMoEMethod)
                        and 'w13_weight' in module._parameters):
                    candidates[id(method)]=(method,module)
            if len(candidates)!=1:
                raise ValueError(f'slot {idx} needs one native W4A4 owner, found {len(candidates)}')
            method,layer=next(iter(candidates.values()))
            if id(method) in {id(m) for m,_ in self.pairs.values()}:
                raise ValueError('shared quant method requires a physical-layer dispatcher')
            self.pairs[idx]=method,LocalExperts(layer,artifacts)

    @contextmanager
    def activate(self):
        """Install handlers on just these model instances for one Target call."""
        import torch
        from blockrt.models.glm54.experts import ExpertDiagnostic
        consumed=[]
        pending={}
        def bind(idx,method,pair):
            def run_first(mlp_compute_input):
                mlp=mlp_compute_input
                if idx in pending or idx in consumed or mlp.layer is not pair.layer:
                    raise RuntimeError('unexpected W13 invocation')
                if idx not in self.graphs:
                    self.graphs[idx]=ExpertDiagnostic(pair,self.rank)
                mid,scale,out=self.graphs[idx].run(mlp)
                mid=mid.view(torch.float4_e2m1fn_x2)
                scale=scale.view(torch.float8_e8m0fnu)
                pending[idx]=mlp,mid,scale,out
                return mid,scale
            def run_second(mlp_compute_input,hidden_states,act_out_scale):
                mlp,mid,scale,out=pending.pop(idx)
                if (mlp_compute_input is not mlp or mid is not hidden_states or scale is not act_out_scale):
                    raise RuntimeError('native adapter changed the staged inputs')
                consumed.append(idx)
                self.history.append(dict(step=self.rounds,slot=idx,valid=mlp.group_list[-1].item(),
                    replays=self.graphs[idx].graph._static_replay_count,
                    shared={name:val.data_ptr() for name,val in pair.native().items()}))
                return out
            return {'apply_gmm1_act_quant':run_first,'apply_gmm2':run_second}

        with ExitStack() as stack:
            for idx,(method,pair) in self.pairs.items():
                for key,fn in bind(idx,method,pair).items():
                    if key in vars(method):
                        raise RuntimeError(f'cannot override existing handler {key}')
                    setattr(method,key,fn)
                    stack.callback(delattr,method,key)
            yield
            if pending or consumed!=list(self.pairs):
                raise RuntimeError('expected exactly one real W13/W2 per selected slot')
        self.rounds+=1
