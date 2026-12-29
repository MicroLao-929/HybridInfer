"""One BlockRT session for the GLM54 MTP7 Target. Native prefill and draft."""
from pathlib import Path
import json
import os
import time

import torch
from .rank import DirectRank
from .native_bindings import NativeTarget


class TargetRank(DirectRank):
    """Offline TP8/EP8 runner with optional development cut points."""
    static_target=True

    def __init__(self,config):
        from blockrt.models.glm54.symmetric import SymmetricArena
        rank=int(config['ordinal'])
        if config.get('mtp')!=7 or rank not in range(8):
            raise ValueError('GLM54 Target requires TP8/EP8 with MTP7')
        self.end=int(config.get('target_end',106))
        if self.end not in (26,54,82,106):
            raise ValueError('invalid region endpoint')
        self.static_target=self.end==106
        self.artifacts={k:Path(config['artifacts'][k]) for k in ('mla','gate','experts','index_k')}
        for k,path in self.artifacts.items():
            if not (path/('report.json' if k=='experts' else 'linear.json')).is_file():
                raise FileNotFoundError(f'missing {k} package')
        if config.get("damp_artifact"):
            folder=Path(config["damp_artifact"]).resolve()
            if not (folder/"linear.json").is_file():
                raise FileNotFoundError("missing GLM damping child")
            self.artifacts['damp']=folder
        self.audit_dir=Path(config['audit_dir']) if config.get('audit_dir') else None
        self.spec=json.loads((Path(config['model_dir'])/'config.json').read_text())
        self.spec=self.spec.get('text_config',self.spec)
        self.session=None
        self.invocations=[]
        os.environ.update(MK_AIC_IDENTITY='1',MK_ALLREDUCE_ONEHOT='0',MK_ALLREDUCE_RSAG='0',
                          MK_STATIC_AUTOTUNE='0',SCHEDULING_MODE='static',SHAPE_STATUS='static',
                          MK_KERNEL_CACHE_DIR=str(Path(config['kernel_cache'])/f'rank{rank}'))
        import torch_npu
        torch.npu.set_device(rank)
        self.arena=SymmetricArena(config['shmem_library'],rank,int(config['shmem_port']))
        try:
            super().__init__(config)
            self.target=NativeTarget(self.model)
        except BaseException:
            self.arena.close()
            raise

    def _continuation(self,x,positions):
        # Development only. Native execution starts exactly at the requested cut.
        from vllm_ascend.models.glm54.loop import use_model_rope
        from vllm_ascend.models.glm54.attention import use_loop_indices
        core=self.target.core
        t=positions.shape[-1]
        with use_model_rope(positions,core.rope_frequency,core.rope_axes,x.dtype,core.rope_layer_names),use_loop_indices():
            pos=positions[0] if positions.ndim==2 else positions
            if self.end==54:
                for i,ids in self.session.anchors.items():
                    self.target.layers[i].main.impl.topk_indices_buffer[:8,:2048].copy_(ids)
            for i,gate in enumerate(core.damp_gates):
                start=26+i*28
                if start<self.end:
                    continue
                y,skip=core._run_layers(pos,x.clone(),None,start,start+28)
                x=gate(x,core._finish_region(y,skip,t))
            y,skip=core._run_layers(pos,x,None,82,106)
            return core.norm(y,skip)[0]

    def verify_target(self,**kw):
        from vllm.forward_context import get_forward_context
        from blockrt.models.glm54.target import TargetSession
        if self.session is None:
            start=time.perf_counter()
            self.target.validate(self.model)
            self.session=TargetSession(self.target,self.spec,self.rank,self.artifacts,self.end)
            self.session.metrics['build_s']=time.perf_counter()-start
            print('TARGET_READY',self.rank,self.end,self.session.count,flush=True)
        s=self.session
        hidden=s.run(kw['input_ids'],kw['positions'],get_forward_context().attn_metadata)
        if s.replays==1 and self.audit_dir:
            (self.audit_dir/f'target-{self.rank}.json').write_text(json.dumps(s.metrics,indent=1))
        self.invocations.append([s.replays,s.last_ms])
        if self.end<106:
            return self._continuation(hidden,kw['positions'])
        return hidden

    def forward(self,ids,start,owner,**kwargs):
        result=super().forward(ids,start,owner,**kwargs)
        if (kwargs.get('prefill') and kwargs.get('hidden') is None
                and start+len(ids)==self.prompt_length):
            torch.npu.synchronize()
            self.anchor_at=time.perf_counter()
        return result

    def infer(self,request):
        self.invocations=[]
        self.prompt_length=len(request['token_ids'])
        self.anchor_at=None
        start=time.perf_counter()
        result=super().infer(request)
        finished=time.perf_counter()
        if self.anchor_at is None:
            raise RuntimeError('missing prefill anchor')
        result.update(anchor_ms=(self.anchor_at-start)*1e3,
                      decode_ms=(finished-self.anchor_at)*1e3)
        if len(self.invocations)!=len(result['rounds']):
            raise RuntimeError('session submissions do not match verification rounds')
        if self.session is not None:
            self.target.validate(self.model)
            self.session.readback()
        result.update(target_end=self.end,submissions=self.invocations)
        return result

    def close(self):
        if not self.closed:
            self.session=None
            self.arena.close()
            super().close()


def create(config):
    return TargetRank(config)
