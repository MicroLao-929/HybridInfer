"""Rank-synchronous switching. Only the ACL owner thread may enter this code."""
from hybridinfer.core.switch_transaction import Switch, unanimous
import builtins
import ctypes
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import weakref


@dataclass(frozen=True)
class Variant:
    python: str = "cat"
    binary: str = "A"
    graph: str = "routed"
    queue: str = "base"
    builder: str = ""

    def validate(self):
        allowed = (("cat","stack"),("A","B"),("routed","shared"),("base","stagger"))
        if self.builder and (len(self.builder)!=64 or any(x not in "0123456789abcdef" for x in self.builder)):
            raise ValueError("invalid graph source identity")
        if any(x not in options for x,options in zip((self.python,self.binary,self.graph,self.queue),allowed,strict=True)):
            raise ValueError("unregistered hot component")
        return self

    def static_key(self):
        return self.binary,self.graph,self.queue,self.builder


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def compose_stack(parts):
    import torch
    return torch.stack(parts,dim=0).reshape(-1)


def compose_cat(parts):
    import torch
    return torch.cat(parts)


class HotEngine:
    def __init__(self,worker,world):
        import torch
        self.worker=worker
        self.world=world
        self.epoch=0
        self.active=None
        self.load_id=(os.getpid(),id(worker.model),id(worker.draft),id(worker.pages),worker.arena.data_ptr())
        self.device=torch.npu.current_device()
        self.root=Path(os.environ["MEGA_KERNEL_HOME"])
        self.manifest=hashlib.sha256((self.root/'manifest.sha256').read_bytes()).hexdigest()
        self.closed=False
        self.history=[]
        self.transactions=[]
        self.bind_builder=None
        self.recovery_target=None

    def agree(self,record):
        return self.world.agree(record)

    def check_idle(self):
        import torch
        w=self.worker
        if self.closed or w.end!=106 or w.closed or w.pages.live or w.pages.pinned or w.pages.committed:
            raise RuntimeError("request or pinned state still live")
        if self.load_id!=(os.getpid(),id(w.model),id(w.draft),id(w.pages),w.arena.data_ptr()):
            raise RuntimeError("resident state changed")
        if w.arena is not builtins._mk_shmem_ptr or w.arena.size<3866624 or self.device!=torch.npu.current_device():
            raise RuntimeError("invalid arena or device")

    def prepare(self,expected,variant):
        try:
            self.check_idle()
            variant.validate()
            if expected!=self.epoch:
                raise ValueError("stale epoch")
            name="glm54_shared_add"+("_b" if variant.binary=="B" else "")
            key=f"examples/operators/{name}/{name}.o"
            manifest=self.root/'manifest.sha256'
            if hashlib.sha256(manifest.read_bytes()).hexdigest()!=self.manifest:
                raise ValueError("manifest changed")
            objects={line.split()[1]:line.split()[0] for line in manifest.read_text().splitlines()}
            obj=hashlib.sha256((self.root/key).read_bytes()).hexdigest()
            if obj!=objects[key]:
                raise ValueError("device binary digest")
            ticket=fingerprint([self.manifest,self.epoch,asdict(variant),obj])
        except Exception as exc:
            print("HOT_REJECT",self.worker.rank,str(exc),flush=True)
            ticket=None
        unanimous=self.agree(ticket)
        return (ticket,obj) if unanimous and ticket is not None else None

    def clear(self):
        import torch
        import torch.distributed as dist
        from blockrt.dist.collective_clear import clear_collective_persistent
        self.check_idle()
        torch.npu.synchronize()
        self.world.barrier()
        # Rebind the shared physical heap, so a stale or null debug pointer
        # cannot silently turn the 384-slot reset into a no-op.
        lib=ctypes.CDLL(str(self.root/'lib/libmega.so'))
        bind=lib.megaRegisterCollectiveDebugShmem
        bind.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
        bind.restype=None
        bind(self.worker.arena.data_ptr(),self.worker.arena.size)
        clear_collective_persistent(barrier=False,synchronize=True)
        torch.npu.synchronize()
        self.world.barrier()

    def retire(self):
        w=self.worker
        self.check_idle()
        if w.session is None:
            return None
        import torch
        torch.npu.synchronize()
        gid=w.session.graph.graph_id
        previous=weakref.ref(w.session.graph)
        w.session=None
        gc.collect()
        torch.npu.synchronize()
        if previous() is not None:
            raise RuntimeError("retired graph still referenced")
        return gid

    def apply(self,expected,variant,trial,*,force_rebuild=False):
        try:
            return self._apply(expected,variant,trial,force_rebuild=force_rebuild)
        except BaseException:
            self.closed=True
            raise

    def _apply(self,expected,variant,trial,*,force_rebuild=False):
        """Preflight all ranks, drain, exercise the new state, then commit.

        An unhealthy rank or unknown device failure is fatal to the group.
        A recoverable numerical rejection replays the last immutable plan.
        """
        from blockrt.models.glm54.moe import shared_add_variant,shared_first
        import torch
        import torch.distributed as dist
        selected=self.prepare(expected,variant)
        if selected is None:
            return False
        ticket,obj=selected
        start=time.perf_counter()
        w=self.worker
        old=self.active
        rebuild=force_rebuild or old is None or old.static_key()!=variant.static_key()
        txn=Switch(ticket,expected+1,"rebuild" if rebuild else "keep")
        free,total=torch.npu.mem_get_info()
        headroom=int(os.environ.get("MK_SWITCH_MIN_FREE_BYTES","268435456"))
        ready=0<=headroom<total and free>=headroom
        if not unanimous(self.agree,ticket,"memory",ready):
            txn.advance("veto")
            self.transactions.append(txn.record())
            return False
        torch.npu.synchronize()
        self.world.barrier()
        self.check_idle()
        txn.advance("drained")
        retired=None
        if rebuild:
            retired=self.retire()
            self.clear()
        if variant.builder:
            if not self.bind_builder:raise RuntimeError("no registered builder")
            self.bind_builder(variant.builder)
        w.assemble_target=compose_stack if variant.python=="stack" else compose_cat
        os.environ["GLM54_QUEUE_PLAN"]=variant.queue
        op=shared_add_variant.set(variant.binary)
        topology=shared_first.set(variant.graph=="shared")
        try:
            # A real prefill and forward context are required by the GLM graph.
            result,ok=trial()
        except BaseException:
            self.closed=True
            raise
        finally:
            shared_first.reset(topology)
            shared_add_variant.reset(op)
        self.check_idle()
        txn.advance('activated')
        graph=w.session.graph
        actual=graph.graph_id
        kinds=list(n.op_name for n in graph._nodes)
        name="glm54_shared_add"+("_b" if variant.binary=="B" else "")
        split="damp" in w.artifacts
        gate_ok=(kinds.count("glm54_damp_norm")==2 and kinds.count("glm54_damp_apply")==2
                 and sum(x.startswith("cann_DampProjection_") for x in kinds)==2) if split else kinds.count("glm54_damp_gate")==2
        ok=ok and kinds.count(name)==103 and len(kinds)==w.session.count and gate_ok and actual!=retired
        digest=fingerprint(kinds)
        same=self.agree((ticket,ok,digest))
        if not (ok and same):
            if (old is None or old==variant or getattr(self,"recovering",False)
                    or (self.recovery_target is not None and old!=self.recovery_target)):
                self.closed=True
                raise RuntimeError("recovery validation failed")
            txn.advance("reverting")
            del graph
            self.recovering=True
            self.active=variant
            try:
                if not self.apply(expected,old,trial):
                    raise RuntimeError("cannot restore prior graph")
            finally:
                self.recovering=False
            if self.active!=old or not self.agree(("restored",self.epoch,asdict(old))):
                raise RuntimeError("failed reversion receipt")
            txn.advance("restored")
            self.transactions.append(txn.record())
            return False
        txn.advance("verified")
        self.epoch+=1
        self.active=variant
        if not self.agree(("active",self.epoch,ticket)):
            self.closed=True
            raise RuntimeError("activation ACK failure")
        txn.advance("committed")
        self.transactions.append(txn.record())
        self.history.append(dict(transaction=txn.record(),free_before=free,epoch=self.epoch,variant=asdict(variant),ticket=ticket,
            resident=self.load_id,device_obj=obj,graph_id=actual,retired=retired,
            graph_digest=digest,trial_s=time.perf_counter()-start,build_s=w.session.metrics["build_s"],
            replays=w.session.replays,compiled=rebuild,policy=w.assemble_target.__name__,result=result))
        return True
