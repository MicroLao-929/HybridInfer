"""Ordered activation and replay boundaries for a single-owner resident engine."""
from dataclasses import dataclass


@dataclass
class ArmCursor:
    serial: int = 0
    arm: int = 0
    session: int = 0
    replay: int = 0
    generation: int = 0
    binding: str = ""

    def begin(self, seq, session, before, epoch, binding, trial_replays):
        if seq!=self.arm+1 or not binding or not session:
            raise ValueError("invalid measurement boundary")
        if self.binding and self.binding!=binding:
            raise ValueError("weight identity drift")
        if epoch not in (self.generation,self.generation+1) or epoch<1:
            raise ValueError("activation generation mismatch")
        if session!=self.session and epoch==self.generation:
            raise ValueError("new session without activation")
        offset=self.replay if session==self.session else 0
        if trial_replays<0 or before!=offset+trial_replays:
            raise ValueError("unexplained replay gap")
        self.arm,self.session,self.replay,self.generation,self.binding=seq,session,before,epoch,binding
        return dict(sequence=seq,session=session,serial_base=self.serial,replay_base=before,
                    generation=epoch,weight_id=binding,probe_replays=trial_replays)

    def record(self, submissions):
        if not self.arm or not submissions:
            raise ValueError("request outside an active measurement")
        for ordinal,ms in submissions:
            if ordinal!=self.replay+1 or not 0<ms<float("inf"):
                raise ValueError("replay discontinuity")
            self.replay=ordinal
        self.serial+=1
        return self.serial-1
