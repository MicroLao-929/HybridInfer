"""Rank-local side of a coordinated switch. Only the engine owner thread calls it."""
from dataclasses import dataclass, field
from time import monotonic


@dataclass
class Switch:
    ticket:str
    generation:int
    action:str
    phase:str="prepared"
    timings:dict=field(default_factory=dict)
    last:float=field(default_factory=monotonic)

    def advance(self,phase):
        allowed={"prepared":{"drained","veto"},"drained":{"activated"},
                 "activated":{"verified","reverting"},"verified":{"committed"},
                 "reverting":{"restored"}}
        if phase not in allowed.get(self.phase,set()):
            raise RuntimeError(f"illegal switch transition {self.phase} -> {phase}")
        t=monotonic()
        self.timings[phase]=t-self.last
        self.phase,self.last=phase,t

    def record(self):
        return dict(ticket=self.ticket,generation=self.generation,actual=self.action,
                    phase=self.phase,timings_s=dict(self.timings))


def unanimous(agree,ticket,phase,ready):
    # Even ranks with insufficient memory participate in the vote.
    decision=agree((ticket,phase,bool(ready)))
    return bool(ready and decision)
