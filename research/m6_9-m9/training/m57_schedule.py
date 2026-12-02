"""Finite M57 warmup/stable/cosine-decay schedule, explicit after M56 LR zero.

The full optimizer moments and update counters survive the phase handoff. The
new schedule intentionally changes only optimizer LR/initial_lr, and that
change is recorded rather than described as exact old-phase continuation.
"""
from __future__ import annotations
import copy
import math

WSD='alice.m57.wsd.v1'
DECAY=WSD


def validate(options):
    value=copy.deepcopy(options)
    keys={'kind','peak_lr','warmup_updates','stable_updates','decay_updates','min_lr_ratio'}
    if set(value)!=keys or value['kind']!=WSD:raise ValueError('Unknown finite WSD schema')
    if not math.isfinite(value['peak_lr']) or value['peak_lr']<=0:raise ValueError('Positive finite peak LR required')
    for name in ('warmup_updates','stable_updates','decay_updates'):
        if type(value[name]) is not int or value[name]<(1 if name=='decay_updates' else 0):raise ValueError('Finite nonnegative phases and positive decay required')
    if not math.isfinite(value['min_lr_ratio']) or not 0<=value['min_lr_ratio']<1:raise ValueError('Invalid LR floor')
    return value


class Schedule:
    """At k completed updates, next LR applies to update k+1; no extra update."""
    def __init__(self,optimizer,options):
        self.optimizer=optimizer;self.options=validate(options);self.completed=0;self._apply()
    @property
    def horizon(self):return sum(self.options[k] for k in ('warmup_updates','stable_updates','decay_updates'))
    def multiplier(self):
        o=self.options;k=self.completed;warm=o['warmup_updates'];stable=o['stable_updates']
        if k<warm:return (k+1)/warm
        if k<warm+stable:return 1.
        progress=min(1.,max(0.,(k-warm-stable)/o['decay_updates']))
        return o['min_lr_ratio']+(1-o['min_lr_ratio'])*.5*(1+math.cos(math.pi*progress))
    def _apply(self):
        for group in self.optimizer.param_groups:
            group['initial_lr']=self.options['peak_lr'];group['lr']=self.options['peak_lr']*self.multiplier()
    def step(self):
        if self.completed>=self.horizon:raise ValueError('Finite WSD exhausted')
        self.completed+=1;self._apply()
    def state_dict(self):return {**self.options,'completed_updates':self.completed}
    def load_state_dict(self,state):
        if (set(state)!=set(self.options)|{'completed_updates'} or {k:state[k] for k in self.options}!=self.options
                or type(state['completed_updates']) is not int or not 0<=state['completed_updates']<=self.horizon):raise ValueError('WSD schedule state/config changed')
        self.completed=state['completed_updates'];self._apply()
