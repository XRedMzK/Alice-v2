"""Versioned finite decay from an inherited optimizer LR, without warmup."""
from __future__ import annotations
import copy
import math

DECAY='alice.m56.decay.v1'


def validate(options):
    value=copy.deepcopy(options)
    if set(value)!={'kind','start_lr','decay_updates','decay_shape','min_lr_ratio'}:
        raise ValueError('Unknown decay schedule schema')
    if value['kind']!=DECAY or value['decay_shape'] not in ('linear','cosine'):
        raise ValueError('Unknown versioned decay')
    if type(value['decay_updates']) is not int or value['decay_updates']<1:
        raise ValueError('Finite positive decay duration required')
    if not math.isfinite(value['start_lr']) or value['start_lr']<=0:
        raise ValueError('Positive inherited start LR required')
    if not math.isfinite(value['min_lr_ratio']) or not 0<=value['min_lr_ratio']<1:
        raise ValueError('Invalid decay floor')
    return value


class Schedule:
    """With k completed updates, LR applies to update k+1.

    k=0 uses exactly the inherited start LR; k=horizon reaches the floor for
    the next update, which is forbidden. This matches the M55 decay convention.
    """
    def __init__(self,optimizer,options):
        self.optimizer=optimizer;self.options=validate(options);self.completed=0;self._apply()
    @property
    def horizon(self):return self.options['decay_updates']
    def multiplier(self):
        o=self.options;p=min(1.,max(0.,self.completed/self.horizon))
        shape=1-p if o['decay_shape']=='linear' else .5*(1+math.cos(math.pi*p))
        return o['min_lr_ratio']+(1-o['min_lr_ratio'])*shape
    def _apply(self):
        for group in self.optimizer.param_groups:
            group['initial_lr']=self.options['start_lr'];group['lr']=self.options['start_lr']*self.multiplier()
    def step(self):
        if self.completed>=self.horizon:raise ValueError('Finite decay exhausted')
        self.completed+=1;self._apply()
    def state_dict(self):return {**self.options,'completed_updates':self.completed}
    def load_state_dict(self,state):
        if (set(state)!=set(self.options)|{'completed_updates'}
                or {k:state[k] for k in self.options}!=self.options
                or type(state['completed_updates']) is not int
                or not 0<=state['completed_updates']<=self.horizon):
            raise ValueError('Decay schedule state/config changed')
        self.completed=state['completed_updates'];self._apply()
