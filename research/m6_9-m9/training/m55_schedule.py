"""Versioned next-update WSD, analytically compatible with M53 cosine at S=0."""
from __future__ import annotations
import copy
import math

WSD='alice.m55.wsd.v1'
COSINE='alice.m55.cosine.v1'


def validate(options):
    value=copy.deepcopy(options)
    if set(value)!={'kind','peak_lr','warmup_updates','stable_updates','decay_updates','decay_shape','min_lr_ratio'}:raise ValueError('Unknown schedule schema')
    if value['kind'] not in (WSD,COSINE) or value['decay_shape'] not in ('linear','cosine'):raise ValueError('Unknown versioned schedule')
    for k in ('warmup_updates','stable_updates','decay_updates'):
        if type(value[k]) is not int or value[k]<(0 if k=='stable_updates' else 1):raise ValueError('Invalid schedule duration')
    if not math.isfinite(value['peak_lr']) or value['peak_lr']<=0 or not math.isfinite(value['min_lr_ratio']) or not 0<=value['min_lr_ratio']<1:raise ValueError('Invalid schedule LR')
    if value['kind']==COSINE and (value['stable_updates'] or value['decay_shape']!='cosine'):raise ValueError('Cosine comparison requires S=0/cosine decay')
    return value


class Schedule:
    """k completed updates: LR applies to update k+1; final next LR is floor.

    Warmup uses (k+1)/W. Stable k in [W,W+S). Decay starts at peak
    k=W+S and reaches floor at k=W+S+D, after the final update. Thus S=0,
    cosine/floor0 reproduces the existing M53 cosine for every update.
    """
    def __init__(self,optimizer,options):
        self.optimizer=optimizer;self.options=validate(options);self.completed=0;self._apply()
    @property
    def horizon(self):return sum(self.options[k] for k in ('warmup_updates','stable_updates','decay_updates'))
    def multiplier(self):
        o=self.options;k=self.completed;w=o['warmup_updates'];s=o['stable_updates'];d=o['decay_updates']
        if k<w:return (k+1)/w
        if k<w+s:return 1.
        progress=min(1.,max(0.,(k-w-s)/d));shape=1-progress if o['decay_shape']=='linear' else .5*(1+math.cos(math.pi*progress))
        return o['min_lr_ratio']+(1-o['min_lr_ratio'])*shape
    def _apply(self):
        for group in self.optimizer.param_groups:group['initial_lr']=self.options['peak_lr'];group['lr']=self.options['peak_lr']*self.multiplier()
    def step(self):
        if self.completed>=self.horizon:raise ValueError('Finite schedule exhausted')
        self.completed+=1;self._apply()
    def state_dict(self):return {**self.options,'completed_updates':self.completed}
    def load_state_dict(self,state):
        if set(state)!=set(self.options)|{'completed_updates'} or {k:state[k] for k in self.options}!=self.options or type(state['completed_updates']) is not int or not 0<=state['completed_updates']<=self.horizon:raise ValueError('Schedule state/config changed')
        self.completed=state['completed_updates'];self._apply()
