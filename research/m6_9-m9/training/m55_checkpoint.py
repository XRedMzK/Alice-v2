"""Bounded coherent durable publication. Old stages are never pruned."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import time
import uuid
from training.checkpoint import save_checkpoint,write_json

KIND='alice.m55.durable.v1'
FULL='m55.resume_full.v1'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def object_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def tree_bytes(roots):
    seen=set();total=0
    for root in roots:
        for directory,dirs,files in os.walk(root,followlinks=False):
            dirs[:]=[d for d in dirs if not (Path(directory)/d).is_symlink()]
            for name in files:
                try:info=(Path(directory)/name).lstat()
                except FileNotFoundError:continue
                key=(info.st_dev,info.st_ino)
                if stat.S_ISREG(info.st_mode) and key not in seen:seen.add(key);total+=info.st_size
    return total


class DurableStore:
    def __init__(self,run,policy,*,protected=(),clock=time.monotonic,fault=None):
        self.run=Path(run).resolve();self.directory=self.run/'durable';self.directory.mkdir(parents=True,exist_ok=True)
        self.policy=policy;self.protected={Path(p).resolve() for p in protected};self.clock=clock;self.last_time=clock();self.last_step=self.last_targets=None;self.fault=fault
        self.sequence=max([0]+[int(read(p)['publication_sequence']) for p in self.directory.glob('step-*.json')])
        if policy['keep']!=2 or policy['time_interval_s']<=0 or policy['step_interval']<1 or policy['token_interval']<1:raise ValueError('Invalid bounded rolling checkpoint policy')
        if (self.run/'durable.json').exists():
            old=read(self.run/'durable.json');self.last_step=old['step'];self.last_targets=old['counts']['targets']
    def due(self,step,targets,*,signal=False):
        return signal or self.last_step is None or self.clock()-self.last_time>=self.policy['time_interval_s'] or step-self.last_step>=self.policy['step_interval'] or targets-self.last_targets>=self.policy['token_interval']
    def _fault(self,where):
        if self.fault:self.fault(where)
    def publish(self,state,*,final=False,reason='guard'):
        if state.get('checkpoint_kind')!=FULL or not state.get('completed_optimizer_step'):raise ValueError('Only complete M55 full-state steps may be durable')
        roots=[Path(p) for p in self.policy['stage_roots']];reserve=self.policy['publication_reserve_bytes']
        if tree_bytes(roots)+reserve>self.policy['stage_cap_bytes'] or shutil.disk_usage(self.run).free<reserve+self.policy['min_free_bytes']:raise OSError('Durable disk reserve exhausted')
        began=self.clock();stem=f'step-{state["step"]}-{uuid.uuid4().hex[:12]}';path=self.directory/(stem+'.pt');sidecar=path.with_suffix('.json')
        save_checkpoint(path,state);self._fault('after_full_checkpoint')
        self.sequence+=1;digest=sha(path);receipt={'kind':KIND,'checkpoint_kind':FULL,'checkpoint':str(path),'sha256':digest,'publication_sequence':self.sequence,
            'step':state['step'],'continuation_step':state['phase_step'],'counts':state['counts'],
            'cursor_sha256':object_sha(state['data_state']),'config_sha256':object_sha(state['config']),
            'model_tensor_sha256':state['model_tensor_sha256'],'completed_optimizer_step':True,'final':final,'reason':reason,
            'published_unix':time.time(),'cuda_optimizer_s':state['new_cuda_optimizer_s'],'historical_cuda_optimizer_s':state['historical_cuda_optimizer_s']}
        write_json(sidecar,receipt);self._fault('after_receipt')
        write_json(self.run/'durable.json',receipt);self._fault('after_latest_pointer')
        self.last_time=self.clock();self.last_step=state['step'];self.last_targets=state['counts']['targets']
        coherent=[]
        for p in self.directory.glob('step-*.json'):
            body=read(p);candidate=Path(body['checkpoint'])
            if body.get('kind')!=KIND or candidate.parent!=self.directory or candidate.is_symlink():raise ValueError('Foreign durable artifact; refuse pruning')
            if candidate.exists():
                if sha(candidate)!=body['sha256']:raise ValueError('Coherent durable fullfile SHA differs')
                coherent.append((body['publication_sequence'],p,body))
        coherent.sort(key=lambda row:row[0],reverse=True)
        keep={path.resolve()};keep.update(Path(body['checkpoint']).resolve() for _,_,body in coherent[:2]);keep.update(self.protected)
        pruned=[]
        for _,p,body in coherent:
            candidate=Path(body['checkpoint'])
            if candidate.resolve() in keep:continue
            if sha(candidate)!=body['sha256']:raise ValueError('Refuse pruning modified coherent checkpoint')
            candidate.unlink();p.unlink();pruned.append(str(candidate))
        fd=os.open(self.directory,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        self.last_time=self.clock()
        return receipt,{'checkpoint_publish_wall_s':self.clock()-began,'checkpoint_file_bytes':path.stat().st_size,'full_file_sha256':digest,
            'pruned_current_stage_files':pruned,'scope':'Complete serialization,fsync,SHA,receipt,latest-pointer publication and bounded coherent pruning. Unadmitted orphan files never become latest.'}


def pin_milestone(run,receipt,targets):
    """Keep an immutable full milestone outside rolling2, sharing an owned inode."""
    run=Path(run).resolve();source=Path(receipt['checkpoint']).resolve()
    if receipt['kind']!=KIND or receipt['checkpoint_kind']!=FULL or not source.is_relative_to(run/'durable') or receipt['counts']['targets']!=targets or sha(source)!=receipt['sha256']:raise ValueError('Only current verified full milestone may be pinned')
    directory=run/'milestones';directory.mkdir(exist_ok=True);path=directory/f'targets-{targets}.pt';sidecar=path.with_suffix('.json')
    if path.exists() or sidecar.exists():
        if not path.is_file() or sha(path)!=receipt['sha256'] or sidecar.exists() and read(sidecar)['sha256']!=receipt['sha256']:raise ValueError('Never overwrite a different pinned milestone')
        if sidecar.exists():return read(sidecar)
        repaired={**receipt,'checkpoint':str(path),'pinned_milestone':True,'milestone_targets':targets,'storage':'Verified existing immutable hardlink after interrupted receipt publication'}
        write_json(sidecar,repaired);return repaired
    temporary=directory/f'.{path.name}.{uuid.uuid4().hex}.tmp'
    try:
        os.link(source,temporary);os.replace(temporary,path)
        fd=os.open(directory,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:
        if temporary.exists():temporary.unlink()
    pinned={**receipt,'checkpoint':str(path),'pinned_milestone':True,'milestone_targets':targets,'storage':'Hardlink to immutable full durable state; rolling pruning never visits milestones.'}
    write_json(sidecar,pinned)
    return pinned
