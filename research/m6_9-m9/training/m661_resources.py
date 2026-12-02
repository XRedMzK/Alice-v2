"""CPU-only finite M6.6.1 accounting. Old ledgers and budgets stay read-only."""
from contextlib import contextmanager
import fcntl,hashlib,json,os,time
from pathlib import Path
from training.m63_acquisition import _cpu_tree_seconds,_tree_bytes,_atomic_json
from training.m652_memory_guard_v1 import memory_tree_snapshot

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/m6_6_1'
E=ROOT/'docs/evidence/m6_6_1'
BUDGET=ROOT/'configs/m6_6_1/budget_v1.json'


def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def ref(path):
    path=Path(path).absolute()
    if path.resolve()!=path or not path.is_relative_to(ROOT):raise ValueError('Unaliased repository reference required')
    return dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path))


def checked(value):
    path=ROOT/value['path']
    if path.resolve()!=path.absolute()or not path.is_relative_to(ROOT)or ref(path)!=value:
        raise ValueError('Pinned artifact differs: '+value['path'])
    return path


def dump(path,value):
    with Path(path).open('x')as f:json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')


class Guard:
    CLOSURE_PHASES={'corpus_audit','sampler_audit','regression','finalize','preservation','reader_smoke'}
    def __init__(self,phase):
        if not phase.replace('_','').isalnum():raise ValueError('Literal phase required')
        self.phase=phase;self.budget=json.loads(BUDGET.read_text());self.identity=sha(BUDGET)
        self.started=time.monotonic();self.last=0;self.checks=0;self.peak=0
        self.key=str(os.getpid())+':'+Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
        self.output=E/(phase+'_resources.json')
        if self.output.exists():raise FileExistsError('Preserve previous phase receipt')
        self.guard(force=True)

    @contextmanager
    def ledger(self):
        if sha(BUDGET)!=self.identity:raise RuntimeError('Frozen budget changed')
        fd=os.open(BASE/'resources.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX);path=BASE/'resource_ledger.json'
            value=json.loads(path.read_text())if path.exists()else dict(budget_sha256=self.identity,CPU_processes={},network_bytes=0)
            if value['budget_sha256']!=self.identity:raise RuntimeError('Resource ledger budget differs')
            yield value;_atomic_json(path,value)
        finally:os.close(fd)

    def guard(self,force=False,final=False):
        if not force and time.monotonic()-self.last<1:return
        self.last=time.monotonic();b=self.budget
        cutoff=b['deadline_unix']-(0 if final or self.phase in self.CLOSURE_PHASES else b['final_closure_reserve_s'])
        if time.time()>cutoff:raise TimeoutError('M661 finite budget/reserve deadline')
        memory=memory_tree_snapshot();self.peak=max(self.peak,memory['tree_rss_bytes'])
        if(memory['tree_rss_bytes']>b['tree_RSS_cap_bytes']or memory['max_process_current_or_lifetime_HWM_bytes']>b['worker_RSS_cap_bytes']):raise MemoryError('M661 process/tree RSS limit')
        size=sum(_tree_bytes(p)for p in(BASE,E,ROOT/'configs/m6_6_1'))
        if size>b['new_storage_cap_bytes']or _tree_bytes(BASE/'tmp')>b['temporary_storage_cap_bytes']:raise RuntimeError('M661 storage cap')
        fs=os.statvfs(ROOT);free=fs.f_bavail*fs.f_frsize
        if free<b['free_SSD_floor_bytes']:raise RuntimeError('M661 SSD reserve floor')
        cpu=_cpu_tree_seconds()
        with self.ledger()as ledger:
            ledger['CPU_processes'][self.key]=max(cpu,ledger['CPU_processes'].get(self.key,0))
            if sum(ledger['CPU_processes'].values())+b['unmetered_small_helper_CPU_allowance_core_s']>b['CPU_core_seconds_cap']:raise RuntimeError('M661 cumulativeCPU cap')
            if ledger['network_bytes']!=0:raise RuntimeError('M661 permits no acquisition')
        self.checks+=1;self.observation=dict(CPU_core_s=cpu,wall_s=time.monotonic()-self.started,namespace_bytes=size,SSD_free_bytes=free,sampled_peak_tree_RSS_bytes=self.peak)

    def close(self,passed,**extra):
        self.guard(force=True,final=True)
        value=dict(kind='alice.m661.resource-receipt.v1',phase=self.phase,passed=passed,**self.observation,
                   checks=self.checks,network_bytes=0,GPU_used=False,model_training=False,**extra)
        dump(self.output,value);return value
