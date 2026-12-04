"""Conservative clean-cache allowance; no reclaim writes or resource-limit changes."""
from pathlib import Path
import time

GIB=1024**3
REVISION='clean-inactive-half-psi-events/v1'


def counters(text):
    return {line.split()[0]:int(line.split()[1]) for line in text.splitlines() if line.strip()}


def pressure(text):
    return {line.split()[0]:{k:float(v) for k,v in (part.split('=') for part in line.split()[1:])}
            for line in text.splitlines() if line.strip()}


def sample(root=Path('/sys/fs/cgroup')):
    current=int((root/'memory.current').read_text())
    limit=(root/'memory.max').read_text().strip()
    result=dict(epoch=time.time(),current=current,limit=None if limit=='max' else int(limit),
                stat={},events={},pressure={},telemetry_complete=False)
    try:
        result.update(stat=counters((root/'memory.stat').read_text()),
            events=counters((root/'memory.events').read_text()),
            pressure=pressure((root/'memory.pressure').read_text()))
        result['telemetry_complete']=all(k in result['stat'] for k in
            ('inactive_file','file','file_dirty','file_writeback','shmem','file_mapped')) and all(k in result['events'] for k in ('oom','oom_kill')) and all(k in result['pressure'] for k in ('some','full'))
    except (OSError,ValueError,IndexError):
        pass
    return result


def evaluate(value,baseline_events,previous=None,pressure_streak=0,admission=False,
             policy="conservative"):
    if policy not in ("conservative", "clean_inactive_file_v1"):
        raise ValueError(f"Unknown host memory policy: {policy}")
    limit=value['limit'];raw=None if limit is None else limit-value['current']
    stat=value.get('stat',{});credit=0;clean=0
    if value.get('telemetry_complete') and limit is not None:
        deductions=sum(stat.get(k,0) for k in ('file_dirty','file_writeback','shmem','file_mapped'))
        clean=max(0,min(stat['inactive_file'],stat['file'])-deductions)
        credit=min(clean//2,limit//4)
    psi=value.get('pressure',{});events=value.get('events',{})
    some=psi.get('some',{}).get('avg10',0);full=psi.get('full',{}).get('avg10',0)
    interval_full=interval_some=0.
    if previous and value['epoch']>previous['epoch']:
        elapsed=(value['epoch']-previous['epoch'])*1e6
        interval_full=max(0,psi.get('full',{}).get('total',0)-previous.get('pressure',{}).get('full',{}).get('total',0))*100/elapsed
        interval_some=max(0,psi.get('some',{}).get('total',0)-previous.get('pressure',{}).get('some',{}).get('total',0))*100/elapsed
    high=max(full,interval_full)>=5 or max(some,interval_some)>=20
    streak=pressure_streak+1 if high else 0
    delta={k:max(0,events.get(k,0)-baseline_events.get(k,events.get(k,0))) for k in ('oom','oom_kill','max','high')}
    conservative_headroom = None if raw is None else raw + credit
    # A bounded benchmark may count clean, cold file pages at full value.
    # The half-credit policy still applies if reclaim stalls or telemetry is incomplete.
    if (policy == "clean_inactive_file_v1" and value.get("telemetry_complete")
            and not high and not delta['oom'] and not delta['oom_kill']):
        credit = clean
    effective = None if raw is None else raw + credit
    reason=None
    if delta['oom'] or delta['oom_kill']:
        reason='cgroup_memory_pressure_oom_event'
    elif effective is not None and effective<16*GIB:
        reason='cgroup_memory_headroom_unreclaimable'
    elif high and (admission or streak>=3) and raw is not None and raw<32*GIB:
        reason='cgroup_memory_pressure_sustained'
    return dict(revision=REVISION if policy == 'conservative' else policy,
        conservative_headroom_bytes=conservative_headroom,raw_headroom_bytes=raw,clean_cache_credit_bytes=credit,
        effective_headroom_bytes=effective,event_delta=delta,pressure_streak=streak,
        interval_full_pct=interval_full,interval_some_pct=interval_some,
        psi_some_avg10=some,psi_full_avg10=full,reason=reason,
        telemetry_complete=value.get('telemetry_complete',False))


class MemoryGuard:
    def __init__(self, policy="conservative"):
        self.policy=policy
        first=sample();self.baseline=first['events'];self.previous=first;self.streak=0

    def check(self,admission=False):
        current=sample();result=evaluate(current,self.baseline,self.previous,self.streak,admission,self.policy)
        self.previous=current;self.streak=result['pressure_streak']
        return dict(result,sample=current)
