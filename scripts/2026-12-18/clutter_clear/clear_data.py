"""Clear60 inputs are rebuilt from the surviving slots at their current poses."""
from common import sha,read,save,arrays
import os,time,json,functools,hashlib,sys,importlib.util
from pathlib import Path
import numpy as np
from partitions import filename
B=Path(os.environ['CLEAR30']);V=Path(os.environ['V2']);O=Path(os.environ['O'])
ARMS=('Random','Visibility','E2-Max','E2-Mean10')
CONFIG=read(B/'config.json')
SCENES=read(Path(CONFIG['scenes']))
assert SCENES and len({s['scene_id'] for s in SCENES})==len(SCENES)
FIRST=[next(x for x in SCENES if x['recipe']==r) for r in dict.fromkeys(x['recipe'] for x in SCENES)]
def asset(p):
    return hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m
def module(which):
    return importlib.import_module({"physics-23": "physics23", "policy-27": "policy27"}[which])
def seed(domain,sid,step,slot=0):
    return int(np.random.SeedSequence([42,domain,sid,step,slot]).generate_state(1,dtype=np.uint64)[0])&((1<<63)-1)
def scene_for(meta):
    i=meta['scene_id']
    scene=json.loads((V/'scenes'/(filename(i)+'.jsonl')).read_text().splitlines()[i%50])
    assert scene['split']=='internal' and scene['id']==i and all(scene[k]==meta[k] for k in ('assets','n','recipe'))
    return scene
@functools.lru_cache(1)
def catalog():return read(V/'assets/catalog.json')
@functools.lru_cache(96)
def surface(key):
    import pack
    return pack.surface(catalog()[str(key)])
class Observation:
    def __init__(self,scene):
        import pack
        self.sid=scene['id'];self.local=[surface(a) for a in scene['assets']]
        self.floor=pack.combine_meshes([pack.containers.triangles(g) for g in pack.containers.solids(scene['bin'])])
    def batch(self,poses,active,slots,step):
        import pack
        world={k:(pack.transform(self.local[k][0],poses[k]),self.local[k][1]) for k in np.flatnonzero(active)}
        batch=[]
        for j in slots:
            assert active[j]
            v,f=pack.combine_meshes([self.floor]+[w for k,w in world.items() if k!=j])
            q=poses[j]
            env=((v-q[:3])@pack.rotation(q[3:]).as_matrix(),f)
            rng=np.random.default_rng([1312,self.sid,int(j)]+([step] if step else []))
            r=pack.sample_observation(self.local[j],env,rng)
            batch.append(np.stack((r['object_points'],r['scene_points'][r['scene_mask']==0][:1024])))
        result=np.stack(batch)
        assert result.shape==(len(slots),2,1024,3) and result.dtype==np.float32 and np.isfinite(result).all()
        return result
if __name__=='__main__':
    import h5py,pack
    for m in FIRST:
        s=scene_for(m);o=Observation(s);p=np.array(s['settled']);active=np.ones(s['n'],bool)
        a=o.batch(p,active,np.arange(len(p)),0)
        with h5py.File(V/'shards'/(filename(s['id'])+'.h5')) as h:
            g=h['observations']
            for j in range(len(p)):
                r=s['observation_begin']+j
                assert np.array_equal(g['object_points'][r],a[j,0])
                assert np.array_equal(g['scene_points'][r][g['scene_mask'][r]==0][:1024],a[j,1])
        if len(p)<2:continue
        b=o.batch(p,active,[0],1)
        assert not np.array_equal(b,a[:1]) and np.array_equal(b,o.batch(p,active,[0],1))
        p[1,0]+=.02;c=o.batch(p,active,[0],1)
        assert np.array_equal(c[:,0],b[:,0]) and not np.array_equal(c[:,1],b[:,1])
        active[1]=False;d=o.batch(p,active,[0],1);p[1,0]-=.1
        assert not np.array_equal(d[:,1],c[:,1]) and np.array_equal(d,o.batch(p,active,[0],1))
        print('PASS',s['id'],s['recipe'],len(p),asset(a))
