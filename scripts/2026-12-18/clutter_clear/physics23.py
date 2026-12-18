"""Continuous Clear60 physics. Inputs and outputs retain original clutter-v2 slot numbers."""
import ctypes as ct
import functools
import json
import os
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from containers import outline
from playback import command_path, LABELS, Replay
from world import controllers, transform
from DexGrasp.envs.sharpa_control import configure_sharpa, EFFORT

HERE=Path(__file__).resolve().parent
V=Path(os.environ['V2'])
NATIVE=Path(os.environ['CLEAR_NATIVE'])
OLD=NATIVE/'replay.so'
STATE=mj.mjtState.mjSTATE_INTEGRATION
P=ct.c_void_p
I=ct.c_int
def ptr(x): return x.ctypes.data

@functools.lru_cache(maxsize=1)
def assets():
    import engine
    from DexGrasp.geometry.hand import URDFHand
    # engine.keys is the FK used by the benchmark's entry-height formula.
    engine.hand=URDFHand(V/'hand/hand_spec.json')
    engine.frame=np.array(engine.hand.spec['official_from_grasp_rotation'])
    return json.loads((V/'assets/catalog.json').read_text()),engine

@functools.lru_cache(maxsize=1)
def kernel():
    lib=ct.CDLL(str(NATIVE/'clear_kernel.so'))
    assert lib.check_version() and mj.__version__=='4.1.0'
    lib.clear_lift.argtypes=[P,P,P,P,I,P,I,I,I,ct.c_double,P,P,P,P,P,P]
    lib.clear_advance.argtypes=[P,P,P,I,I]
    lib.read_audit.argtypes=[P]
    lib.old_lift.argtypes=[P,P,P,P,I,I,P,P,I,I,I,ct.c_double,P,I,P,P,P,P,I]
    return lib

def outside(vertices, poly, flare):
    if vertices[:,2].max()<-.0025: return True
    delta=np.roll(poly,-1,axis=0)-poly
    normals=np.stack([delta[:,1],-delta[:,0]],axis=1)
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    bounds=(poly*normals).sum(axis=1)*(1+flare)
    return bool(((vertices[:,:2]@normals.T-bounds).min(axis=0)>.0025).any())

class Continuous:
    def __init__(self,scene):
        self.scene=scene
        cat,self.engine=assets()
        items=[cat[str(i)] for i in scene['assets']]
        self.base=Replay(scene,items,V/'assets/objects',V/'assets/sharpa/right_kp.xml',OLD)
        self.m,self.d=self.base.m,self.base.d
        self.library=kernel()
        configure_sharpa(self.m,'hand-')
        names=[self.m.joint(int(j)).name.removeprefix('hand-') for j in self.m.actuator_trnid[:,0]]
        assert names==self.engine.hand.spec['joint_order']
        caps=np.array([EFFORT[n] for n in names])
        assert np.array_equal(self.m.actuator_forcerange,np.stack([-caps,caps],axis=1))
        assert np.all(self.m.jnt_limited[self.m.actuator_trnid[:,0]]) and not self.m.actuator_ctrllimited.any()
        assert np.array_equal(self.m.opt.gravity,[0,0,-9.8]) and self.m.opt.timestep==.004
        assert not (self.m.opt.enableflags & int(mj.mjtEnableBit.mjENBL_SPECULATIVE))
        self.n=len(items)
        self.active=np.ones(self.n,dtype=bool)
        self.display=self.base.obj.copy()
        self.collision=self.m.geom_contype.copy(),self.m.geom_conaffinity.copy()
        self.hand_mask=self.base.cls==-2
        self.objdata=self.d.qpos[29:].reshape(self.n,7)
        self.offsets=np.array([0,*np.cumsum([len(h) for h in self.base.hulls])],dtype=np.int32)
        self.vertices=np.ascontiguousarray(np.concatenate(self.base.hulls))
        self.poly=outline(scene['bin'])
        self.objdata[:]=self.display
        self.turn=0
        self.fault=False
        self._park_hand()
        mj.mj_forward(self.m,self.d)

    def _mask(self,mask,enabled):
        self.m.geom_contype[mask]=self.collision[0][mask] if enabled else 0
        self.m.geom_conaffinity[mask]=self.collision[1][mask] if enabled else 0

    def _hand(self,x):
        self.d.qpos[:29]=x
        self.d.qvel[:28]=0
        self.d.qacc_warmstart[:28]=0
        self.d.ctrl[:]=x[7:]
        self.d.mocap_pos[0]=x[:3]
        self.d.mocap_quat[0]=x[3:7]

    def _park_hand(self):
        self._mask(self.hand_mask,False)
        self._hand(np.r_[0.,0.,3.,1.,0.,0.,0.,np.zeros(22)])

    def _deactivate(self,j):
        self.display[j]=self.objdata[j]
        self.active[j]=False
        self._mask(self.base.cls==j+1,False)
        self.m.body_gravcomp[self.m.body(f'obj{j}').id]=1
        self.objdata[j]=[5+j,0,0,1,0,0,0]
        self.d.qvel[28+6*j:34+6*j]=0
        self.d.qacc_warmstart[28+6*j:34+6*j]=0

    def state(self):
        vec=np.empty(mj.mj_stateSize(self.m,STATE))
        mj.mj_getState(self.m,self.d,vec,STATE)
        poses=self.display.copy()
        poses[self.active]=self.objdata[self.active]
        return dict(poses=poses,active=self.active.copy(),integration=vec,turn=np.array(self.turn),
                    scene_id=np.array(self.scene['id']),fault=np.array(self.fault))

    def restore(self,s):
        if int(s['scene_id'])!=self.scene['id']: raise ValueError('Scene mismatch')
        self.turn=int(s['turn']);self.fault=bool(s['fault'])
        self.display[:]=s['poses'];self.active[:]=s['active']
        self._mask(self.hand_mask,False)
        for j,enabled in enumerate(self.active):
            self._mask(self.base.cls==j+1,enabled)
            self.m.body_gravcomp[self.m.body(f'obj{j}').id]=int(not enabled)
        mj.mj_setState(self.m,self.d,s['integration'],STATE)
        mj.mj_forward(self.m,self.d)
        mj.mj_setState(self.m,self.d,s['integration'],STATE)

    def paths(self,j,ctrl):
        if not self.active[j]: raise ValueError('Inactive slot')
        if ctrl.shape!=(3,29) or not np.isfinite(ctrl).all() or np.any(np.linalg.norm(ctrl[:,3:7],axis=1)<1e-10):
            raise ValueError('Invalid three-frame controls')
        pose=self.objdata[j]
        world=controllers(ctrl,pose)
        pre_local=self.engine.keys(ctrl[None])[0,0]
        low=transform(pre_local,pose)[:,2].min()
        if self.turn==0:
            top=self.scene['physics']['top'];bottom=self.scene['physics']['min_z'][j]
        else:
            # The frozen layout uses collision vertices for top and min_z.
            clouds=[transform(self.collision_vertices[k],self.objdata[k]) for k in np.flatnonzero(self.active)]
            top=max(x[:,2].max() for x in clouds)
            bottom=transform(self.collision_vertices[j],pose)[:,2].min()
        entry=float(max(.08,max(self.base.rim,top)+.088-low))
        lift=float(max(.115,self.base.rim+.052-bottom))
        return world,entry,lift

    @functools.cached_property
    def collision_vertices(self):
        from world import vertices
        cat,_=assets()
        return vertices([cat[str(k)] for k in self.scene['assets']],V/'assets/objects')

    def _advance(self,x,steps,phase):
        if self.library.clear_advance(self.m._address,self.d._address,ptr(x),steps,phase):
            raise ArithmeticError('nonfinite, MuJoCo warning, or Sharpa C force audit')

    def _retreat(self,pre,entry_z,log):
        start=np.r_[self.d.mocap_pos[0],self.d.mocap_quat[0],self.d.ctrl]
        opened=start.copy();opened[7:]=pre[7:]
        high=opened.copy();high[2]=max(entry_z,start[2]+.08)
        for a,b,count,phase in [(start,opened,20,1),(opened,high,max(15,int(np.ceil((high[2]-opened[2])/.007))),2)]:
            for i in range(1,count+1):
                f=i/count;cmd=a+(b-a)*(f*f*(3-2*f))
                self._advance(cmd,5,phase)
                log(phase,cmd)

    def _settle(self,fallen,log):
        park=np.r_[self.d.mocap_pos[0],self.d.mocap_quat[0],self.d.ctrl]
        for window in range(13):
            baseline=None;linear=angular=0.
            initial_mask=self.active.copy()
            for _ in range(6):
                if not self.active.any():return window+1
                self._advance(park,10,3)
                mj.mj_forward(self.m,self.d)
                log(3,park)
                changed=False
                for j in np.flatnonzero(self.active):
                    p=self.objdata[j]
                    if outside(transform(self.collision_vertices[j],p),self.poly,self.scene['bin'].get('flare',0)):
                        fallen.append(int(j));self._deactivate(j);changed=True
                if changed:log(3,park)
                live=self.active
                if not live.any():return window+1
                if not np.array_equal(initial_mask,live):
                    mj.mj_forward(self.m,self.d);break
                curr=self.objdata[live]
                if baseline is None:baseline=curr.copy()
                vel=self.d.qvel[28:].reshape(-1,6)[live]
                linear=max(linear,float(np.linalg.norm(vel[:,:3],axis=1).max()))
                angular=max(angular,float(np.linalg.norm(vel[:,3:],axis=1).max()))
            else:
                drift=np.linalg.norm(curr[:,:3]-baseline[:,:3],axis=1).max()
                tilt=np.rad2deg(2*np.arccos(np.abs((curr[:,3:]*baseline[:,3:]).sum(1)).clip(0,1))).max()
                if linear<.012 and angular<.24 and drift<.0018 and tilt<1.5:return window+1
        raise ArithmeticError('settling exceeded 13 windows')

    def step(self,slot,ctrl):
        if self.fault:raise RuntimeError('Prior unresolved dynamics')
        j=int(slot)
        if not 0<=j<self.n or not self.active[j]:raise ValueError('Invalid active slot')
        initial=self.state();start=time.perf_counter()
        info=dict(status='unknown',reason='',removed=None,fallen=[],multi=False,timings={})
        rows=[];phases=[];controls=[];times=[];masks=[];hand_visible=[];fault_data={}
        def log(phase,cmd):
            rows.append(self.d.qpos.copy());phases.append(phase);controls.append(cmd.copy())
            times.append(self.d.time);masks.append(self.active.copy());hand_visible.append(phase!=3)
        z=np.zeros((self.n,9));audit=np.zeros((22,11))
        self.library.clear_audit()
        try:
            world,entry,lift=self.paths(j,np.asarray(ctrl))
            cmd,timing=command_path(world,entry,lift)
            info.update(entry=entry,lift=lift,timing=timing.tolist())
            self._mask(self.hand_mask,True);self._hand(cmd[0]);mj.mj_forward(self.m,self.d)
            frames=np.empty((len(cmd),self.m.nq));written=np.zeros(1,np.int32);picked=np.full(1,-1,np.int32)
            t=time.perf_counter()
            start_time=self.d.time
            code=self.library.clear_lift(self.m._address,self.d._address,ptr(self.base.cls),ptr(self.active),
                j,ptr(cmd),len(cmd),int(timing[0]),int(timing[2]),self.base.rim,ptr(self.vertices),
                ptr(self.offsets),ptr(z),ptr(frames),ptr(written),ptr(picked))
            info['timings']['lift_s']=time.perf_counter()-t
            rows.extend(frames[:written[0]]);phases.extend([0]*int(written[0]));controls.extend(cmd[:written[0]])
            times.extend(start_time+.020*np.arange(written[0]))
            masks.extend([self.active.copy()]*int(written[0]));hand_visible.extend([True]*int(written[0]))
            if code==1 or code not in range(len(LABELS)): raise ArithmeticError('lift fault or torque audit')
            info.update(reason=LABELS[code],multi=code==8,code=int(code))
            if code==0:self._deactivate(int(picked[0]))
            t=time.perf_counter()
            if code!=0:self._retreat(world[0],cmd[0,2],log)
            info['timings']['retreat_s']=time.perf_counter()-t
            self._park_hand();mj.mj_forward(self.m,self.d)
            log(3,np.r_[self.d.mocap_pos[0],self.d.mocap_quat[0],self.d.ctrl])
            t=time.perf_counter()
            info['settle_windows']=self._settle(info['fallen'],log) if self.active.any() else 0
            info['timings']['settle_s']=time.perf_counter()-t
            self.turn+=1
            info.update(status='success' if code==0 else 'failure',removed=int(picked[0]) if code==0 else None)
        except (ValueError,ArithmeticError,RuntimeError) as exc:
            info.update(reason=str(exc),fallen=[],removed=None,status='unknown')
            fault_data=dict(fault_qpos=self.d.qpos.copy(),fault_qvel=self.d.qvel.copy(),fault_time_s=np.array(self.d.time),
                            fault_active=self.active.copy(),fault_warnings=self.d.warning.number.copy())
            self.restore(initial);self.fault=True
        self.library.read_audit(ptr(audit))
        info['timings']['total_s']=time.perf_counter()-start
        info['torque_checks']=int(audit[:,0].sum())
        trace=dict(**fault_data,time_s=np.maximum.accumulate(np.array(times)),active=np.array(masks,dtype=bool).reshape(-1,self.n),
                   hand_active=np.array(hand_visible,dtype=bool),qpos=np.asarray(rows).reshape(-1,self.m.nq),phase=np.asarray(phases,dtype='i1'),
                   command=np.asarray(controls).reshape(-1,29),metrics=z,torque=audit)
        return info,trace

def create(scene):
    return Continuous(scene)

def benchmark(scene,slot,ctrl):
    sim=create(scene)
    world,entry,lift=sim.paths(slot,np.asarray(ctrl))
    ref=sim.base
    execute=ref.lib.execute
    def measure(prefix):
        lib=sim.library
        lib.old_lift.argtypes=execute.argtypes
        class Prefix:
            def execute(self,*args):return lib.old_lift(*args)
        orig=ref.lib
        if prefix:ref.lib=Prefix()
        try:
            t=time.perf_counter()
            code,metrics,axes,phase,frames=ref.execute(slot,world,entry,lift)
            return dict(seconds=time.perf_counter()-t,code=int(code),frames=len(frames),axes=axes.tolist())
        finally:ref.lib=orig
    return dict(old_to_lift=measure(True),old_including_six=measure(False))
