"""Run only via the standard project GPU guard. Clutter views share object-frame candidates."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    me = json.loads(Path(os.environ["DEXONOMY_PID_RECEIPT"]).read_text())
    if me["status"] != "PASS" or me["local_pid"] != os.getpid() or me["gpu_uuid"] != config["gpu_uuid"]:
        raise RuntimeError("GPU guard receipt required")
    import torch
    from batched_ik import SharpaIK
    from common import CKPT, TT, WORK, arrays, read, save, sha
    from scipy.spatial.transform import Rotation

    from DexGrasp.inference.predict import predict
    from DexGrasp.models.checkpoint import load_model

    assert torch.cuda.device_count() == 1 and "5090" in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    receipt = Path(os.environ["DEXONOMY_PID_RECEIPT"]).parent
    provenance = read(Path(os.environ["OUT"]) / "receipts/clouds.json")
    assert sha(CKPT) == provenance["weights"]
    assert sha(WORK / "bank.json") == provenance["index_sha"]
    cloud = np.load(WORK / "clouds.npy", mmap_mode="r")
    assert sha(WORK/"directions.npy")==provenance["directions"]
    directions=np.load(WORK/"directions.npy")
    device = torch.device("cuda:0")
    model, state = load_model(CKPT, device)
    print(
        "checkpoint",
        CKPT.name,
        state.get("step"),
        state.get("method"),
        model.cfg.condition_keys,
        flush=True,
    )
    assert model.cfg.optional_grasp_conditions and not model.cfg.use_scene and model.method == "fm"
    del state
    ik = SharpaIK(TT / "hand/hand_spec.json", device)
    check = ik.check()
    out = WORK / config["destination"]
    out.mkdir(exist_ok=True)
    batch = config["batch"]
    start = time.monotonic()
    done = 0
    valid = 0
    total = 0
    wave=config["wave"]
    for step in range(config["rank"], config["blocks"], config["size"]):
        first=step*32
        last=min(first+32, len(cloud))
        dest=out/f"{step:05d}.npz"
        if dest.exists():
            with np.load(dest) as x:
                assert x["fingerprint"].item()==config["fingerprint"] and x["offset"].item()==first
            continue
        packs=[]
        for i in range(first,last,batch):
            m=min(i+batch,last)
            n=m-i
            pts=torch.as_tensor(cloud[i:m].copy(),device=device)
            torch.manual_seed(510030000+wave*1000000+i)
            rays=torch.as_tensor(directions[i:m].copy(),device=device).reshape(-1,3)
            if wave:
                rays=torch.nn.functional.normalize(rays+torch.randn_like(rays)*.18,dim=1)
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                free=predict(model,dict(object_points=pts),candidates=320,steps=20)
                cone=predict(model,dict(object_points=pts.repeat_interleave(12,0),grasp_direction_cmd=rays),candidates=16,steps=20)
            predictions=torch.cat((free,cone.reshape(n,192,3,21,3)),dim=1).float()
            ctrl,fit,diag=ik.solve(predictions)
            assert np.isfinite(ctrl).all() and np.isfinite(diag).all() and np.isfinite(fit).all()
            for row in (0,len(ctrl)-1):
                c=ctrl[row,1]
                k=ik.hand.world_keypoints(Rotation.from_quat(c[3:7],scalar_first=True).as_matrix()@np.array(ik.hand.spec["official_from_grasp_rotation"]),c[:3],c[7:])
                assert np.max(abs(k-fit[row,1]))<2.e-6
            mask=(diag[:,:,0].max(1)<=.003)&(diag[:,:,2].max(1)<=.003)
            idx=np.flatnonzero(mask)
            packs.append((ctrl[idx],(idx%512).astype('i2'),diag[idx,:,0].max(1),mask.reshape(n,512).sum(1)))
        ctrl,number,error,counts=map(np.concatenate,zip(*packs))
        assert len(counts)==last-first and len(ctrl)==counts.sum()
        arrays(dest,fingerprint=config["fingerprint"],offset=first,ctrl=ctrl,number=number,error=error,ptr=np.r_[0,counts.cumsum()].astype('i4'))
        total+=len(counts)*512
        valid+=len(ctrl)
        done+=1
        print(step,first,last,valid,total,round(total/(time.monotonic()-start),2),flush=True)
    save(
        receipt / "fm.json",
        dict(
            fk=check,
            elapsed=time.monotonic() - start,
            accepted=valid,
            candidates=total,
            blocks=done,
            peak_bytes=torch.cuda.max_memory_allocated(),
            weights=provenance["weights"],
        ),
    )


if __name__ == "__main__":
    main()

