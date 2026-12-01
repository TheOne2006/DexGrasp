"""Freeze Objaverse and optional DGN floating deliveries using the official Dexonomy object lists."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from DexGrasp.geometry.frames import STAGE_ORDER
from DexGrasp.data.audit import official_test_objects
from DexGrasp.artifacts import sha256
from DexGrasp.data.formal_corpus import batched_fk
from DexGrasp.geometry.hand import URDFHand


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def ids_digest(ids):
    digest = hashlib.sha256()
    for item in ids:
        digest.update(item + b'\n')
    return digest.hexdigest()


def setup(hand_path):
    global hand, hand_hash
    hand = URDFHand(hand_path)
    hand_hash = sha256(hand_path)


def unpack(job):
    root, shard = job
    data = (root / shard['path']).read_bytes()
    assert len(data) == shard['bytes'] and hashlib.sha256(data).hexdigest() == shard['sha256']
    with h5py.File(io.BytesIO(data), 'r') as file:
        assert file.attrs['schema'] == 'sharpa-floating-three-targets-v2'
        assert tuple(json.loads(file.attrs['stage_order'])) == STAGE_ORDER
        assert file.attrs['hand_spec_sha256'] == hand_hash
        g, o = file['grasps'], file['observations']
        ids = list(g['candidate_id'][:])
        n = shard['records']
        assert len(ids) == n and ids_digest(ids) == shard['ids_sha256']
        index = g['observation_index'][:]
        cloud = o['object_points'][:]
        assert index.shape == (n,) and index.dtype == np.int64
        assert index.min() >= 0 and index.max() < len(cloud)
        key, rot, pos, q, d, h = [g[name][:] for name in ('keypoints_gt','R','t','q','grasp_direction_cmd','h32')]
        for values, shape in [(cloud,(len(cloud),1024,3)),(key,(n,3,21,3)),(rot,(n,3,3,3)),
                              (pos,(n,3,3)),(q,(n,3,22)),(d,(n,3)),(h,(n,1))]:
            assert values.shape == shape and values.dtype == np.float32 and np.isfinite(values).all()
        assert (h >= 0).all() and np.allclose(rot[:,1,:,1], d, atol=2e-5)
        assert np.allclose(rot.swapaxes(-1,-2) @ rot, np.eye(3), atol=2e-5) and np.allclose(np.linalg.det(rot), 1, atol=2e-5)
        err = 0.
        for lo in range(0,n,256):
            sl = slice(lo, lo+256)
            local = batched_fk(hand, q[sl].reshape(-1,22)).reshape(key[sl].shape)
            world = local @ rot[sl].swapaxes(-1,-2) + pos[sl,:,None,:]
            err = max(err, float(np.abs(world-key[sl]).max()))
        assert err < 2e-6, (shard['path'], err)
        scenes, views = o['scene_id'].asstr()[:], o['view_id'].asstr()[:]
        unique, first = np.unique(index, return_index=True)
        assert np.array_equal(unique, np.arange(len(cloud)))
        names = []
        for oi, gi in enumerate(first):
            meta = json.loads(g['metadata_json'][int(gi)])
            scene = read(root / meta['scene_ref'])
            assert scene['scene_id'] == scenes[oi] and scene['catalog_object_id'] == meta['source_metadata']['scene']['catalog_object_id']
            names.append(scene['catalog_object_id'])
        centers = cloud.mean(1,dtype=np.float64).astype('f4')
        return ids, index, list(zip(names, scenes, views)), (cloud-centers[:,None])/.2, (key-centers[index,None,None])/.2, d, h, err


def pack(chain_path, official_root, out, workers, dgn_root=None):
    chain = read(chain_path)
    official, official_hash = official_test_objects(official_root)
    releases = ['objaverse_5k']
    versions = [dict(v, release='objaverse_5k') for v in chain['versions']]
    total = chain['unique_candidate_ids']
    if dgn_root is not None:
        releases.insert(0, 'DGN_5k')
        complete = read(dgn_root/'GEOMETRY_COMPLETE.json')
        versions.insert(0, dict(release='DGN_5k',records=complete['records'],
                                candidate_ids_sha256=complete['unique_ids_sha256'],
                                data_v2=dict(path=str(dgn_root/'manifest.json'),sha256=complete['manifest_sha256'])))
        total += complete['records']
    official_splits = {}
    train_hashes = {}
    for release in releases:
        lists = official_root/release/'valid_split'
        training, testing = set(read(lists/'train.json')), set(read(lists/'test.json'))
        assert not training & testing and training | testing == set(read(lists/'all.json'))
        assert not training & official
        official_splits[release] = (training, testing)
        train_hashes[release] = sha256(lists/'train.json')
    train = set.union(*(pair[0] for pair in official_splits.values()))
    test = set.union(*(pair[1] for pair in official_splits.values()))
    out.mkdir(parents=True, exist_ok=False)
    records = {}
    def allocate(name, shape, dtype):
        # Populate in RAM, then publish each array sequentially on the team filesystem.
        a = np.empty(shape, dtype=dtype)
        records[name] = a
        return a
    ks = allocate('keypoints_gt',(total,3,21,3),'f4')
    directions = allocate('grasp_direction_cmd',(total,3),'f4')
    gaps = allocate('h32',(total,1),'f4')
    obs = allocate('observation_index',(total,),'i4')
    ids, clouds, names, lookup = [], [], [], {}
    cursor, max_err = 0, 0.
    provenance = []
    for version in versions:
        training, testing = official_splits[version['release']]
        manifest_path = (chain_path.parent/version['data_v2']['path']).resolve()
        source = manifest_path.parent
        assert sha256(manifest_path) == version['data_v2']['sha256']
        m = read(manifest_path)
        assert m['geometry_complete'] and m['published_records'] == m['planned_records'] == version['records']
        if not (out/'hand').exists():
            shutil.copytree(source/'hand',out/'hand')
        for name in ('hand_spec.json','diagnostic_hand.urdf'):
            assert sha256(source/'hand'/name) == sha256(out/'hand'/name)
        start = cursor
        with ProcessPoolExecutor(workers, initializer=setup, initargs=(out/'hand/hand_spec.json',)) as pool:
            for lo in range(0,len(m['shards']),128):
                entries = m['shards'][lo:lo+128]
                for e, result in zip(entries, pool.map(unpack, ((source,e) for e in entries)), strict=True):
                    cand, index, entries_obs, points, k, d, h, err = result
                    assert e['ordinal_start'] == cursor-start and e['ordinal_end_exclusive'] == cursor-start+len(cand)
                    mapping = []
                    for (oid,sid,view), cloud in zip(entries_obs,points,strict=True):
                        assert oid in training or oid in testing
                        item = (oid,sid,view,hashlib.sha256(cloud).digest())
                        if item not in lookup:
                            lookup[item] = len(names)
                            names.append(oid)
                            clouds.append(cloud.copy())
                        mapping.append(lookup[item])
                    sl = slice(cursor, cursor+len(cand))
                    obs[sl] = np.asarray(mapping)[index]
                    ks[sl], directions[sl], gaps[sl] = k, d, h
                    ids.extend(cand)
                    max_err = max(max_err, err)
                    cursor += len(cand)
                if lo % 512 == 0:
                    print(source.name, lo+len(entries), '/', len(m['shards']), cursor, flush=True)
        assert cursor-start == version['records']
        assert ids_digest(sorted(ids[start:])) == version['candidate_ids_sha256']
        provenance.append(dict(release=version['release'], manifest=str(manifest_path),sha256=version['data_v2']['sha256'],
                               records=cursor-start,global_offset=start,shards=len(m['shards'])))
    ids.sort()
    assert cursor == total and all(a != b for a,b in zip(ids,ids[1:]))
    source_identity = dict(chain=str(chain_path),chain_sha256=sha256(chain_path),versions=provenance,sorted_ids_sha256=ids_digest(ids))
    del ids
    pts = allocate('object_points',(len(clouds),1024,3),'f4')
    for i, c in enumerate(clouds):
        pts[i] = c
    oid = allocate('observation_object_id',(len(names),),np.asarray(names).dtype)
    oid[:] = names
    held = np.array([name in test for name in names])[obs]
    splits = {}
    for label, mask in [('test',held),('train',~held)]:
        rows = np.flatnonzero(mask)
        allocate(label+'_rows', rows.shape, 'i8')[:] = rows
        splits[label] = dict(array=label+'_rows', count=len(rows))
    object_sets = {s:sorted(set(names)&group) for s,group in [('train',train),('test',test)]}
    counts = dict(zip(*np.unique(obs, return_counts=True)))
    per_object = Counter()
    for idx,num in counts.items():
        per_object[names[idx]] += int(num)
    specs = {}
    for name,arr in records.items():
        path = out/(name+'.npy')
        np.save(path, arr, allow_pickle=False)
        specs[name] = dict(path=path.name,shape=arr.shape,dtype=arr.dtype.str,bytes=path.stat().st_size,sha256=sha256(path))
    samples = {s:meta['count'] for s,meta in splits.items()}
    save(out/'split_protocol.json',dict(schema='dexgrasp-official-split-v2',rule='Exact membership in source release Dexonomy official train/test lists by catalog_object_id',
         official_test_sha256=official_hash,official_train_sha256=train_hashes,samples=samples,objects=len(set(names)),
         object_counts={s:len(group) for s,group in object_sets.items()},test_objects=object_sets['test'],train_objects=object_sets['train'],
         audit=dict(full_fk=True,rows=total,unique_candidate_ids=total,max_fk_error_m=max_err,train_official_overlap=0),counts_per_object=per_object))
    save(out/'source_manifest.json',source_identity)
    save(out/'packed.json',dict(schema='dexgrasp-packed-v1',split_status='official_object_ids_v2',coord_scale_m=.2,stage_order=STAGE_ORDER,
        samples=total,source_identity=source_identity,splits=splits,arrays=specs,target=dict(array='keypoints_gt'),
        hand_spec_sha256=sha256(out/'hand/hand_spec.json'),hand_urdf_sha256=sha256(out/'hand/diagnostic_hand.urdf'),
        split_protocol_sha256=sha256(out/'split_protocol.json'),condition=dict(object_points=dict(array='object_points',index='observation_index'),
        grasp_direction_cmd=dict(array='grasp_direction_cmd'),h32=dict(array='h32'))))
    print('complete', samples, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('chain','official-root','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--workers',type=int,default=20)
    p.add_argument('--dgn-root',type=Path,help='Completed DGN Floating data-v2/v1 release')
    args = p.parse_args()
    pack(args.chain.resolve(),args.official_root,args.out,args.workers,args.dgn_root.resolve() if args.dgn_root else None)
