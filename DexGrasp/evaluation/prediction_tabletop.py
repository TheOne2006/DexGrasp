"""Bounded prediction batches over the shared Tabletop physics implementation."""
from pathlib import Path
import hashlib
import json
import time
from .prediction_eval import candidate_data

def _source_identity():
    from DexGrasp.data.generation.provenance import runtime_hashes
    return runtime_hashes(Path(__file__).resolve().parents[2], worker="prediction_worker.py")

def _atomic_json(path, value):
    from DexGrasp.envs.tabletop.protocol import serial
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    with temporary.open('w') as stream:
        json.dump(value, stream, default=serial, allow_nan=False)
        stream.flush()
        import os
        os.fsync(stream.fileno())
    temporary.replace(path)


def _tabletop_results(report, entries):
    """Linear-time demultiplexing; simulation errors are missing measurements."""
    slides = {r['candidate_id']: r for r in report['slide']}
    combined = {r['candidate_id']: r for r in report['combined']}
    directions = {}
    for row in report['directions']:
        directions.setdefault(row['candidate_id'], []).append(row)
    errors = {r['source_name']: r for r in report.get('simulation_errors', [])}
    results = []
    for entry in entries:
        name = entry['id']
        result = dict(id=name, physical_success=None, collision_free=None)
        if name in errors:
            result.update(status='simulation_error', reason=errors[name])
        else:
            passed = bool(combined[name]['passes'])
            result.update(status='success' if passed else 'failure', physical_success=passed,
                metrics=dict(slide=[slides[name]], direction_results=directions.get(name, []),
                             combined=[combined[name]]))
        results.append(result)
    return results


def evaluate(request, *, backend='cpu', batch_size=64, scene_batch_size=8,
             candidate_chunk_size=1024, checkpoint_dir=None, capacities=None,
             progress=None):
    """Bounded scene banks and candidate chunks over the native Tabletop runtime.

    Each scene is compiled/hashed once. Output order/IDs and failed candidates are
    preserved; reordering affects scheduling only. Checkpoints bind inputs,
    compiled models, runtime source, versions and execution settings.
    """
    if backend not in ('cpu', 'warp') or min(batch_size, scene_batch_size, candidate_chunk_size) < 1:
        raise ValueError('backend and positive batch/chunk sizes required')
    if not request['candidates']:
        raise ValueError('empty candidate set')
    if request['protocol'] != 'tabletop':
        raise ValueError('bounded Tabletop evaluator requires tabletop')
    import importlib.metadata
    from DexGrasp.envs.runtime import check_cpu_runtime, require_mixed_warp
    from DexGrasp.envs.tabletop.protocol import make_host, evaluate as tabletop_evaluate, digest, Protocol
    check_cpu_runtime()
    if backend == 'warp':
        require_mixed_warp()
    started = time.perf_counter()
    sources = _source_identity()
    versions = {n: importlib.metadata.version(n) for n in
        (('numpy','scipy','mujoco','mujoco-warp','warp-lang') if backend == 'warp' else ('numpy','scipy','mujoco'))}
    hand_hash = hashlib.sha256(Path(request['hand_xml']).read_bytes()).hexdigest()
    identity = dict(schema='prediction-tabletop-chunks/v2', backend=backend,
        policy=vars(Protocol()), decoded_sha256=request['decoded_sha256'],
        joint_names=request['joint_names'], control_source=request['control_source'],
        sources=sources, versions=versions, hand_xml_sha256=hand_hash,
        batch_size=batch_size, capacities=capacities or {})
    rows, groups = [], {}
    for i, row in enumerate(request['candidates']):
        result = {k: row[k] for k in ('sample_index','candidate_index')}
        result.update(physical_success=None, collision_free=None, status='invalid_input')
        rows.append(result)
        if row.get('invalid_reason'):
            result['reason'] = row['invalid_reason']
        else:
            groups.setdefault(row['scene'], []).append(i)
    paths = list(groups)
    finished = sum('reason' in r for r in rows)
    runtime = dict(host_model_builds=0, bank_builds=0, evaluated_chunks=0,
                   reused_chunks=0, max_live_scenes=0, max_chunk_candidates=0,
                   graph_hits=0, graph_builds=0, workspace_hits=0, workspace_builds=0)
    timing = dict(host_build_s=0., prepare_s=0., physics_s=0.)
    for offset in range(0, len(paths), scene_batch_size):
        hosts, indices, inventory = [], {}, []
        before = time.perf_counter()
        for path in paths[offset:offset + scene_batch_size]:
            try:
                host = make_host(path, request['hand_xml'])
            except (ValueError, KeyError, OSError) as exc:
                for i in groups[path]: rows[i]['reason'] = str(exc)
                finished += len(groups[path])
                continue
            indices[path] = len(hosts)
            hosts.append(host)
            runtime['host_model_builds'] += 1
            for i in groups[path]:
                rows[i].update(model_sha256=host.tabletop_identity['model_sha256'],
                               scene_sha256=host.tabletop_identity['scene_sha256'])
            inventory.extend(groups[path])
        timing['host_build_s'] += time.perf_counter() - before
        runtime['max_live_scenes'] = max(runtime['max_live_scenes'], len(hosts))
        factory = None
        try:
            for off in range(0, len(inventory), candidate_chunk_size):
                before = time.perf_counter()
                entries, host_indices = [], []
                for i in inventory[off:off + candidate_chunk_size]:
                    row = request['candidates'][i]
                    index = indices[row['scene']]
                    try:
                        data = candidate_data(row, request['joint_names'], hosts[index])
                    except (ValueError, KeyError, OSError) as exc:
                        rows[i]['reason'] = str(exc)
                        finished += 1
                        continue
                    entries.append(dict(id=str(i), data=data))
                    host_indices.append(index)
                timing['prepare_s'] += time.perf_counter() - before
                if not entries: continue
                runtime['max_chunk_candidates'] = max(runtime['max_chunk_candidates'], len(entries))
                chunk_identity = dict(identity, models=[h.tabletop_identity for h in hosts],
                                      entries=entries, host_indices=host_indices)
                cache_key = digest(chunk_identity) if checkpoint_dir else None
                cache_path = Path(checkpoint_dir) / (cache_key + '.json') if checkpoint_dir else None
                if cache_path is not None and cache_path.exists():
                    saved = json.loads(cache_path.read_text())
                    if (saved['identity_sha256'] != cache_key or
                            saved['results_sha256'] != digest(saved['results']) or
                            [r['id'] for r in saved['results']] != [e['id'] for e in entries]):
                        raise ValueError('prediction chunk checkpoint mismatch')
                    completed = saved['results']
                    runtime['reused_chunks'] += 1
                else:
                    if backend == 'warp' and factory is None:
                        from DexGrasp.envs.tabletop.warp import WarpFactory
                        factory = WarpFactory(hosts, capacities=capacities, reuse=True)
                        runtime['bank_builds'] += 1
                    before = time.perf_counter()
                    try:
                        report = tabletop_evaluate(entries, hosts, host_indices, backend=backend,
                            batch_size=batch_size, factory=factory, capacities=capacities)
                        completed = _tabletop_results(report, entries)
                        del report  # Full continuation states stay bounded to this completed chunk.
                    except (ValueError, RuntimeError) as exc:
                        # Failed batches remain unmeasured, never converted to physical failures.
                        completed = [dict(id=e['id'],status='simulation_error',physical_success=None,
                                          collision_free=None,reason=str(exc)) for e in entries]
                        if factory is not None: factory.release_execution()
                    timing['physics_s'] += time.perf_counter() - before
                    runtime['evaluated_chunks'] += 1
                    if cache_path is not None and not any(r['status']=='simulation_error' for r in completed):
                        # Normalize NumPy values before hashing the JSON representation.
                        from DexGrasp.envs.tabletop.protocol import serial
                        completed = json.loads(json.dumps(completed, default=serial, allow_nan=False))
                        _atomic_json(cache_path, dict(identity_sha256=cache_key, results=completed,
                                                     results_sha256=digest(completed)))
                for result in completed:
                    values = dict(result)
                    i = int(values.pop('id'))
                    rows[i].update(values)
                finished += len(completed)
                if progress:
                    progress(dict(completed=finished,
                                  candidates=len(rows), elapsed_s=time.perf_counter()-started,
                                  runtime=dict(runtime)))
        finally:
            if factory is not None:
                for key in ('graph_hits','graph_builds','workspace_hits','workspace_builds'):
                    runtime[key] += factory.stats.get(key, 0)
                factory.release_execution()
                del factory
        # Release compiled models before preparing the next bank.
        hosts.clear()
        host = None
    measured = sum(r['physical_success'] is not None for r in rows)
    successes = sum(r['physical_success'] is True for r in rows)
    elapsed = time.perf_counter() - started
    return dict(schema='dexgrasp-physics-result/v1', decoded_sha256=request['decoded_sha256'],
        protocol='tabletop-noslip0/v3', contact_policy=vars(Protocol()), backend=backend,
        **({'selection_sha256': request['selection_sha256']} if 'selection_sha256' in request else {}),
        control_source=request['control_source'], results=rows,
        counts={s: sum(r['status']==s for r in rows) for s in ('success','failure','invalid_input','simulation_error')},
        candidates=len(rows), physics_coverage=measured/len(rows), missing_physics=len(rows)-measured,
        physical_success_rate=successes/len(rows) if measured==len(rows) else None,
        successful_candidates=successes, candidate_denominator=len(rows),
        elapsed_s=elapsed, candidates_per_s=len(rows)/elapsed, timing=timing, runtime=runtime,
        hand_xml_sha256=hand_hash, runtime_sources=sources, versions=versions,
        collision_note='Hand/table contact is checked before simulation and throughout all stages; '
                       'object/table recontact fails after liftoff. collision_free remains null: '
                       'general hand/object/self collision freedom is not separately measured.')

