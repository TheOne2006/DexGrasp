"""Prediction evaluator launched by run.py after its PID challenge and locks."""
import hashlib
import json
from pathlib import Path
import sys
from DexGrasp.evaluation.prediction_eval import load_request, evaluate
from DexGrasp.envs.tabletop.protocol import serial

if __name__ == '__main__':
    config = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=False)
    request = load_request(config['prediction_request'])
    result = evaluate(request, backend='warp', batch_size=config.get('eval_batch', 64),
        scene_batch_size=config.get('prediction_scene_batch', 8),
        candidate_chunk_size=config.get('prediction_chunk_size', 1024),
        checkpoint_dir=config.get('prediction_checkpoint_dir'),
        capacities={k:int(config.get('eval_'+k,0)) for k in ('njmax','nconmax','nccdmax')},
        progress=lambda row: print(json.dumps(row), flush=True))
    result['request_sha256'] = hashlib.sha256(Path(config['prediction_request']).read_bytes()).hexdigest()
    (out/'physics.json').write_text(json.dumps(result, default=serial, indent=2, allow_nan=False))
    if result['counts']['simulation_error'] or result['counts']['invalid_input']:
        raise SystemExit(2)
