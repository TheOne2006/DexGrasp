import os,sys,json
from pathlib import Path
from ..tabletop_t1.worker800 import main
if __name__=='__main__':
 p=Path(sys.argv[1]);g=json.loads(p.read_bytes())
 assert os.environ['CUDA_VISIBLE_DEVICES']==g['gpu_uuid']
 raise SystemExit(main(['--config',g['production_config'],'--tasks',g['tasks'],'--output',g['pairs']],p.parent))
