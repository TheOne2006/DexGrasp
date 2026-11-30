"""Plan compatible scene banks before compiling a carrier on the GPU."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def geometry_cost(scene):
    raw_path = Path(scene['scene'])
    raw = np.load(raw_path, allow_pickle=True).item()
    obj = raw['scene'][raw['task']['obj_name']]
    path = (raw_path.parent/obj['xml_path']).resolve(strict=True)
    xml = ET.parse(path).getroot()
    meshes = xml.findall('./asset/mesh')
    compiler = xml.find('compiler')
    meshdir = compiler.get('meshdir', '') if compiler is not None else ''
    files = {(path.parent/meshdir/mesh.attrib['file']).resolve(strict=True)
             for mesh in meshes if 'file' in mesh.attrib}
    return sum(file.stat().st_size for file in files), len(xml.findall('.//worldbody//geom'))


def group_fits(costs, extra, limits):
    """Mesh bytes estimate asset size. The maximum geom count also affects all slots."""
    combined = [*costs, extra]
    size = sum(entry[0] for entry in combined)
    slots = max(entry[1] for entry in combined) * len(combined)
    return size <= limits['mesh_source_bytes'] and slots <= limits['geom_slots_times_scenes']


def stage_limits(execution, free_bytes):
    limits = execution['batch_size'].copy()
    profile = execution.get('memory_profile')
    if profile is None:
        return limits
    available = free_bytes - profile['reserve_mib'] * 1024**2
    for field, unit in [('refine_candidates_max','refine_mib_per_candidate'),
                        ('eval_direction_worlds_max','eval_mib_per_world')]:
        cap = int(available // (profile[unit] * 1024**2))
        if cap < 1:
            raise RuntimeError(f"Insufficient free device memory for {field}")
        limits[field] = min(limits[field], cap)
    return limits
