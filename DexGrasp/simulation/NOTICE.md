# Attribution and upstream license declaration

This code is derived from **Dexonomy: Synthesizing All Dexterous Grasp Types in a Grasp Taxonomy**, by Jiayi Chen, Yubin Ke, Lin Peng and He Wang (RSS 2025).

- Upstream repository: https://github.com/JYChen18/Dexonomy
- Upstream base commit: `d561ff9df8545deef7a3f9e7cfb4045ef66f6913`
- Paper: https://arxiv.org/abs/2504.18829
- The upstream README declares the work and dataset licensed under **CC BY-NC 4.0**: https://creativecommons.org/licenses/by-nc/4.0/

This snapshot preserves that attribution and upstream license declaration. It does not grant rights to the excluded Sharpa models/templates, object assets, third-party libraries or datasets; those are supplied separately under their respective terms.

Local V1.3.1 modifications include mixed-object MuJoCo Warp physics, resident static model pools, shared-memory scheduling, online template feedback integration and scene input/output adapters. This review export removes unrelated execution paths and ends at six-direction force validation. See `SOURCES.json` for the source snapshot and extraction map.

```bibtex
@article{chen2025dexonomy,
  title={Dexonomy: Synthesizing All Dexterous Grasp Types in a Grasp Taxonomy},
  author={Chen, Jiayi and Ke, Yubin and Peng, Lin and Wang, He},
  journal={Robotics: Science and Systems},
  year={2025}
}
```

The opt-in ADMM implementation additionally follows **GraspADMM: Improving
Dexterous Grasp Synthesis via ADMM Optimization**, Liangwang Ruan, Jiayi Chen,
He Wang and Baoquan Chen (2026), https://arxiv.org/abs/2603.13832.
`DexGrasp/simulation/op/gen_grasp_admm.py` and `config/simulation/op/grasp_admm.yaml`
were restored from the upstream commit above. The extraction manifest records
subsequent file changes, including the Python import paths. The MJWarp adapter is a local hybrid
CPU/GPU implementation, not an upstream GPU implementation or an assertion of
numerical equivalence. The upstream license declaration remains unchanged.

This integration adds explicit prediction frame/joint/control contracts, CPU
diagnostics and local bounded generation entry points. The fixed source map
records original hashes; modified files are identified separately. PyTorch3D
rotation utilities retain their BSD license in [licenses/PyTorch3D-BSD.txt](licenses/PyTorch3D-BSD.txt).

The local `DexGrasp.Evaluation.diversity` evaluator implements global pair-mean diversity.
Its [bundled landmark mapping](../Evaluation/diversity/resources/sharpa21_v1.json) is a minimal kinematic mapping extracted
from the team's `sharpa_21point_v1` package and the Sharpa URDF at commit
`d323b371d02f4fc04a0873c19c5234cae6d803dd` of
https://github.com/sharpa-robotics/sharpa-urdf-usd-xml. It retains source hashes,
Copyright 2025 Sharpa Group, the upstream LICENSE/NOTICE, and Apache-2.0 text
in that resource directory. These are project-defined diagnostic landmarks,
not an official Sharpa 21-point standard or hardware calibration. Full hand
models/meshes and object assets are still supplied separately. The frozen
hand50 numerical profile is local project work; its source calibration hash
and representation-transfer caveat are bundled with the evaluator.

The three-endpoint replay recipe checker comes from this project’s
`dexgrasp/data/generation/config.py` at commit `3e9e29c9ae1d4428c8531125643fb180013fcc29`.
It is distributed here as `DexGrasp/simulation/three_pose_recipe.py`.
