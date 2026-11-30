# Floating C S10 A1 experiment

These four examples preserve the timing and formal training settings for the scratch
and weights-only initialization runs. Set the dataset, official test catalog, hand
calibration and output paths for an audited workspace. The weights-only examples
also require the original A1 checkpoint with matching model and hand identities.
Keep dataset manifests, the hand assets and checkpoint hashes with the run receipt.

Run `python -m dexgrasp plan --config configs/floating_c_s10/train.scratch.example.json`
to inspect one plan before training. On the audited four-GPU setup the formal runs
used 750 examples per rank for 300,000 steps. Each configuration uses a distinct
output directory. Weights-only initialization starts a new optimizer run; use
`--resume` with the original config to resume an interrupted run.
