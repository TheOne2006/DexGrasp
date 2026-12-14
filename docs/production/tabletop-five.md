# Tabletop production

Run the single-model full-pose 800 workflow through the guarded
DexGrasp.data.generation.jobs.official800 entry point. The deployment config
binds the source manifest, approved shard plan, model checkpoint and its
receipt, UUID, locks, and an independent output root.

Set selection_policy to tabletop-top1-of-five/v1 and bind the matching evaluator
checkpoint to use five draws for each direction. The selection journal seals
all candidates before contact projection. A physical slot keeps its legacy ID,
while selected_id identifies the actual draw and noise. Directions with no
valid draw remain unresolved. Only selected controls reach refinement and
simulation. The legacy single-draw route remains available with its own binding.

Resume with the same source and plan identity. Use a new source manifest and
output root when switching the code or policy, and let active leases finish
with their original identities. The model checkpoint, scene files, task
manifests, and run receipts are supplied outside Git.

For grasp-only production, set both the plan and configuration selection_policy
to `tabletop-top1-of-five/v2`. Set `execution.batch_size.init_candidates` to
the validated generation cap (up to 1000 candidates, or 200 directions).
The five draws share their existing direction condition. Each pose keeps its
own point clouds. CPU grasp IK from one generation batch can run during the
next generation batch, including across adjacent poses on the same device.

Use checkpoint and checkpoint_receipt for the generator (T2 step 10000,
T3 step 5000, or T3 step 10000). Bind evaluator_parent and evaluator separately
as path/SHA256 references to the approved T2 backbone and evaluator weights.
The v2 IK policy is `finite-grasp-control/v1`. Only the generated grasp frame
is decoded. The two uncomputed frames of direct_controls and ik_diagnostics
are NaN, including for winners. ik_frame_attempted marks the actual solver
calls. Compare the archived winner and published inputs with NaN equality.
The selector uses the actual grasp FK and wrist axis. Contact projection uses
the grasp control, and C-refine produces the full three-frame refined_controls
used for physics, replay, and training. A finite physical score still requires
measurement. Read existing three-frame v1 records under their original policy.

Pose selection archives include generation_batches and ik_chunks. Each row
contains the number of candidates, monotonic start time, and end time in
seconds. Compute overlap by intersecting the unions of the two sets of
intervals across all newly built poses from the same worker run. Recovery
can combine poses from different runs. End-to-end throughput uses elapsed
wall time. Stage durations may overlap.
