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
