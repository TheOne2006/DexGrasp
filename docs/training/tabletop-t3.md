# Tabletop T3

Resolve the portable paths in config/train/formal/Tabletop_T3.json and
config/data/tabletop_t3.json against the accepted publication and new output
directories. Keep the receipt, training data, weights, caches and run logs
outside Git. The parent is T2+10k, SHA256
c11562787e6171b7aada0ecdd7447bd2a6308acf7a5d3d76ceca34ec9f8208e6.
The entry is scripts/2026-11-10/train_fm_ddp.py with four isolated ranks
and --execution-profile TabletopJ2FP32_12. Use --stop-after 20 first,
then --resume with the accepted last.pt and the identical resolved recipe
through step 10000. The first 20 updates count toward the budget.
Preserve every 1000-step snapshot including 5000 and 10000.

Use strict pretrained weights, empty AdamW, cursor zero, uniform four-mode
masking, seed 42, 704 per rank, accumulation 1, constant 2e-5, BF16 and
12 recomputed blocks. The sparse kernels use FP32 with TF32 disabled.
This does not imply IEEE FP32 for every attention kernel.

Before release check first_update_000001.json and first_update_000021.json
for all four physical devices, synchronized BN and state digests. Verify
the first segment consumed 56320 samples and resume starts at that cursor.
Reconcile each rank's update audit, optimizer counters, finite state,
mode totals and retained weights. Keep original resource guards active.
