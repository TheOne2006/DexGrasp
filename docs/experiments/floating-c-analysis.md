# Floating C quality analysis

Use a frozen versioned production manifest and a fresh local output directory.
The source manifest and its scene shards are external artifacts. Record the manifest
and the 35-class classifier checkpoint SHA-256 with the analysis output.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:simulation
python scripts/analyze_floating_c_quality.py freeze --source "$SOURCE_MANIFEST" --output "$OUTPUT"
python scripts/analyze_floating_c_quality.py scan --output "$OUTPUT"
python scripts/summarize_floating_c_quality.py --output "$OUTPUT"
python scripts/sample_floating_c_diversity.py --output "$OUTPUT" --checkpoint "$CLASSIFIER_CHECKPOINT"
python scripts/report_floating_c_quality.py --output "$OUTPUT" --classifier-root "$PWD" \
  --checkpoint "$CLASSIFIER_CHECKPOINT" --sampling-python "$(command -v python)"
```

Run the diversity stage with the simulation dependencies installed. The classifier
inference entry uses the unchanged palm registration and network from the frozen analysis snapshot derived from DexGrasp
commit `2c87a9a5d40180c4e998af569d661e15961d27d1`. Its weights are an external input.
Distinguish absent scenes, failed attempts and unscored candidates when reading
coverage. Compare the full scored pool with the global and per-scene selections.
