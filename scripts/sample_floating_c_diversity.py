"""Estimate frozen hand50 Q and FK-based family distributions on fixed CPU samples."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
import hashlib
import math
from pathlib import Path

import numpy as np

from analyze_floating_c_quality import read, sha, write
from summarize_floating_c_quality import POOLS, csv_rows, frequency, scene_file, stratum


def same_pool_pairs(rng, n, count):
    first = rng.integers(n, size=count)
    second = rng.integers(n - 1, size=count)
    return first, second + (second >= first)


def stratified_mean(samples):
    """Independent Monte Carlo draws within each stratum, weighted by target mass."""
    mass = sum(n for n, _ in samples)
    if not mass:
        return None
    estimate = math.fsum(n / mass * float(values.mean()) for n, values in samples)
    variance = math.fsum((n / mass) ** 2 * float(values.var(ddof=1)) / len(values)
                         for n, values in samples)
    error = math.sqrt(variance)
    return dict(estimate=estimate, standard_error=error,
                interval_95=[max(0.0, estimate - 1.96 * error), min(1.0, estimate + 1.96 * error)],
                draws=sum(len(values) for _, values in samples), population=mass)


def plan(eligible, scenes, rng, global_draws, scene_draws, pairs_per_scene, classifier_draws):
    budget = eligible.shape[1]
    by_stratum = defaultdict(list)
    for i, scene in enumerate(scenes):
        members = i * budget + np.flatnonzero(eligible[i])
        if len(members):
            by_stratum[stratum(scene)].append(members)
    populations = {label: np.concatenate(arrays) for label, arrays in sorted(by_stratum.items())}
    overall, within, classifier = {}, {}, {}
    for first_label, second_label in combinations_with_replacement(populations, 2):
        a, b = populations[first_label], populations[second_label]
        if first_label == second_label:
            if len(a) < 2:
                continue
            i, j = same_pool_pairs(rng, len(a), global_draws)
            mass = len(a) * (len(a) - 1) // 2
        else:
            i, j = rng.integers(len(a), size=global_draws), rng.integers(len(b), size=global_draws)
            mass = len(a) * len(b)
        overall[first_label, second_label] = (mass, a[i], b[j])
    for label, arrays in sorted(by_stratum.items()):
        population = populations[label]
        classifier[label] = (len(population), population[rng.integers(len(population), size=classifier_draws)])
        pairable = [members for members in arrays if len(members) > 1]
        if not pairable:
            continue
        first, second = [], []
        for j in rng.integers(len(pairable), size=scene_draws):
            members = pairable[j]
            a, b = same_pool_pairs(rng, len(members), pairs_per_scene)
            first.append(members[a])
            second.append(members[b])
        within[label] = (len(pairable), np.stack(first), np.stack(second))
    return overall, within, classifier


def verify_asset(path, expected, verified):
    if path not in verified:
        with Path(path).open("rb") as stream:
            verified[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    if verified[path] != expected:
        raise ValueError(f"Frozen asset SHA256 mismatch: {path}")


def collect_features(keys, frozen, output, hand, config, verified):
    from dexonomy.diversity.data import load_grasp
    from dexonomy.diversity.features import build_features
    from scipy.spatial.transform import Rotation

    features = np.empty((len(keys), 12 + 3 * len(hand.keypoint_names)))
    keypoints = np.empty((len(keys), len(hand.keypoint_names), 3))
    budget = frozen["attempts_per_scene"]
    boundaries = np.r_[0, np.flatnonzero(np.diff(keys // budget)) + 1, len(keys)]
    temporary = output / "sample-control.npy"
    try:
        for begin, end in zip(boundaries[:-1], boundaries[1:]):
            i = int(keys[begin] // budget)
            scene = frozen["scenes"][i]
            verify_asset(scene["scene"], scene["scene_sha256"], verified["scene"])
            verify_asset(scene["mesh"], scene["mesh_sha256"], verified["mesh"])
            with np.load(scene_file(output, i), allow_pickle=False) as shard:
                poses = shard["grasp"][keys[begin:end] % budget].astype(np.float64)
            np.save(temporary, dict(grasp_qpos=poses[0], hand_name="sharpa_v2", scene_path=scene["scene"]))
            # The native loader supplies the initial object frame and scaled mesh
            # geometry. Batch the remaining controls from the same scene.
            record = load_grasp(temporary, asset_root=frozen["hand_asset_root"], selection="all",
                                protocol="floating")
            if record.mesh_path != Path(scene["mesh"]).resolve():
                raise ValueError(f"Native control references a different mesh: {scene['scene_id']}")
            rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
            if not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1, atol=1e-3, rtol=0):
                raise ValueError(f"Invalid control rotation: {scene['scene_id']}")
            n = end - begin
            features[begin:end] = build_features(
                hand, poses[:, :3], rotations, poses[:, 7:],
                np.broadcast_to(record.object_translation, (n, 3)),
                np.broadcast_to(record.object_rotation, (n, 3, 3)),
                np.broadcast_to(record.object_center, (n, 3)), np.full(n, record.object_radius), config)
            keypoints[begin:end] = hand.keypoints(poses[:, 7:])
    finally:
        temporary.unlink(missing_ok=True)
    return features, keypoints


def execute(output, checkpoint, seed, global_draws, scene_draws, pairs_per_scene, classifier_draws):
    from dexonomy.diversity.defaults import load_profile
    from dexonomy.diversity.hand import SharpaHand
    from scripts.family_classifier.predict import predict
    import torch

    torch.set_num_threads(1)
    frozen, digest = read(output / "freeze.json")
    classifier_sha = sha(checkpoint.read_bytes())
    expected = "b21b6641b4fbe0b89eb8aa9563c98c5cecdf6e8e7c493599b16cffdb1d316f3f"
    if classifier_sha != expected:
        raise ValueError("Classifier weight SHA256 differs from ABCD deployment")
    hand = SharpaHand(frozen["hand_asset_root"])
    hand_spec, _ = read(frozen["hand_spec"]["path"], frozen["hand_spec"]["sha256"])
    if list(hand.keypoint_names) != [point["name"] for point in hand_spec["keypoints"]]:
        raise ValueError("Classifier and FK landmark ordering differ")
    config, profile = load_profile()
    rng = np.random.default_rng(seed)
    with np.load(output / "membership.npz", allow_pickle=False) as data:
        if data["freeze_sha"].item() != digest:
            raise ValueError("Memberships refer to a different freeze")
        selected = data["selected"]

    budget = frozen["attempts_per_scene"]
    results, classifier_rows, within_rows = {}, [], []
    verified = {"scene": {}, "mesh": {}}
    for i, pool in enumerate(POOLS):
        overall, within, classifier = plan(selected[:, i], frozen["scenes"], rng, global_draws,
                                           scene_draws, pairs_per_scene, classifier_draws)
        key_arrays = [ids.ravel() for pairs in (overall, within)
                      for _, first, second in pairs.values() for ids in (first, second)]
        keys = np.unique(np.concatenate(key_arrays + [ids for _, ids in classifier.values()]))
        features, keypoints = collect_features(keys, frozen, output, hand, config, verified)

        def dissimilarity(first, second):
            delta = features[np.searchsorted(keys, first)] - features[np.searchsorted(keys, second)]
            return -np.expm1(-np.einsum("...j,...j->...", delta, delta))

        global_results = [(mass, dissimilarity(a, b)) for mass, a, b in overall.values()]
        scene_results = []
        for label, (mass, a, b) in within.items():
            means = dissimilarity(a, b).mean(axis=1)
            scene_results.append((mass, means))
            within_rows.extend(dict(pool=pool, stratum="/".join(label), draw=draw,
                                    scene_id=frozen["scenes"][int(x // budget)]["scene_id"],
                                    pairs=pairs_per_scene, Q=float(y))
                               for draw, (x, y) in enumerate(zip(a[:, 0], means)))
        sample_locations = np.concatenate([ids for _, ids in classifier.values()])
        probabilities, families = predict(checkpoint, keypoints[np.searchsorted(keys, sample_locations)])
        if probabilities.shape != (len(sample_locations), 35) or not np.isfinite(probabilities).all():
            raise ValueError("Unexpected classifier output")
        predictions = probabilities.argmax(axis=1)
        weights = Counter()
        cursor = 0
        for label, (mass, ids) in classifier.items():
            end = cursor + len(ids)
            counts = np.bincount(predictions[cursor:end], minlength=len(families))
            for name, count in zip(families, counts.tolist()):
                weights[name] += mass * count / len(ids)
                classifier_rows.append(dict(pool=pool, stratum="/".join(label), family=name,
                                            population=mass, draws=len(ids), count=count,
                                            within_stratum_share=count / len(ids)))
            cursor = end
        results[pool] = dict(overall_Q=stratified_mean(global_results),
                             mean_within_scene_Q=stratified_mean(scene_results),
                             within_scene_unique=int(len({int(a // budget) for _, ids, _ in within.values()
                                                          for a in ids[:, 0]})),
                             unique_sampled_attempts=len(keys), classifier_draws=len(sample_locations),
                             classifier_unique_attempts=int(len(np.unique(sample_locations))),
                             classifier_distribution=frequency(weights))
        print(f"{pool}: global Q {results[pool]['overall_Q']['estimate']:.4f}; "
              f"{len(sample_locations)} classifier draws", flush=True)

    differences = {}
    for treatment in POOLS[1:]:
        differences[treatment] = {}
        for metric in ("overall_Q", "mean_within_scene_Q"):
            baseline, filtered = results[POOLS[0]][metric], results[treatment][metric]
            if baseline is not None and filtered is not None:
                delta = filtered["estimate"] - baseline["estimate"]
                se = math.hypot(filtered["standard_error"], baseline["standard_error"])
                differences[treatment][metric] = dict(estimate=delta, standard_error=se,
                                                       interval_95=[delta - 1.96 * se, delta + 1.96 * se])
    write(output / "diversity.json", dict(
        freeze_sha256=digest, hand50=profile, hand_xml_sha256=hand.model_sha256,
        landmark_scheme=hand.keypoint_scheme, classifier_sha256=classifier_sha,
        classifier_input="post-refinement grasp control -> Sharpa21 FK -> palm registration",
        classifier_categories=families, seed=seed, global_draws_per_stratum_pair=global_draws,
        scene_draws_per_stratum=scene_draws, pairs_per_scene_draw=pairs_per_scene,
        classifier_draws_per_stratum=classifier_draws,
        verified_scene_assets=len(verified["scene"]), verified_mesh_assets=len(verified["mesh"]),
        numpy_version=np.__version__, torch_version=torch.__version__, pools=results, differences=differences))
    csv_rows(output / "classifier-by-stratum.csv", classifier_rows)
    csv_rows(output / "within-scene-Q-sample.csv", within_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--global-draws", type=int, default=384)
    parser.add_argument("--scene-draws", type=int, default=64)
    parser.add_argument("--pairs-per-scene", type=int, default=16)
    parser.add_argument("--classifier-draws", type=int, default=1024)
    args = parser.parse_args()
    if min(args.global_draws, args.scene_draws, args.pairs_per_scene, args.classifier_draws) < 2:
        parser.error("each Monte Carlo sample size must be at least two")
    execute(args.output, args.checkpoint, args.seed, args.global_draws, args.scene_draws,
            args.pairs_per_scene, args.classifier_draws)
