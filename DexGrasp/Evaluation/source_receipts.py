"""Verify a held-out candidate against the recorded native six-direction force receipt."""
import base64
import numpy as np


AXES = {tuple(v * sign) for v in np.eye(3, dtype=int) for sign in (1, -1)}


def unpack(value):
    if isinstance(value, dict):
        return np.frombuffer(base64.b64decode(value["__ndarray__"]), dtype=value["dtype"]).reshape(
            value["shape"]
        )
    return np.asarray(value)


def physics_verified(metric):
    if "direction_results" in metric:
        dirs = metric["direction_results"]
        if any(
            [
                metric.get("type") != "force_closure_6d",
                metric.get("passes") is not True,
                metric.get("directions_completed") != 6,
                metric.get("directions_required") != 6,
                metric.get("translation_threshold_m") != 0.05,
                metric.get("rotation_threshold_deg") != 15,
            ]
        ):
            return False
        checks = all(
            d["passes"]
            and d["completed_holds"] == 10
            and 0 <= d["max_translation_error_m"] < 0.05
            and 0 <= d["max_rotation_error_deg"] < 15
            for d in dirs
        )
    else:
        dirs = metric["directions"]
        slide = metric["slide"]
        if not (
            metric.get("joint_success") is True
            and slide["passes"]
            and 0 <= slide["translation_m"] < 0.05
            and 0 <= slide["rotation_deg"] < 15
        ):
            return False
        snaps = {d.get("start_snapshot_sha256") for d in dirs}
        checks = (
            len(snaps) == 1
            and all(isinstance(v, str) and len(v) == 64 for v in snaps)
            and all(
                d["candidate_id"] == slide["candidate_id"]
                and d["passes"]
                and not unpack(d["table_contact_counts"]).any()
                and len(d["pose_checks"]) == 10
                and all(
                    c["passes"] and 0 <= c["translation_m"] < 0.05 and 0 <= c["rotation_deg"] < 15
                    for c in d["pose_checks"]
                )
                for d in dirs
            )
        )
    return bool(checks and len(dirs) == 6 and {tuple(unpack(d["direction"])) for d in dirs} == AXES)
