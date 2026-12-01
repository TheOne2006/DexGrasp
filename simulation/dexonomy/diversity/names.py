"""Canonical names and the public default for diversity evaluation."""

V1_A_NAME = "diversityV1-A"
V1_D_NAME = "diversityV1-D"
DEFAULT_METRIC = V1_D_NAME


def canonical_metric_name(name):
    """Accept A/D shortcuts and historical full names without changing kernels."""
    return {
        "A": V1_A_NAME,
        "D": V1_D_NAME,
        "diversity-V1.1C": "diversity-V1.1-C",
    }.get(name, name)
