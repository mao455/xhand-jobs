"""Encode pre-action features without slot or program identifiers."""

five = [
    "visible_count_est",
    "wall_gap_p10_mm",
    "neighbor_gap_p10_mm",
    "pile_height_p90_mm",
    "valid_depth_fraction",
]
requires = "rgb depth clouds env target q cmd calib order events t stamp".split()
recovery = "retry_same switch_target reobserve rearrange".split()


def vector(d, c):
    o = d["observation"]
    u = d["order"]
    feat = dict(zip(["red", "blue"], u["requested_counts"]))
    feat.update({k: u[k] for k in ["total_count_if_public", "remaining_s"]})
    for k in five + ["age_ms"]:
        feat[k] = o[k] if o[k] is not None else 0.0
        feat[k + "_known"] = float(o[k] is not None)
    for k in ["cmd_rad", "q_rad"]:
        for j, v in enumerate(o[k]):
            feat[k + str(j)] = v
    for k in requires:
        feat["needs_" + k] = float(k in c["requires"])
    for k in recovery:
        for v in ("yes", "no"):
            feat[k + "_" + v] = float(c["recovery"][k] == v)
    return feat
