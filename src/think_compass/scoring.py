"""Decoupled multi-anchor affinity scoring, QR orthogonal OOD detection, and fusion similarity.

Unlike forced softmax classification (where probabilities sum to 100% and out-of-distribution
models get falsely pushed onto a reference pole), each anchor affinity is scored independently
on a 0-100% scale and paired with QR orthogonal residual testing in 150-d function-word space.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def compute_fusion_matrix(
    models: Sequence[str],
    matrices: Dict[str, Dict[str, Dict[str, float]]],
) -> Dict[str, Dict[str, float]]:
    """Compute unified 0-100% pairwise style similarity across lexical, discourse, and neural layers."""
    bd = matrices["bd"]
    cos_d = matrices["cos_delta"]
    disc = matrices["disc_cos"]
    mlp = matrices.get("neural_mlp_cos") or matrices["style_emb_cos"]

    out: Dict[str, Dict[str, float]] = {m: {} for m in models}
    for m1 in models:
        for m2 in models:
            if m1 == m2:
                out[m1][m2] = 100.0
                continue
            d_bd = bd[m1][m2] / 1.15
            d_cos = cos_d[m1][m2]
            d_disc = math.sqrt(max(0.0, 1.0 - disc[m1][m2]))
            d_mlp = math.sqrt(max(0.0, 1.0 - mlp[m1][m2]))
            dist = 0.44 * d_bd + 0.20 * d_cos + 0.14 * d_disc + 0.22 * d_mlp
            out[m1][m2] = round(math.exp(-((dist / 0.88) ** 1.75)) * 100.0, 1)
    return out


def _archetype_signature(profile: Dict[str, Any], archetype: str) -> float:
    """Optional sqrt-scaled signature gate for common reasoning style archetypes."""
    sc = profile["scalars"]
    dc = profile["discourse"]
    if archetype == "telegraphic":
        return (
            max(0.0, (62.0 - sc["article_per_1k"]) / 58.0) * 0.36
            + sc["need_bare_ratio"] * 0.34
            + min(1.0, math.sqrt(max(0.0, sc["tele_start_pct"]) / 16.0)) * 0.18
            + max(0.0, 1.0 - math.sqrt(max(0.0, dc["hmm"]) / 35.0)) * 0.12
        )
    if archetype == "introspective":
        return (
            min(1.0, math.sqrt(max(0.0, dc["let_me"]) / 160.0)) * 0.34
            + min(1.0, math.sqrt(max(0.0, dc["hmm"]) / 45.0)) * 0.28
            + min(1.0, math.sqrt(max(0.0, sc["em_dash_10k"]) / 17.5)) * 0.20
            + min(1.0, math.sqrt(max(0.0, dc["actually"]) / 40.0)) * 0.10
            + max(0.0, (sc["i_vs_we"] - 0.3) / 0.7) * 0.08
        )
    if archetype == "structured":
        return (
            min(1.0, math.sqrt(max(0.0, sc["bullet_pct"]) / 45.3)) * 0.30
            + min(1.0, math.sqrt(max(0.0, sc["bold_md_10k"]) / 27.1)) * 0.25
            + min(1.0, math.sqrt(max(0.0, sc["exclaim_10k"]) / 111.8)) * 0.25
            + min(1.0, math.sqrt(max(0.0, sc["allcaps_1k"]) / 128.7)) * 0.20
        )
    return 1.0


def score_against_anchors(
    models: Sequence[str],
    anchors: Sequence[str],
    cot_feats: Dict[str, Dict[str, Any]],
    z_fw: Dict[str, np.ndarray],
    self_bd: Dict[str, float],
    matrices: Dict[str, Dict[str, Dict[str, float]]],
    anchor_archetypes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compute decoupled 0-100% anchor affinities, QR orthogonal OOD residual, and 5-tier verdicts."""
    valid_anchors = [a for a in anchors if a in models]
    if len(valid_anchors) < 2:
        return {"anchors": valid_anchors, "anchor_min_gap": 0.0, "scores": {}}

    bd_mat = matrices["bd"]
    emb_cos = matrices["style_emb_cos"]
    disc_cos = matrices["disc_cos"]
    arch_map = anchor_archetypes or {}

    # Affine subspace spanned by anchors in 150-d standardized function-word space
    a_vecs = np.array([z_fw[a] for a in valid_anchors], dtype=np.float64)
    a_bar = a_vecs.mean(axis=0)
    basis_cols = [z_fw[a] - a_bar for a in valid_anchors[:-1]]
    u_mat = np.column_stack(basis_cols)
    q_mat, _ = np.linalg.qr(u_mat)

    pair_gaps = [
        bd_mat[valid_anchors[i]][valid_anchors[j]]
        for i in range(len(valid_anchors))
        for j in range(i + 1, len(valid_anchors))
    ]
    anchor_min_gap = round(float(min(pair_gaps)), 3) if pair_gaps else 1.0

    # Baseline anchor signature norms (if archetype gates are enabled)
    sig_base: Dict[str, float] = {}
    for a in valid_anchors:
        arch = arch_map.get(a, "none")
        sig_base[a] = max(1e-6, _archetype_signature(cot_feats[a], arch)) if arch != "none" else 1.0

    scores: Dict[str, Dict[str, Any]] = {}
    for m in models:
        affinities: Dict[str, float] = {}
        signatures: Dict[str, float] = {}
        for a in valid_anchors:
            arch = arch_map.get(a, "none")
            sig_val = min(1.0, _archetype_signature(cot_feats[m], arch) / sig_base[a]) if arch != "none" else 1.0
            signatures[a] = round(sig_val * 100.0, 1)
            if m == a:
                affinities[a] = 100.0
                continue
            tau = 1.40 if arch == "structured" else 1.05
            lex = math.exp(-((bd_mat[m][a] / tau) ** 1.7))
            em = max(0.0, (emb_cos[m][a] - 0.15) / 0.85)
            dc_s = max(0.0, (disc_cos[m][a] - 0.35) / 0.65) ** 1.4
            core = 0.45 * lex + 0.30 * em + 0.25 * dc_s
            if arch != "none":
                aff = (max(0.0, core) ** 0.58) * (max(0.0, sig_val) ** 0.42) * 100.0
            else:
                aff = max(0.0, core) * 100.0
            affinities[a] = round(aff, 1)

        # Unnormalized simplex pull above 22% generic-English floor (keeps OOD models near centroid)
        pulls = {a: max(0.0, affinities[a] - 22.0) / 78.0 for a in valid_anchors}
        psum = sum(pulls.values())
        if psum > 1.0:
            pulls = {a: v / psum for a, v in pulls.items()}

        min_anc_bd = min(bd_mat[m][a] for a in valid_anchors)
        nearest_anchor = min(valid_anchors, key=lambda a: bd_mat[m][a])
        others = [m2 for m2 in models if m2 != m]
        nearest_open = min(others, key=lambda m2: bd_mat[m][m2]) if others else m

        d_vec = z_fw[m] - a_bar
        norm2 = float(np.dot(d_vec, d_vec))
        orth = d_vec - q_mat @ (q_mat.T @ d_vec)
        res_pct = 0.0 if (m in valid_anchors or norm2 < 1e-12) else round(float(np.dot(orth, orth)) / norm2 * 100.0, 1)
        orth_bd = 0.0 if m in valid_anchors else round(float(np.mean(np.abs(orth))), 3)
        snr = 0.0 if m in valid_anchors else round(float(min_anc_bd) / max(0.20, self_bd.get(m, 0.0)), 2)

        vals_sorted = sorted(affinities.values(), reverse=True)
        top1 = vals_sorted[0]
        top2 = vals_sorted[1] if len(vals_sorted) > 1 else 0.0

        if m in valid_anchors:
            verdict = "anchor"
        elif min_anc_bd >= anchor_min_gap * 0.98 or (orth_bd >= 0.90 and top1 < 62.0) or top1 < 45.0:
            verdict = "ood"
        elif top1 >= 65.0 and (top1 - top2) >= 18.0:
            verdict = "tight"
        elif top2 >= 48.0 and (top1 - top2) < 18.0:
            verdict = "hybrid"
        else:
            verdict = "biased"

        prose_only_warn = bool(
            m not in valid_anchors
            and arch_map.get(nearest_anchor) == "introspective"
            and signatures[nearest_anchor] < 55.0
        )

        scores[m] = {
            "affinities": affinities,
            "signatures": signatures,
            "simplex_pulls": {a: round(v, 4) for a, v in pulls.items()},
            "nearest_anchor": nearest_anchor,
            "min_anchor_bd": round(float(min_anc_bd), 3),
            "nearest_peer": nearest_open,
            "nearest_peer_bd": bd_mat[m][nearest_open],
            "orth_bd": orth_bd,
            "subspace_residual_pct": res_pct,
            "ood_snr": snr,
            "verdict": verdict,
            "prose_only_warning": prose_only_warn,
        }

    return {
        "anchors": list(valid_anchors),
        "anchor_min_gap": anchor_min_gap,
        "scores": scores,
    }
