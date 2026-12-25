"""Zero-text Reference Fingerprint Pack export & instant single-model scoring.

Allows anyone to score a new model's CoT trajectories against a precomputed library of
reference models (including Big-Three anchors and peer models) WITHOUT distributing any
raw trajectories, prompts, or task text.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial.distance import cosine, jensenshannon
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier

from .masking import FUNC_SET, NEUTRAL_FUNC_WORDS, SKELETON_PUNCT, SKEL_TOK_RE, to_style_skeleton
from .neural import sample_masked_chunks
from .schema import Trajectory, load_trajectories
from .scoring import _archetype_signature
from .stylometry import (
    COG_ROLES,
    DISCOURSE_PATTERNS,
    compute_bhattacharyya,
    compute_cot_profile,
    family_weighted_mean_std,
)


def _fit_frozen_projectors(
    trajs_by_model: Dict[str, Sequence[Trajectory]],
    cot_feats: Dict[str, Dict[str, Any]],
    models: Sequence[str],
    family_of: Dict[str, str],
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit frozen content-free SVD-48 (function words + punct) and MLP-64 (W-skeleton) projectors."""
    # 1. Pure function-word + punctuation SVD-48 (matches stylometry.py L3)
    skel_docs: List[str] = []
    doc_models: List[str] = []
    for m in models:
        for doc in cot_feats[m]["prose_docs"][:100]:
            toks = [
                t.lower() if t.lower() in FUNC_SET else t
                for t in SKEL_TOK_RE.findall(doc)
                if t.lower() in FUNC_SET or t in SKELETON_PUNCT
            ]
            if len(toks) >= 12:
                skel_docs.append(" ".join(toks))
                doc_models.append(m)

    svd_vec = TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=4500, sublinear_tf=True, token_pattern=r"\S+")
    x_sk = svd_vec.fit_transform(skel_docs)
    n_svd48 = max(2, min(48, x_sk.shape[0] - 1, x_sk.shape[1] - 1))
    svd48 = TruncatedSVD(n_components=n_svd48, random_state=seed)
    e48 = svd48.fit_transform(x_sk).astype(np.float32)
    e48 /= np.linalg.norm(e48, axis=1, keepdims=True) + 1e-12
    svd48_centroids = {
        m: e48[[i for i, dm in enumerate(doc_models) if dm == m]].mean(axis=0).astype(np.float32)
        for m in models
    }

    # 2. 100% Topic-Free W-Skeleton MLP-64 (zero content words in vocab!)
    all_wskels: List[str] = []
    w_slices: Dict[str, Tuple[int, int]] = {}
    y_all: List[int] = []
    cursor = 0
    for idx, m in enumerate(models):
        txts, _ = sample_masked_chunks(trajs_by_model[m])
        sks = [to_style_skeleton(t) for t in txts]
        w_slices[m] = (cursor, cursor + len(sks))
        all_wskels.extend(sks)
        y_all.extend([idx] * len(sks))
        cursor += len(sks)

    mlp_vec = TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=6000, sublinear_tf=True, token_pattern=r"\S+")
    x_w = mlp_vec.fit_transform(all_wskels)
    n_svd192 = max(4, min(192, x_w.shape[0] - 1, x_w.shape[1] - 1))
    svd192 = TruncatedSVD(n_components=n_svd192, random_state=seed)
    x_skel = svd192.fit_transform(x_w).astype(np.float32)
    x_skel /= np.linalg.norm(x_skel, axis=1, keepdims=True) + 1e-12

    h1_dim = min(160, max(32, n_svd192))
    h2_dim = min(64, h1_dim)
    mlp = MLPClassifier(
        hidden_layer_sizes=(h1_dim, h2_dim),
        alpha=0.03,
        max_iter=150,
        early_stopping=len(y_all) >= 60,
        random_state=seed,
    )
    mlp.fit(x_skel, np.array(y_all, dtype=np.int32))
    h1 = np.maximum(0.0, x_skel @ mlp.coefs_[0] + mlp.intercepts_[0])
    h2 = np.maximum(0.0, h1 @ mlp.coefs_[1] + mlp.intercepts_[1])
    h2 /= np.linalg.norm(h2, axis=1, keepdims=True) + 1e-12

    # Family-weighted centering mean for open-set MLP cosine
    fams = {}
    for m in models:
        f = family_of.get(m, m)
        fams[f] = fams.get(f, 0) + 1
    ws = np.array([1.0 / fams[family_of.get(m, m)] for m in models], dtype=np.float64)
    ws /= ws.sum()
    raw_mlp_c = {m: h2[w_slices[m][0] : w_slices[m][1]].mean(axis=0).astype(np.float32) for m in models}
    mlp_mu = sum(w * raw_mlp_c[m] for w, m in zip(ws, models)).astype(np.float32)

    return {
        "svd48_vocab": list(svd_vec.get_feature_names_out()),
        "svd48_idf": svd_vec.idf_.astype(np.float32),
        "svd48_components": svd48.components_.astype(np.float32),
        "svd48_centroids": np.vstack([svd48_centroids[m] for m in models]).astype(np.float32),
        "mlp_vocab": list(mlp_vec.get_feature_names_out()),
        "mlp_idf": mlp_vec.idf_.astype(np.float32),
        "mlp_svd_components": svd192.components_.astype(np.float32),
        "mlp_W0": mlp.coefs_[0].astype(np.float32),
        "mlp_b0": mlp.intercepts_[0].astype(np.float32),
        "mlp_W1": mlp.coefs_[1].astype(np.float32),
        "mlp_b1": mlp.intercepts_[1].astype(np.float32),
        "mlp_mu": mlp_mu,
        "mlp_centroids": np.vstack([raw_mlp_c[m] for m in models]).astype(np.float32),
        "models": list(models),
    }


def _manual_tfidf(docs: Sequence[str], vocab_list: Sequence[str], idf: np.ndarray) -> np.ndarray:
    """Pure-NumPy sublinear TF-IDF matching sklearn TfidfVectorizer(ngram_range=(1,3), lowercase=True, sublinear_tf=True)."""
    v2i = {tok: i for i, tok in enumerate(vocab_list)}
    x = np.zeros((len(docs), len(vocab_list)), dtype=np.float32)
    for r_idx, doc in enumerate(docs):
        toks = doc.lower().split()
        n = len(toks)
        counts: Dict[int, int] = {}
        for i in range(n):
            idx = v2i.get(toks[i])
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
            if i + 1 < n:
                idx2 = v2i.get(toks[i] + " " + toks[i + 1])
                if idx2 is not None:
                    counts[idx2] = counts.get(idx2, 0) + 1
            if i + 2 < n:
                idx3 = v2i.get(toks[i] + " " + toks[i + 1] + " " + toks[i + 2])
                if idx3 is not None:
                    counts[idx3] = counts.get(idx3, 0) + 1
        if not counts:
            continue
        for c_idx, cnt in counts.items():
            x[r_idx, c_idx] = (1.0 + math.log(cnt)) * float(idf[c_idx])
        norm = float(np.linalg.norm(x[r_idx]))
        if norm > 1e-12:
            x[r_idx] /= norm
    return x


def export_fingerprint_pack(
    trajs_by_model: Dict[str, Sequence[Trajectory]],
    model_meta: Dict[str, Dict[str, Any]],
    anchors: Sequence[str],
    out_pack_json: Union[str, Path],
    seed: int = 42,
    nox_top_k: int = 1200,
) -> Tuple[Path, Path]:
    """Export a zero-raw-text Reference Fingerprint Pack (`.json` + companion `_projector.npz`)."""
    models = [m for m in model_meta if m in trajs_by_model and trajs_by_model[m]]
    cot_feats: Dict[str, Dict[str, Any]] = {}
    valid_models: List[str] = []
    if len(models) >= 4:
        from concurrent.futures import ProcessPoolExecutor
        import os

        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4, len(models))) as pool:
            futs = {m: pool.submit(compute_cot_profile, trajs_by_model[m], seed) for m in models}
            for m in models:
                prof = futs[m].result()
                if prof is not None:
                    cot_feats[m] = prof
                    valid_models.append(m)
    else:
        for m in models:
            prof = compute_cot_profile(trajs_by_model[m], seed=seed)
            if prof is not None:
                cot_feats[m] = prof
                valid_models.append(m)

    family_of = {m: model_meta[m].get("family", m) for m in valid_models}
    fw_map = {m: cot_feats[m]["fw_mean"] for m in valid_models}
    mu_fw, sd_fw = family_weighted_mean_std(fw_map, valid_models, family_of)
    z_fw = {m: (fw_map[m] - mu_fw) / sd_fw for m in valid_models}

    # Split-half self-BD floor
    rng = np.random.default_rng(seed)
    self_bd: Dict[str, float] = {}
    for m in valid_models:
        tf = cot_feats[m]["task_fw"]
        if len(tf) < 4:
            self_bd[m] = 0.0
            continue
        vals = []
        for _ in range(8):
            perm = rng.permutation(len(tf))
            h1 = (tf[perm[: len(tf) // 2]].mean(axis=0) - mu_fw) / sd_fw
            h2 = (tf[perm[len(tf) // 2 :]].mean(axis=0) - mu_fw) / sd_fw
            vals.append(float(np.mean(np.abs(h1 - h2))))
        self_bd[m] = round(float(np.mean(vals)), 3)

    # 3-Axis raw bounds across reference corpus
    raw_axes = {}
    for m in valid_models:
        sc = cot_feats[m]["scalars"]
        dc = cot_feats[m]["discourse"]
        raw_axes[m] = np.array(
            [
                -sc["article_per_1k"] / 40.0
                - sc["copula_per_1k"] / 15.0
                + sc["need_bare_ratio"] * 2.2
                + sc["tele_start_pct"] / 4.0
                - sc["func_word_per_1k"] / 120.0,
                math.log1p(dc["let_me"]) * 0.9
                + math.log1p(dc["hmm"]) * 0.7
                + math.log1p(dc["actually"]) * 0.6
                + sc["i_vs_we"] * 2.0
                + math.log1p(sc["em_dash_10k"]) * 0.6
                - math.log1p(dc["we_can"]) * 0.5
                - math.log1p(dc["lets"]) * 0.3,
                math.log1p(sc["bullet_pct"]) * 0.9
                + math.log1p(sc["bold_md_10k"]) * 0.95
                + math.log1p(sc["exclaim_10k"]) * 1.15
                + math.log1p(sc["allcaps_1k"]) * 0.85,
            ],
            dtype=np.float64,
        )
    a_mat = np.array([raw_axes[m] for m in valid_models])
    axes_lo = a_mat.min(axis=0).tolist()
    axes_hi = a_mat.max(axis=0).tolist()

    # Anchor QR subspace & signature baselines
    valid_anchors = [a for a in anchors if a in valid_models]
    if len(valid_anchors) >= 2:
        a_vecs = np.array([z_fw[a] for a in valid_anchors], dtype=np.float64)
        a_bar = a_vecs.mean(axis=0)
        u_mat = np.column_stack([z_fw[a] - a_bar for a in valid_anchors[:-1]])
        q_mat, _ = np.linalg.qr(u_mat)
        pair_gaps = [
            float(np.mean(np.abs(z_fw[valid_anchors[i]] - z_fw[valid_anchors[j]])))
            for i in range(len(valid_anchors))
            for j in range(i + 1, len(valid_anchors))
        ]
        anchor_min_gap = round(min(pair_gaps), 3) if pair_gaps else 1.0
    else:
        a_bar = np.zeros(len(NEUTRAL_FUNC_WORDS), dtype=np.float64)
        q_mat = np.zeros((len(NEUTRAL_FUNC_WORDS), 1), dtype=np.float64)
        anchor_min_gap = 1.0

    sig_base = {}
    for a in valid_anchors:
        arch = model_meta[a].get("archetype", "none")
        sig_base[a] = round(max(1e-6, _archetype_signature(cot_feats[a], arch)), 6) if arch != "none" else 1.0

    # Frozen neural + SVD projectors (100% content-free)
    proj = _fit_frozen_projectors(trajs_by_model, cot_feats, valid_models, family_of, seed=seed)

    pack_p = Path(out_pack_json)
    pack_p.parent.mkdir(parents=True, exist_ok=True)
    proj_p = pack_p.with_name(pack_p.stem + "_projector.npz")
    # Save with pure fixed-width Unicode arrays (no object/pickle arrays -> safe & NumPy 1.x/2.x portable!)
    np.savez_compressed(
        proj_p,
        svd48_vocab=np.asarray(proj["svd48_vocab"], dtype=str),
        svd48_idf=proj["svd48_idf"],
        svd48_components=proj["svd48_components"],
        svd48_centroids=proj["svd48_centroids"],
        mlp_vocab=np.asarray(proj["mlp_vocab"], dtype=str),
        mlp_idf=proj["mlp_idf"],
        mlp_svd_components=proj["mlp_svd_components"],
        mlp_W0=proj["mlp_W0"],
        mlp_b0=proj["mlp_b0"],
        mlp_W1=proj["mlp_W1"],
        mlp_b1=proj["mlp_b1"],
        mlp_mu=proj["mlp_mu"],
        mlp_centroids=proj["mlp_centroids"],
        models=np.asarray(proj["models"], dtype=str),
    )

    models_out = {}
    for m in valid_models:
        # Store NoX trigrams with string keys "a|b|c" (pure closed-class function words + punctuation!)
        nox_top = sorted(cot_feats[m]["nox_dist"].items(), key=lambda kv: -kv[1])[:nox_top_k]
        nox_ser = {"|".join(k): round(float(v), 6) for k, v in nox_top}
        models_out[m] = {
            "id": m,
            "label": model_meta[m].get("label", m),
            "short": model_meta[m].get("short", model_meta[m].get("label", m)),
            "family": family_of[m],
            "benchmark": model_meta[m].get("bench", model_meta[m].get("benchmark", "reference")),
            "color": model_meta[m].get("color", "#4f46e5"),
            "archetype": model_meta[m].get("archetype", "none"),
            "is_anchor": m in valid_anchors,
            "n_tasks": cot_feats[m]["n_tasks"],
            "self_bd_floor": self_bd[m],
            "fw_mean": [round(float(x), 7) for x in fw_map[m]],
            "scalars": cot_feats[m]["scalars"],
            "discourse": cot_feats[m]["discourse"],
            "cog_roles": cot_feats[m]["cog_roles"],
            "cog_trans": [[round(float(x), 6) for x in row] for row in cot_feats[m]["cog_trans"]],
            "nox_dist": nox_ser,
        }

    pack = {
        "format": "think-compass-fingerprint-pack-v1",
        "note": "Zero-raw-text aggregate stylometric fingerprints only. No prompts, trajectories, or task content included.",
        "projector_file": proj_p.name,
        "func_words": list(NEUTRAL_FUNC_WORDS),
        "discourse_keys": sorted(DISCOURSE_PATTERNS.keys()),
        "cog_roles": list(COG_ROLES),
        "mu_fw": [round(float(x), 7) for x in mu_fw],
        "sd_fw": [round(float(x), 7) for x in sd_fw],
        "axes_lo": [round(float(x), 6) for x in axes_lo],
        "axes_hi": [round(float(x), 6) for x in axes_hi],
        "anchors": valid_anchors,
        "anchor_min_gap": anchor_min_gap,
        "anchor_sig_base": sig_base,
        "a_bar": [round(float(x), 6) for x in a_bar],
        "q_mat": [[round(float(x), 6) for x in row] for row in q_mat],
        "models": models_out,
    }
    pack_p.write_text(json.dumps(pack, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return pack_p, proj_p


def score_against_pack(
    model_path: Union[str, Path],
    pack_path: Union[str, Path],
    label: Optional[str] = None,
    max_records: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Score any user trajectory JSONL against a zero-text Reference Fingerprint Pack."""
    pack_p = Path(pack_path).resolve()
    pack = json.loads(pack_p.read_text(encoding="utf-8"))
    trajs = load_trajectories(model_path, max_records=max_records)
    prof = compute_cot_profile(trajs, seed=seed)
    if prof is None:
        raise ValueError(f"No usable CoT reasoning turns found in {model_path}")

    cand_label = label or Path(model_path).stem
    mu_fw = np.array(pack["mu_fw"], dtype=np.float64)
    sd_fw = np.maximum(np.array(pack["sd_fw"], dtype=np.float64), 1e-9)
    z_cand = (prof["fw_mean"] - mu_fw) / sd_fw

    # Split-half self-BD of candidate
    rng = np.random.default_rng(seed)
    tf = prof["task_fw"]
    if len(tf) >= 4:
        svals = []
        for _ in range(8):
            perm = rng.permutation(len(tf))
            h1 = (tf[perm[: len(tf) // 2]].mean(axis=0) - mu_fw) / sd_fw
            h2 = (tf[perm[len(tf) // 2 :]].mean(axis=0) - mu_fw) / sd_fw
            svals.append(float(np.mean(np.abs(h1 - h2))))
        cand_self_bd = round(float(np.mean(svals)), 3)
    else:
        cand_self_bd = 0.0

    # Project candidate through frozen SVD-48 & MLP-64 projectors (if present)
    proj_p = pack_p.parent / pack.get("projector_file", "")
    svd_cos_map: Dict[str, float] = {}
    mlp_cos_map: Dict[str, float] = {}
    if proj_p.exists():
        z_npz = np.load(proj_p, allow_pickle=False)
        ref_order = [str(x) for x in z_npz["models"]]

        # SVD-48 on function words + punct
        skel_docs = []
        for doc in prof["prose_docs"][:100]:
            toks = [
                t.lower() if t.lower() in FUNC_SET else t
                for t in SKEL_TOK_RE.findall(doc)
                if t.lower() in FUNC_SET or t in SKELETON_PUNCT
            ]
            if len(toks) >= 12:
                skel_docs.append(" ".join(toks))
        if skel_docs:
            x48 = _manual_tfidf(skel_docs, [str(x) for x in z_npz["svd48_vocab"]], z_npz["svd48_idf"])
            e48 = x48 @ z_npz["svd48_components"].T
            e48 /= np.linalg.norm(e48, axis=1, keepdims=True) + 1e-12
            c48 = e48.mean(axis=0)
            ref48 = z_npz["svd48_centroids"]
            for i, rm in enumerate(ref_order):
                svd_cos_map[rm] = round(float(1.0 - cosine(c48, ref48[i])), 4) if np.linalg.norm(c48) > 0 else 0.0

        # MLP-64 on W-masked style skeleton
        txts, _ = sample_masked_chunks(trajs)
        wskels = [to_style_skeleton(t) for t in txts]
        if wskels:
            xw = _manual_tfidf(wskels, [str(x) for x in z_npz["mlp_vocab"]], z_npz["mlp_idf"])
            xs = xw @ z_npz["mlp_svd_components"].T
            xs /= np.linalg.norm(xs, axis=1, keepdims=True) + 1e-12
            h1 = np.maximum(0.0, xs @ z_npz["mlp_W0"] + z_npz["mlp_b0"])
            h2 = np.maximum(0.0, h1 @ z_npz["mlp_W1"] + z_npz["mlp_b1"])
            h2 /= np.linalg.norm(h2, axis=1, keepdims=True) + 1e-12
            c_mlp = h2.mean(axis=0) - z_npz["mlp_mu"]
            ref_mlp = z_npz["mlp_centroids"] - z_npz["mlp_mu"]
            for i, rm in enumerate(ref_order):
                if np.linalg.norm(c_mlp) > 0 and np.linalg.norm(ref_mlp[i]) > 0:
                    mlp_cos_map[rm] = round(float(1.0 - cosine(c_mlp, ref_mlp[i])), 4)
                else:
                    mlp_cos_map[rm] = 0.0

    # Pairwise comparison against EVERY reference model in the pack
    dkeys = pack["discourse_keys"]
    d_cand = np.array([math.log1p(prof["discourse"].get(k, 0.0)) for k in dkeys], dtype=np.float64)
    cand_nox = {"|".join(k): float(v) for k, v in prof["nox_dist"].items()}
    t_cand = prof["cog_trans"].ravel()
    p_cand = prof["fw_mean"] / (prof["fw_mean"].sum() + 1e-12)

    ref_models = pack["models"]
    comparisons: List[Dict[str, Any]] = []
    bd_by_ref: Dict[str, float] = {}
    disc_by_ref: Dict[str, float] = {}

    for rm, rinfo in ref_models.items():
        fw_r = np.array(rinfo["fw_mean"], dtype=np.float64)
        z_r = (fw_r - mu_fw) / sd_fw
        bd = float(np.mean(np.abs(z_cand - z_r)))
        bd_sim = round(math.exp(-((bd / 1.15) ** 1.7)) * 100.0, 1)
        cos_d = float(cosine(z_cand, z_r))
        js_s = round(float((1.0 - jensenshannon(p_cand, fw_r / (fw_r.sum() + 1e-12))) * 100.0), 1)
        nox_s = round(compute_bhattacharyya(cand_nox, rinfo["nox_dist"]), 1)

        d_r = np.array([math.log1p(rinfo["discourse"].get(k, 0.0)) for k in dkeys], dtype=np.float64)
        disc_c = round(float(1.0 - cosine(d_cand, d_r)), 3) if (np.linalg.norm(d_cand) > 0 and np.linalg.norm(d_r) > 0) else 0.0

        t_r = np.array(rinfo["cog_trans"], dtype=np.float64).ravel()
        cog_s = round(float((1.0 - jensenshannon(t_cand / (t_cand.sum() + 1e-12), t_r / (t_r.sum() + 1e-12))) * 100.0), 1) if (t_cand.sum() > 0 and t_r.sum() > 0) else 0.0

        svd_c = svd_cos_map.get(rm, 0.0)
        mlp_c = mlp_cos_map.get(rm)
        neural_term = math.sqrt(max(0.0, 1.0 - (mlp_c if mlp_c is not None else svd_c)))
        d_fus = 0.44 * (bd / 1.15) + 0.20 * cos_d + 0.14 * math.sqrt(max(0.0, 1.0 - disc_c)) + 0.22 * neural_term
        fus_sim = round(math.exp(-((d_fus / 0.88) ** 1.75)) * 100.0, 1)

        bd_by_ref[rm] = bd
        disc_by_ref[rm] = disc_c
        comparisons.append(
            {
                "id": rm,
                "label": rinfo["label"],
                "family": rinfo["family"],
                "is_anchor": rinfo.get("is_anchor", False),
                "fusion_sim": fus_sim,
                "bd": round(bd, 4),
                "bd_sim": bd_sim,
                "cos_delta": round(cos_d, 4),
                "js_sim": js_s,
                "nox_bc": nox_s,
                "disc_cos": disc_c,
                "svd_emb_cos": round(svd_c, 3),
                "neural_mlp_cos": round(mlp_c, 3) if mlp_c is not None else None,
                "cog_trans_sim": cog_s,
            }
        )

    comparisons.sort(key=lambda x: -x["fusion_sim"])

    # Decoupled Anchor Affinities & QR Orthogonal OOD verdict
    anchors = pack["anchors"]
    a_bar = np.array(pack["a_bar"], dtype=np.float64)
    q_mat = np.array(pack["q_mat"], dtype=np.float64)
    sig_base = pack["anchor_sig_base"]
    anchor_min_gap = float(pack["anchor_min_gap"])

    affinities: Dict[str, float] = {}
    signatures: Dict[str, float] = {}
    for a in anchors:
        arch = ref_models[a].get("archetype", "none")
        sig_v = min(1.0, _archetype_signature(prof, arch) / max(1e-6, float(sig_base.get(a, 1.0)))) if arch != "none" else 1.0
        signatures[a] = round(sig_v * 100.0, 1)
        tau = 1.40 if arch == "structured" else 1.05
        lex = math.exp(-((bd_by_ref[a] / tau) ** 1.7))
        em = max(0.0, (svd_cos_map.get(a, 0.0) - 0.15) / 0.85)
        dc_s = max(0.0, (disc_by_ref[a] - 0.35) / 0.65) ** 1.4
        core = 0.45 * lex + 0.30 * em + 0.25 * dc_s
        aff = (max(0.0, core) ** 0.58) * (max(0.0, sig_v) ** 0.42) * 100.0 if arch != "none" else max(0.0, core) * 100.0
        affinities[a] = round(aff, 1)

    d_vec = z_cand - a_bar
    norm2 = float(np.dot(d_vec, d_vec))
    orth = d_vec - q_mat @ (q_mat.T @ d_vec)
    res_pct = 0.0 if norm2 < 1e-12 else round(float(np.dot(orth, orth)) / norm2 * 100.0, 1)
    orth_bd = round(float(np.mean(np.abs(orth))), 3)
    min_anc_bd = round(min(bd_by_ref[a] for a in anchors), 3)
    nearest_anchor = min(anchors, key=lambda a: bd_by_ref[a])
    snr = round(min_anc_bd / max(0.20, cand_self_bd), 2)

    vals_sorted = sorted(affinities.values(), reverse=True)
    top1 = vals_sorted[0]
    top2 = vals_sorted[1] if len(vals_sorted) > 1 else 0.0
    if min_anc_bd >= anchor_min_gap * 0.98 or (orth_bd >= 0.90 and top1 < 62.0) or top1 < 45.0:
        verdict = "ood"
    elif top1 >= 65.0 and (top1 - top2) >= 18.0:
        verdict = "tight"
    elif top2 >= 48.0 and (top1 - top2) < 18.0:
        verdict = "hybrid"
    else:
        verdict = "biased"

    # 3-Axis Coordinates projected onto the reference scale
    sc, dc = prof["scalars"], prof["discourse"]
    raw_ax = np.array(
        [
            -sc["article_per_1k"] / 40.0
            - sc["copula_per_1k"] / 15.0
            + sc["need_bare_ratio"] * 2.2
            + sc["tele_start_pct"] / 4.0
            - sc["func_word_per_1k"] / 120.0,
            math.log1p(dc["let_me"]) * 0.9
            + math.log1p(dc["hmm"]) * 0.7
            + math.log1p(dc["actually"]) * 0.6
            + sc["i_vs_we"] * 2.0
            + math.log1p(sc["em_dash_10k"]) * 0.6
            - math.log1p(dc["we_can"]) * 0.5
            - math.log1p(dc["lets"]) * 0.3,
            math.log1p(sc["bullet_pct"]) * 0.9
            + math.log1p(sc["bold_md_10k"]) * 0.95
            + math.log1p(sc["exclaim_10k"]) * 1.15
            + math.log1p(sc["allcaps_1k"]) * 0.85,
        ],
        dtype=np.float64,
    )
    lo = np.array(pack["axes_lo"], dtype=np.float64)
    hi = np.array(pack["axes_hi"], dtype=np.float64)
    ax_scaled = np.clip((raw_ax - lo) / (hi - lo + 1e-12) * 90.0 + 5.0, 0.0, 100.0)

    return {
        "candidate": {
            "label": cand_label,
            "n_trajectories": len(trajs),
            "n_tasks": prof["n_tasks"],
            "self_bd_floor": cand_self_bd,
            "audit": prof["audit"],
            "scalars": prof["scalars"],
            "discourse": prof["discourse"],
            "axes_3d": {
                "x_compress": round(float(ax_scaled[0]), 1),
                "y_introspect": round(float(ax_scaled[1]), 1),
                "z_structure": round(float(ax_scaled[2]), 1),
            },
        },
        "anchor_scoring": {
            "anchors": [{"id": a, "label": ref_models[a]["label"], "affinity": affinities[a], "signature": signatures[a], "bd": round(bd_by_ref[a], 3)} for a in anchors],
            "verdict": verdict,
            "nearest_anchor": nearest_anchor,
            "min_anchor_bd": min_anc_bd,
            "orth_bd": orth_bd,
            "subspace_residual_pct": res_pct,
            "ood_snr": snr,
            "anchor_min_gap": anchor_min_gap,
        },
        "ranking": comparisons,
    }


def render_score_markdown(res: Dict[str, Any]) -> str:
    """Render a concise Markdown scorecard for `think-compass score`."""
    c = res["candidate"]
    a = res["anchor_scoring"]
    aud = c["audit"]
    lines = [
        f"# ThinkCompass Scorecard — {c['label']}",
        "",
        f"- **RAW CoT Audit**: `{aud['verdict']}` (gerund openers: {aud['gerund_opener_pct']}%, `I'm <v>ing`: {aud['im_ving_per_10k']}/10k)",
        f"- **Verdict**: `{a['verdict']}` | Min Anchor BD: `{a['min_anchor_bd']:.3f}` (gap `{a['anchor_min_gap']:.3f}`) | Orth BD: `{a['orth_bd']:.3f}` ({a['subspace_residual_pct']}%)",
        f"- **3-Axis Spectrum**: X (Compression) `{c['axes_3d']['x_compress']}` · Y (Introspection) `{c['axes_3d']['y_introspect']}` · Z (Structure) `{c['axes_3d']['z_structure']}`",
        "",
        "## Independent Anchor Affinities (0–100%, Unnormalized)",
        "",
        "| Reference Anchor | Independent Affinity | Signature Gate | Absolute BD |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for item in a["anchors"]:
        lines.append(f"| {item['label']} | **{item['affinity']:.1f}%** | {item['signature']:.1f}% | {item['bd']:.3f} |")

    lines.extend(
        [
            "",
            "## Similarity Ranking Against All Reference Models",
            "",
            "| Rank | Reference Model | Family | Fusion Sim | BD Sim (BD) | NoX % | Neural MLP | Discourse |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for idx, r in enumerate(res["ranking"], 1):
        mlp_s = f"{r['neural_mlp_cos']:+.3f}" if r["neural_mlp_cos"] is not None else "—"
        lines.append(
            f"| {idx} | {r['label']} | {r['family']} | **{r['fusion_sim']:.1f}%** | "
            f"{r['bd_sim']:.1f}% ({r['bd']:.2f}) | {r['nox_bc']:.1f}% | {mlp_s} | {r['disc_cos']:+.2f} |"
        )
    lines.append("")
    return "\n".join(lines)
