"""Open-set topic-free neural style representation (MLP-64 + Shrinkage LDA + optional ONNX BGE).

Replaces all open-class content words with `W` so neural encoders learn pure syntactic,
discourse, and punctuation style rather than benchmark topic shortcuts.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cosine
from sklearn.decomposition import TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier

from .masking import mask_topic_free, to_style_skeleton
from .schema import Trajectory

MAX_CHUNKS_PER_MODEL = 320
MIN_WORDS_CHUNK = 25
MAX_TURNS_PER_TRAJ = 12


def sample_masked_chunks(
    trajs: Sequence[Trajectory],
    max_chunks: int = MAX_CHUNKS_PER_MODEL,
    min_words: int = MIN_WORDS_CHUNK,
) -> Tuple[List[str], List[str]]:
    """Task-balanced strided sampling of topic-masked CoT chunks."""
    by_task: Dict[str, List[str]] = collections.defaultdict(list)
    for r in trajs:
        cots = [t.cot.strip() for t in r.turns if len(t.cot.split()) >= min_words]
        if not cots:
            continue
        if len(cots) > MAX_TURNS_PER_TRAJ:
            step = len(cots) / float(MAX_TURNS_PER_TRAJ)
            cots = [cots[int(i * step)] for i in range(MAX_TURNS_PER_TRAJ)]
        for c in cots:
            mc = mask_topic_free(c[:7000])
            ws = mc.split()
            if len(ws) < min_words:
                continue
            if len(ws) >= 480:
                for k in range(min(3, len(ws) // 220)):
                    by_task[r.task_id].append(" ".join(ws[k * 220 : (k + 1) * 220]))
            else:
                by_task[r.task_id].append(" ".join(ws[:240]))

    tids = sorted(by_task.keys())
    picked_texts: List[str] = []
    picked_tids: List[str] = []
    idx = 0
    while len(picked_texts) < max_chunks:
        added = False
        for tid in tids:
            lst = by_task[tid]
            if idx < len(lst):
                picked_texts.append(lst[idx])
                picked_tids.append(tid)
                added = True
                if len(picked_texts) >= max_chunks:
                    break
        if not added:
            break
        idx += 1
    return picked_texts, picked_tids


def _centered_cos_matrix(
    x_full: np.ndarray,
    models: Sequence[str],
    slices: Dict[str, Tuple[int, int]],
    family_of: Dict[str, str],
) -> Dict[str, Dict[str, float]]:
    fams = collections.Counter(family_of.get(m, m) for m in models)
    ws = np.array([1.0 / fams[family_of.get(m, m)] for m in models], dtype=np.float64)
    ws /= ws.sum()
    cs = {m: x_full[slices[m][0] : slices[m][1]].mean(axis=0) for m in models}
    mu = sum(w * cs[m] for w, m in zip(ws, models))
    cc = {m: cs[m] - mu for m in models}
    mat: Dict[str, Dict[str, float]] = {m1: {} for m1 in models}
    for m1 in models:
        for m2 in models:
            if m1 == m2 or np.linalg.norm(cc[m1]) == 0 or np.linalg.norm(cc[m2]) == 0:
                mat[m1][m2] = 1.0 if m1 == m2 else 0.0
            else:
                mat[m1][m2] = round(float(1.0 - cosine(cc[m1], cc[m2])), 4)
    return mat


def _optional_bge_encode(
    texts_by_m: Dict[str, List[str]],
    models: Sequence[str],
    cache_dir: Optional[Path],
    model_repo: str = "BAAI/bge-small-en-v1.5",
) -> Optional[np.ndarray]:
    """Optional CPU ONNX BGE-small semantic encoding (requires `think-compass[neural]`)."""
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
    except ImportError:
        return None

    cdir = (cache_dir or Path.home() / ".cache" / "think-compass") / "bge-small-en-v1.5"
    cdir.mkdir(parents=True, exist_ok=True)
    onnx_p = cdir / "model.onnx"
    tok_p = cdir / "tokenizer.json"
    if not (onnx_p.exists() and tok_p.exists() and onnx_p.stat().st_size > 10_000_000):
        p1 = hf_hub_download(repo_id=model_repo, filename="onnx/model.onnx", local_dir=str(cdir))
        p2 = hf_hub_download(repo_id=model_repo, filename="tokenizer.json", local_dir=str(cdir))
        if Path(p1).resolve() != onnx_p.resolve():
            onnx_p.write_bytes(Path(p1).read_bytes())
        tok_p = Path(p2)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_p), opts, providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess.get_inputs()}
    tok = Tokenizer.from_file(str(tok_p))
    tok.enable_truncation(max_length=256)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")

    all_texts = [t for m in models for t in texts_by_m[m]]
    out_vecs = []
    for i in range(0, len(all_texts), 64):
        encs = tok.encode_batch(all_texts[i : i + 64])
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in in_names:
            feeds["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
        hidden = sess.run(None, feeds)[0]
        cls = hidden[:, 0, :].astype(np.float32)
        cls /= np.linalg.norm(cls, axis=1, keepdims=True) + 1e-12
        out_vecs.append(cls)
    return np.vstack(out_vecs)


def compute_neural_style_matrices(
    trajs_by_model: Dict[str, Sequence[Trajectory]],
    models: Sequence[str],
    family_of: Dict[str, str],
    enable_bge: bool = False,
    cache_dir: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit open-set topic-free MLP-64 and Shrinkage LDA style representations."""
    texts_by_m: Dict[str, List[str]] = {}
    skels_by_m: Dict[str, List[str]] = {}
    slices: Dict[str, Tuple[int, int]] = {}
    all_skels: List[str] = []
    y_all: List[int] = []
    cursor = 0

    usable: List[str] = []
    for m in models:
        txts, _ = sample_masked_chunks(trajs_by_model[m])
        if len(txts) < 2:
            continue
        usable.append(m)
        texts_by_m[m] = txts
        sks = [to_style_skeleton(t) for t in txts]
        skels_by_m[m] = sks
        slices[m] = (cursor, cursor + len(sks))
        all_skels.extend(sks)
        y_all.extend([len(usable) - 1] * len(sks))
        cursor += len(sks)

    if len(usable) < 2 or len(all_skels) < 6:
        return {"matrices": {}, "info": {"enabled": False, "reason": "Insufficient chunks for neural style modeling."}}

    y_arr = np.array(y_all, dtype=np.int32)
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=12000, token_pattern=r"\S+", sublinear_tf=True)
    x_tfidf = vec.fit_transform(all_skels)
    n_svd = max(4, min(192, x_tfidf.shape[0] - 1, x_tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_svd, random_state=seed)
    x_skel = svd.fit_transform(x_tfidf).astype(np.float32)
    x_skel /= np.linalg.norm(x_skel, axis=1, keepdims=True) + 1e-12

    # 64-d nonlinear neural bottleneck
    h1_dim = min(160, max(32, n_svd))
    h2_dim = min(64, h1_dim)
    mlp = MLPClassifier(
        hidden_layer_sizes=(h1_dim, h2_dim),
        alpha=0.03,
        max_iter=150,
        early_stopping=len(y_arr) >= 60,
        random_state=seed,
    )
    mlp.fit(x_skel, y_arr)
    h1 = np.maximum(0.0, x_skel @ mlp.coefs_[0] + mlp.intercepts_[0])
    h2 = np.maximum(0.0, h1 @ mlp.coefs_[1] + mlp.intercepts_[1])
    h2 /= np.linalg.norm(h2, axis=1, keepdims=True) + 1e-12
    mlp_cos = _centered_cos_matrix(h2, usable, slices, family_of)

    # Open-set Shrinkage LDA metric space
    matrices: Dict[str, Dict[str, Dict[str, float]]] = {"neural_mlp_cos": mlp_cos}
    if len(usable) >= 3:
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
        lda.fit(x_skel, y_arr)
        dim_lda = min(16, len(usable) - 1, lda.scalings_.shape[1])
        proj_w = np.real(lda.scalings_[:, :dim_lda]).astype(np.float32)
        z_lda = (x_skel - x_skel.mean(axis=0)) @ proj_w
        matrices["neural_metric_cos"] = _centered_cos_matrix(z_lda, usable, slices, family_of)

    bge_enabled = False
    if enable_bge:
        x_bge = _optional_bge_encode(texts_by_m, usable, cache_dir=cache_dir)
        if x_bge is not None:
            matrices["neural_bge_cos"] = _centered_cos_matrix(x_bge, usable, slices, family_of)
            bge_enabled = True

    return {
        "matrices": matrices,
        "info": {
            "enabled": True,
            "bge_enabled": bge_enabled,
            "models_encoded": usable,
            "chunks_per_model": {m: slices[m][1] - slices[m][0] for m in usable},
        },
    }
