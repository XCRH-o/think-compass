"""Golden-8 topic-free Chain-of-Thought and final-response stylometry engine."""

from __future__ import annotations

import collections
import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cosine, jensenshannon
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .audit import audit_cot_texts
from .masking import (
    ARTICLES,
    COPULAS,
    FUNC_SET,
    NEUTRAL_FUNC_WORDS,
    PRON_I,
    PRON_WE,
    SENT_SPLIT_RE,
    SKELETON_PUNCT,
    SKEL_TOK_RE,
    TECH_CAPS,
    WORD_RE,
    extract_nox_trigrams,
    strip_prose,
    tokenize_words,
)
from .schema import Trajectory

CN_RE = re.compile(r"[\u4e00-\u9fff]")
CONTR_RE = re.compile(
    r"\b(?:i|we|you|it|that|there|here|let|don|doesn|didn|won|can|couldn|shouldn|wouldn|isn|aren|wasn|weren|haven|hasn|hadn)['’](?:ll|m|ve|re|s|d|t)\b",
    re.IGNORECASE,
)
TELE_START_RE = re.compile(
    r"(?:^|[.!?\n]\s*)(?:need|should|must|check|verify|inspect|test|run|also|still|maybe|probably|better|careful|note|remember|ensure|avoid|keep|use|read|write|parse|build|fix|confirm)\s+[a-z]",
    re.IGNORECASE,
)

DISCOURSE_PATTERNS: Dict[str, str] = {
    "wait": r"\bwait\b",
    "hmm": r"\bhmm+\b",
    "actually": r"\bactually\b",
    "lets": r"\blet['’]s\b",
    "let_me": r"\blet me\b",
    "we_can": r"\bwe can\b",
    "we_need": r"\bwe need\b",
    "i_can": r"\bi can\b",
    "i_need": r"\bi need\b",
    "should_bare": r"(?:^|[.!?\n]\s*)should\b",
    "need_to": r"\bneed to\b",
    "need_bare": r"\bneed (?!to\b|a\b|an\b|the\b|more\b|any\b|some\b|this\b|that\b|all\b|both\b|only\b|not\b|it\b|them\b|for\b|of\b|in\b|on\b|at\b)[a-z]{3,}\b",
    "maybe": r"\bmaybe\b",
    "perhaps": r"\bperhaps\b",
    "probably": r"\bprobably\b",
    "verify": r"\bverif(?:y|ying|ied|ication)\b",
    "double_check": r"\bdouble[- ]check\b",
    "ensure": r"\bensure\b",
    "exact": r"\bexact(?:ly)?\b",
    "okay_ok": r"\b(?:okay|ok)\b",
    "good_excl": r"(?:^|[.!?\n]\s*)(?:good|great|nice)[.!,\s]",
    "im_ving": r"\bi['’]m\s+[a-z]+ing\b",
    "ill": r"\bi['’]ll\b",
    "looks_like": r"\blooks like\b",
    "concise": r"\bconcise\b",
}
C_DISC = {k: re.compile(v, re.IGNORECASE) for k, v in DISCOURSE_PATTERNS.items()}

COG_ROLES = ["Orient", "Plan", "Hypothesize", "Deduce", "Verify", "Backtrack", "Commit"]
COG_PATTERNS = [
    ("Backtrack", re.compile(r"\b(wait|actually|hmm+|hold on|oops|no,|but wait|scratch that|wrong|mistake|instead|reconsider|not quite|never ?mind)\b", re.I)),
    ("Verify", re.compile(r"\b(verify|double[- ]check|sanity[- ]check|confirm|make sure|ensure|passed|matches|validat|check if|check that|assert)\b", re.I)),
    ("Plan", re.compile(r"\b(plan|first,|next,|step \d|strategy|let['’]s start|i['’]ll start|we should|i should|need to|outline|todo)\b", re.I)),
    ("Hypothesize", re.compile(r"\b(maybe|perhaps|might|could be|probably|suspect|hypothesis|likely|if we|what if|wonder|seems|looks like)\b", re.I)),
    ("Commit", re.compile(r"\b(let['’]s run|let me run|let['’]s edit|let['’]s write|let me inspect|let['’]s check|ready|submit|done\.|complete|now run|now write|now edit)\b", re.I)),
    ("Orient", re.compile(r"\b(the task|user asks|file contains|output shows|we see|looking at|in the|directory|error says|traceback|failed with)\b", re.I)),
]


def tag_cog_role(sent: str) -> str:
    for role, pat in COG_PATTERNS:
        if pat.search(sent):
            return role
    return "Deduce"


def family_weighted_mean_std(
    vec_by_model: Dict[str, np.ndarray],
    models: Sequence[str],
    family_of: Dict[str, str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Equal weight per model family so multi-checkpoint families do not skew z-scores."""
    fam_groups: Dict[str, List[np.ndarray]] = collections.defaultdict(list)
    for m in models:
        fam_groups[family_of.get(m, m)].append(vec_by_model[m])
    fam_vecs = np.array([np.mean(vs, axis=0) for vs in fam_groups.values()], dtype=np.float64)
    mu = fam_vecs.mean(axis=0)
    sd = fam_vecs.std(axis=0, ddof=0) + 1e-12
    return mu, sd


def build_char_lm(text: str, order: int = 5, max_chars: int = 200000) -> Dict[str, Any]:
    """Witten-Bell smoothed character n-gram language model for asymmetric cross-entropy."""
    s = re.sub(r"\s+", " ", text.lower())[:max_chars]
    counts: List[collections.Counter[str]] = [collections.Counter() for _ in range(order)]
    ctx_totals: List[collections.Counter[str]] = [collections.Counter() for _ in range(order)]
    ctx_types: List[collections.Counter[str]] = [collections.Counter() for _ in range(order)]
    vocab = set(s)
    v_size = max(30, len(vocab))
    for k in range(1, order + 1):
        ck = counts[k - 1]
        totk = ctx_totals[k - 1]
        typk = ctx_types[k - 1]
        for i in range(len(s) - k + 1):
            ng = s[i : i + k]
            ctx = ng[:-1]
            if ck[ng] == 0:
                typk[ctx] += 1
            ck[ng] += 1
            totk[ctx] += 1
    return {"order": order, "counts": counts, "totals": ctx_totals, "types": ctx_types, "V": v_size}


def eval_char_lm_bpc(lm: Dict[str, Any], text: str, max_chars: int = 60000) -> float:
    """Compute bits-per-character cross-entropy under a fitted Witten-Bell character LM."""
    s = re.sub(r"\s+", " ", text.lower())[:max_chars]
    order = lm["order"]
    counts, totals, types, v_size = lm["counts"], lm["totals"], lm["types"], lm["V"]
    if len(s) <= order:
        return 0.0
    total_bits = 0.0
    n_chars = len(s) - order + 1
    for i in range(order - 1, len(s)):
        p = 1.0 / v_size
        for k in range(1, order + 1):
            ng = s[i - k + 1 : i + 1]
            ctx = ng[:-1]
            c_tot = totals[k - 1].get(ctx, 0)
            if c_tot > 0:
                t_cnt = types[k - 1].get(ctx, 1)
                c_ng = counts[k - 1].get(ng, 0)
                p = (c_ng + t_cnt * p) / (c_tot + t_cnt)
        total_bits += -math.log2(max(p, 1e-12))
    return total_bits / max(1, n_chars)


def compute_bhattacharyya(d1: Dict[Any, float], d2: Dict[Any, float]) -> float:
    keys = set(d1.keys()) & set(d2.keys())
    s1 = sum(d1.values()) or 1.0
    s2 = sum(d2.values()) or 1.0
    return float(sum(math.sqrt((d1[k] / s1) * (d2[k] / s2)) for k in keys) * 100.0)


def compute_js_sim(d1: Dict[Any, float], d2: Dict[Any, float]) -> float:
    keys = sorted(set(d1.keys()) | set(d2.keys()))
    if not keys:
        return 0.0
    v1 = np.array([d1.get(k, 0.0) for k in keys], dtype=float)
    v2 = np.array([d2.get(k, 0.0) for k in keys], dtype=float)
    if v1.sum() == 0 or v2.sum() == 0:
        return 0.0
    return float((1.0 - jensenshannon(v1 / v1.sum(), v2 / v2.sum())) * 100.0)


def compute_cot_profile(trajs: Sequence[Trajectory], seed: int = 42) -> Optional[Dict[str, Any]]:
    """Extract task-equal-weighted Golden-8 CoT stylometric features for a single model."""
    by_task: Dict[str, List[Trajectory]] = collections.defaultdict(list)
    for r in trajs:
        by_task[r.task_id].append(r)

    task_fw: List[np.ndarray] = []
    task_nox: List[collections.Counter] = []
    task_open3: List[collections.Counter] = []
    task_cog_trans: List[np.ndarray] = []
    task_cog_roles: List[np.ndarray] = []
    task_scalars: List[Dict[str, float]] = []
    task_disc: List[Dict[str, float]] = []
    all_prose_chunks: List[str] = []
    all_raw_cots: List[str] = []

    r2i = {role: idx for idx, role in enumerate(COG_ROLES)}

    for _, t_recs in by_task.items():
        trial_fws, trial_noxs, trial_sc, trial_dc, trial_op3, trial_ct, trial_cr = [], [], [], [], [], [], []
        for r in t_recs:
            cots = [t.cot for t in r.turns if t.cot.strip()]
            if not cots:
                continue
            all_raw_cots.extend(cots[:6])
            if len(cots) > 35:
                step = len(cots) / 35.0
                cots = [cots[int(i * step)] for i in range(35)]

            fw_c: collections.Counter[str] = collections.Counter()
            fw_tot = 0
            nox_c: collections.Counter = collections.Counter()
            op3_c: collections.Counter[str] = collections.Counter()
            cog_t = np.zeros((len(COG_ROLES), len(COG_ROLES)), dtype=np.float64)
            cog_r = np.zeros(len(COG_ROLES), dtype=np.float64)
            valid_prose: List[str] = []
            valid_raw: List[str] = []

            for c in cots:
                pr = strip_prose(c)
                ws = tokenize_words(pr)
                nw = len(ws)
                if 15 <= nw <= 1500:
                    valid_prose.append(pr)
                    valid_raw.append(c)
                    for w in ws:
                        if w in FUNC_SET:
                            fw_c[w] += 1
                    fw_tot += nw
                    nox_c.update(extract_nox_trigrams(pr))
                    if len(ws) >= 3:
                        op3_c[" ".join(ws[:3])] += 1
                    sents = [s.strip() for s in SENT_SPLIT_RE.split(pr) if len(s.strip()) >= 8]
                    prev_ri: Optional[int] = None
                    for s in sents[:30]:
                        ri = r2i[tag_cog_role(s)]
                        cog_r[ri] += 1
                        if prev_ri is not None:
                            cog_t[prev_ri, ri] += 1
                        prev_ri = ri

            if not valid_prose:
                for c in cots[:20]:
                    pr = strip_prose(c)
                    ws = tokenize_words(pr)[:1500]
                    if len(ws) >= 8:
                        valid_prose.append(" ".join(ws))
                        valid_raw.append(c[:8000])
                        for w in ws:
                            if w in FUNC_SET:
                                fw_c[w] += 1
                        fw_tot += len(ws)
                        nox_c.update(extract_nox_trigrams(pr[:8000]))

            if fw_tot < 10:
                continue

            joined_pr = "\n".join(valid_prose)
            joined_raw = "\n".join(valid_raw)
            all_prose_chunks.append(joined_pr[:4000])

            ws_all = tokenize_words(joined_pr)
            nw = max(1, len(ws_all))
            nc_raw = max(1, len(joined_raw))
            wc = collections.Counter(ws_all)

            sents = [s.strip() for s in SENT_SPLIT_RE.split(joined_pr) if len(s.strip()) >= 3]
            slens = [len(WORD_RE.findall(s)) for s in sents]
            slens = [x for x in slens if x > 0] or [1]
            s_arr = np.array(slens, dtype=float)
            burst = float(s_arr.std() / (s_arr.mean() + 1e-9))
            ac1 = float(np.corrcoef(s_arr[:-1], s_arr[1:])[0, 1]) if len(s_arr) > 4 and s_arr.std() > 0 else 0.0

            raw_alpha = re.findall(r"[A-Za-z]+", joined_raw)
            allcaps = sum(1 for w in raw_alpha if len(w) >= 3 and w.isupper() and w not in TECH_CAPS)
            nb = len(C_DISC["need_bare"].findall(joined_pr))
            nt = len(C_DISC["need_to"].findall(joined_pr))
            ir = sum(wc[w] for w in PRON_I) / nw * 1000.0
            wr = sum(wc[w] for w in PRON_WE) / nw * 1000.0

            sc = {
                "article_per_1k": sum(wc[w] for w in ARTICLES) / nw * 1000.0,
                "copula_per_1k": sum(wc[w] for w in COPULAS) / nw * 1000.0,
                "func_word_per_1k": sum(wc[w] for w in FUNC_SET) / nw * 1000.0,
                "need_bare_ratio": nb / (nb + nt + 1e-9) if (nb + nt) > 0 else 0.0,
                "tele_start_pct": len(TELE_START_RE.findall(joined_pr)) / max(1, len(slens)) * 100.0,
                "i_vs_we": ir / (ir + wr + 1e-9) if (ir + wr) > 0 else 0.5,
                "contraction_1k": len(CONTR_RE.findall(joined_pr)) / nw * 1000.0,
                "mean_sent_len": float(s_arr.mean()),
                "short_sent_pct": float(np.mean(s_arr < 6) * 100.0),
                "burstiness": burst,
                "sent_ac1": ac1,
                "em_dash_10k": (joined_raw.count("—") + joined_raw.count("--")) / nc_raw * 10000.0,
                "semicolon_10k": joined_raw.count(";") / nc_raw * 10000.0,
                "question_10k": joined_raw.count("?") / nc_raw * 10000.0,
                "exclaim_10k": joined_raw.count("!") / nc_raw * 10000.0,
                "double_excl_10k": joined_raw.count("!!") / nc_raw * 10000.0,
                "arrow_10k": (joined_raw.count("→") + joined_raw.count("->")) / nc_raw * 10000.0,
                "bold_md_10k": len(re.findall(r"\*\*[^*\n]{2,60}\*\*", joined_raw)) / nc_raw * 10000.0,
                "bullet_pct": len(re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s+", joined_raw)) / max(1, joined_raw.count("\n") + 1) * 100.0,
                "allcaps_1k": allcaps / max(1, len(raw_alpha)) * 1000.0,
            }
            dc = {k: len(pat.findall(joined_pr)) / nw * 10000.0 for k, pat in C_DISC.items()}
            fw_vec = np.array([fw_c[w] / fw_tot for w in NEUTRAL_FUNC_WORDS], dtype=np.float64)

            trial_fws.append(fw_vec)
            trial_noxs.append(nox_c)
            trial_op3.append(op3_c)
            trial_ct.append(cog_t)
            trial_cr.append(cog_r)
            trial_sc.append(sc)
            trial_dc.append(dc)

        if not trial_fws:
            continue
        task_fw.append(np.mean(trial_fws, axis=0))
        tn: collections.Counter = collections.Counter()
        for c in trial_noxs:
            s = sum(c.values()) or 1
            for k, v in c.items():
                tn[k] += v / (s * len(trial_noxs))
        task_nox.append(tn)
        to: collections.Counter[str] = collections.Counter()
        for c in trial_op3:
            s = sum(c.values()) or 1
            for k, v in c.items():
                to[k] += v / (s * len(trial_op3))
        task_open3.append(to)
        t_ct = np.sum(trial_ct, axis=0)
        if t_ct.sum() > 0:
            t_ct = t_ct / t_ct.sum()
        task_cog_trans.append(t_ct)
        t_cr = np.sum(trial_cr, axis=0)
        if t_cr.sum() > 0:
            t_cr = t_cr / t_cr.sum()
        task_cog_roles.append(t_cr)
        task_scalars.append({k: float(np.mean([x[k] for x in trial_sc])) for k in trial_sc[0]})
        task_disc.append({k: float(np.mean([x[k] for x in trial_dc])) for k in trial_dc[0]})

    if not task_fw:
        return None

    n_t = len(task_fw)
    fw_mean = np.mean(task_fw, axis=0)
    nox_dist: collections.Counter = collections.Counter()
    for tn in task_nox:
        for k, v in tn.items():
            nox_dist[k] += v / n_t
    open3_dist: collections.Counter[str] = collections.Counter()
    for to in task_open3:
        for k, v in to.items():
            open3_dist[k] += v / n_t
    cog_trans = np.mean(task_cog_trans, axis=0)
    cog_roles = np.mean(task_cog_roles, axis=0)
    scalars = {k: float(np.mean([x[k] for x in task_scalars])) for k in task_scalars[0]}
    disc = {k: float(np.mean([x[k] for x in task_disc])) for k in task_disc[0]}
    audit_res = audit_cot_texts(all_raw_cots)

    rng = random.Random(seed)
    chunks = list(all_prose_chunks)
    rng.shuffle(chunks)
    split = max(1, len(chunks) // 2)
    lm_train_text = "\n".join(chunks[:split])
    lm_eval_text = "\n".join(chunks[split:]) or lm_train_text

    op3_tot = sum(open3_dist.values()) or 1.0
    top_open3 = [{"phrase": k, "pct": round(v / op3_tot * 100.0, 2)} for k, v in open3_dist.most_common(10)]

    row_sums = cog_trans.sum(axis=1, keepdims=True)
    cog_trans_row = np.divide(cog_trans, np.where(row_sums > 0, row_sums, 1.0)) * 100.0
    cog_trans_mat = [[round(float(cog_trans_row[i, j]), 1) for j in range(len(COG_ROLES))] for i in range(len(COG_ROLES))]

    return {
        "n_tasks": n_t,
        "task_fw": np.array(task_fw),
        "fw_mean": fw_mean,
        "nox_dist": dict(nox_dist.most_common(4000)),
        "open3_dist": dict(open3_dist.most_common(1000)),
        "top_open3": top_open3,
        "cog_trans": cog_trans,
        "cog_trans_mat": cog_trans_mat,
        "cog_roles": {COG_ROLES[i]: round(float(cog_roles[i] * 100.0), 2) for i in range(len(COG_ROLES))},
        "scalars": {k: round(v, 3) for k, v in scalars.items()},
        "discourse": {k: round(v, 2) for k, v in disc.items()},
        "audit": audit_res.to_dict(),
        "lm_train_text": lm_train_text,
        "lm_eval_text": lm_eval_text,
        "prose_docs": chunks[:160],
        "excerpts": [c[:480] for c in all_raw_cots if 80 <= len(c) <= 2000][:3],
    }


def compute_body_profile(trajs: Sequence[Trajectory]) -> Optional[Dict[str, Any]]:
    """Extract final-response (visible body) stylometry and formatting metrics."""
    final_bodies: List[str] = []
    for r in trajs:
        fin = ""
        for t in reversed(r.turns):
            if t.body.strip() and not t.tcs:
                fin = t.body.strip()
                break
        if not fin:
            for t in reversed(r.turns):
                if t.body.strip():
                    fin = t.body.strip()
                    break
        if fin:
            final_bodies.append(fin)

    if not final_bodies:
        return None

    fw_vecs: List[np.ndarray] = []
    metrics: List[Dict[str, float]] = []
    for b in final_bodies:
        pr = strip_prose(b)
        ws = tokenize_words(pr)
        nw = max(1, len(ws))
        wc = collections.Counter(ws)
        if nw >= 8:
            fw_vecs.append(np.array([wc[w] / nw for w in NEUTRAL_FUNC_WORDS], dtype=np.float64))
        metrics.append(
            {
                "words": float(len(b.split())),
                "article_1k": sum(wc[w] for w in ARTICLES) / nw * 1000.0,
                "copula_1k": sum(wc[w] for w in COPULAS) / nw * 1000.0,
                "i_1k": sum(wc[w] for w in PRON_I) / nw * 1000.0,
                "contraction_1k": len(CONTR_RE.findall(b)) / nw * 1000.0,
                "headers_1k": len(re.findall(r"(?m)^#{1,4}\s+", b)) / nw * 1000.0,
                "bullets_pct": len(re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s+", b)) / max(1, b.count("\n") + 1) * 100.0,
                "tables_pct": 100.0 if re.search(r"(?m)^\|.+\|\s*$", b) else 0.0,
                "bold_1k": len(re.findall(r"\*\*[^*\n]{2,60}\*\*", b)) / nw * 1000.0,
                "backtick_1k": b.count("`") / nw * 1000.0,
                "em_dash_1k": (b.count("—") + b.count("--")) / nw * 1000.0,
                "cjk_pct": 100.0 if CN_RE.search(b) else 0.0,
            }
        )

    fw_mean = np.mean(fw_vecs, axis=0) if fw_vecs else np.zeros(len(NEUTRAL_FUNC_WORDS))
    agg = {k: round(float(np.mean([m[k] for m in metrics])), 3) for k in metrics[0]}
    agg["median_words"] = round(float(np.median([m["words"] for m in metrics])), 1)
    agg["n_final_bodies"] = len(final_bodies)
    return {"fw_mean": fw_mean, "metrics": agg, "excerpts": [b[:450] for b in final_bodies[:3]]}


def compute_fightin_words(
    cot_feats: Dict[str, Dict[str, Any]],
    models: Sequence[str],
    min_count: int = 8,
    top_n: int = 12,
) -> Dict[str, List[Dict[str, Any]]]:
    """Monroe et al. (2008) Dirichlet Log-Odds distinctive terms per model vs. corpus rest."""
    m_counts: Dict[str, collections.Counter[str]] = {}
    bg: collections.Counter[str] = collections.Counter()
    for m in models:
        c: collections.Counter[str] = collections.Counter()
        for doc in cot_feats[m]["prose_docs"]:
            ws = tokenize_words(doc)
            c.update(ws)
            c.update(" ".join(p) for p in zip(ws, ws[1:]))
        m_counts[m] = c
        bg.update(c)
    vocab = [k for k, v in bg.items() if v >= min_count]
    bg_tot = sum(bg[k] for k in vocab)
    if not vocab or bg_tot == 0:
        return {m: [] for m in models}
    a0 = max(10.0, bg_tot * 0.05)

    out: Dict[str, List[Dict[str, Any]]] = {}
    for m in models:
        rest: collections.Counter[str] = collections.Counter()
        for m2 in models:
            if m2 != m:
                rest.update(m_counts[m2])
        n1 = sum(m_counts[m][k] for k in vocab)
        n2 = sum(rest[k] for k in vocab)
        scored = []
        for k in vocab:
            ak = (bg[k] / bg_tot) * a0 + 1e-6
            y1, y2 = m_counts[m][k], rest[k]
            d = math.log((y1 + ak) / (n1 + a0 - y1 - ak + 1e-9)) - math.log((y2 + ak) / (n2 + a0 - y2 - ak + 1e-9))
            z = d / math.sqrt(1.0 / (y1 + ak) + 1.0 / (y2 + ak))
            scored.append((z, k, round(y1 / max(1, n1) * 10000.0, 1), round(y2 / max(1, n2) * 10000.0, 1)))
        scored.sort(reverse=True)
        out[m] = [{"term": k, "z": round(z, 1), "r_model": r1, "r_rest": r2} for z, k, r1, r2 in scored[:top_n]]
    return out


def compute_cot_matrices_and_axes(
    cot_feats: Dict[str, Dict[str, Any]],
    models: Sequence[str],
    family_of: Dict[str, str],
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute full Golden-8 pairwise similarity matrices, split-half floors, and 3-axis coordinates."""
    fw_map = {m: cot_feats[m]["fw_mean"] for m in models}
    mu_fw, sd_fw = family_weighted_mean_std(fw_map, models, family_of)
    z_fw = {m: (fw_map[m] - mu_fw) / sd_fw for m in models}

    bd_mat: Dict[str, Dict[str, float]] = {m: {} for m in models}
    bd_sim: Dict[str, Dict[str, float]] = {m: {} for m in models}
    cos_delta: Dict[str, Dict[str, float]] = {m: {} for m in models}
    js_sim: Dict[str, Dict[str, float]] = {m: {} for m in models}
    nox_bc: Dict[str, Dict[str, float]] = {m: {} for m in models}
    open3_sim: Dict[str, Dict[str, float]] = {m: {} for m in models}
    cog_sim: Dict[str, Dict[str, float]] = {m: {} for m in models}
    disc_cos: Dict[str, Dict[str, float]] = {m: {} for m in models}

    dkeys = sorted(DISCOURSE_PATTERNS.keys())
    dvecs = {m: np.array([math.log1p(cot_feats[m]["discourse"][k]) for k in dkeys]) for m in models}

    for m1 in models:
        for m2 in models:
            bd = float(np.mean(np.abs(z_fw[m1] - z_fw[m2])))
            bd_mat[m1][m2] = round(bd, 4)
            bd_sim[m1][m2] = round(math.exp(-((bd / 1.15) ** 1.7)) * 100.0, 1)
            cos_delta[m1][m2] = 0.0 if m1 == m2 else round(float(cosine(z_fw[m1], z_fw[m2])), 4)
            p1 = fw_map[m1] / (fw_map[m1].sum() + 1e-12)
            p2 = fw_map[m2] / (fw_map[m2].sum() + 1e-12)
            js_sim[m1][m2] = round(float((1.0 - jensenshannon(p1, p2)) * 100.0), 1)
            nox_bc[m1][m2] = round(compute_bhattacharyya(cot_feats[m1]["nox_dist"], cot_feats[m2]["nox_dist"]), 1)
            open3_sim[m1][m2] = round(compute_js_sim(cot_feats[m1]["open3_dist"], cot_feats[m2]["open3_dist"]), 1)
            t1 = cot_feats[m1]["cog_trans"].ravel()
            t2 = cot_feats[m2]["cog_trans"].ravel()
            js_c = jensenshannon(t1 / (t1.sum() + 1e-12), t2 / (t2.sum() + 1e-12)) if (t1.sum() > 0 and t2.sum() > 0) else 0.0
            cog_sim[m1][m2] = round(float((1.0 - js_c) * 100.0), 1)
            if m1 == m2 or np.linalg.norm(dvecs[m1]) == 0 or np.linalg.norm(dvecs[m2]) == 0:
                disc_cos[m1][m2] = 1.0 if m1 == m2 else 0.0
            else:
                disc_cos[m1][m2] = round(float(1.0 - cosine(dvecs[m1], dvecs[m2])), 3)

    # Split-half Self-BD noise floor
    rng = np.random.default_rng(seed)
    self_bd: Dict[str, float] = {}
    for m in models:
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

    # Asymmetric 5-gram Witten-Bell character LM
    lms = {m: build_char_lm(cot_feats[m]["lm_train_text"], order=5) for m in models}
    self_bpc = {m: eval_char_lm_bpc(lms[m], cot_feats[m]["lm_eval_text"]) for m in models}
    lm_delta_bpc: Dict[str, Dict[str, float]] = {mt: {} for mt in models}
    for mt in models:
        for ma in models:
            if mt == ma:
                lm_delta_bpc[mt][ma] = 0.0
            else:
                bpc = eval_char_lm_bpc(lms[ma], cot_feats[mt]["lm_eval_text"])
                lm_delta_bpc[mt][ma] = round(max(0.0, bpc - self_bpc[mt]), 3)

    # Topic-free SVD style embeddings
    skel_docs: List[str] = []
    doc_models: List[str] = []
    for m in models:
        for doc in cot_feats[m]["prose_docs"][:100]:
            toks = [t.lower() if t.lower() in FUNC_SET else t for t in SKEL_TOK_RE.findall(doc) if t.lower() in FUNC_SET or t in SKELETON_PUNCT]
            if len(toks) >= 12:
                skel_docs.append(" ".join(toks))
                doc_models.append(m)

    style_emb_cos: Dict[str, Dict[str, float]] = {m: {m2: (1.0 if m == m2 else 0.0) for m2 in models} for m in models}
    if len(skel_docs) >= 4:
        vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=6000, sublinear_tf=True, token_pattern=r"\S+")
        x_sk = vec.fit_transform(skel_docs)
        n_comp = max(2, min(48, x_sk.shape[0] - 1, x_sk.shape[1] - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        e_sk = svd.fit_transform(x_sk)
        e_sk = e_sk / (np.linalg.norm(e_sk, axis=1, keepdims=True) + 1e-12)
        emb_by_m = {m: e_sk[[i for i, dm in enumerate(doc_models) if dm == m]] for m in models}
        for m1 in models:
            if len(emb_by_m[m1]) == 0:
                continue
            c1 = emb_by_m[m1].mean(axis=0)
            for m2 in models:
                if len(emb_by_m[m2]) == 0:
                    continue
                c2 = emb_by_m[m2].mean(axis=0)
                style_emb_cos[m1][m2] = 1.0 if m1 == m2 else round(float(1.0 - cosine(c1, c2)), 3)

    # Interpretable 3-Axis Spectrum (X: Telegraphic Compression, Y: First-Person Introspection, Z: Structured & Expressive Tension)
    raw_axes: Dict[str, np.ndarray] = {}
    for m in models:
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
    a_mat = np.array([raw_axes[m] for m in models])
    lo, hi = a_mat.min(axis=0), a_mat.max(axis=0)
    axes_3d: Dict[str, Dict[str, float]] = {}
    for m in models:
        v = (raw_axes[m] - lo) / (hi - lo + 1e-12) * 90.0 + 5.0
        axes_3d[m] = {
            "x_compress": round(float(v[0]), 1),
            "y_introspect": round(float(v[1]), 1),
            "z_structure": round(float(v[2]), 1),
        }

    return {
        "z_fw": z_fw,
        "self_bd": self_bd,
        "matrices": {
            "bd": bd_mat,
            "bd_sim": bd_sim,
            "cos_delta": cos_delta,
            "js_sim": js_sim,
            "nox_bc": nox_bc,
            "lm_delta_bpc": lm_delta_bpc,
            "style_emb_cos": style_emb_cos,
            "cog_trans_sim": cog_sim,
            "open3_sim": open3_sim,
            "disc_cos": disc_cos,
        },
        "axes_3d": axes_3d,
        "fightin_words": compute_fightin_words(cot_feats, models),
    }
