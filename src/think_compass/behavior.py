"""Coding-agent behavioral, workflow, tool-mechanics, and pathology telemetry."""

from __future__ import annotations

import collections
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .masking import ARTICLES, strip_prose, tokenize_words
from .schema import Trajectory


def has_8gram_repetition(text: str, min_repeats: int = 6) -> bool:
    """Detect degenerate reasoning loops where any 8-word n-gram repeats >= `min_repeats` times."""
    ws = tokenize_words(text[:18000])
    n = len(ws)
    if n < 48:
        return False
    counts: collections.Counter[tuple] = collections.Counter()
    for i in range(n - 7):
        g = tuple(ws[i : i + 8])
        v = counts[g] + 1
        if v >= min_repeats:
            return True
        counts[g] = v
    return False


def compute_behavioral_telemetry(trajs: Sequence[Trajectory]) -> Dict[str, Any]:
    """Compute trajectory scale, thinking share, 5-phase workflow, tool use, recovery & pathology."""
    turn_counts: List[int] = []
    cot_words_tot: List[int] = []
    body_words_tot: List[int] = []
    think_shares: List[float] = []
    per_turn_cots: List[int] = []
    empty_cot_rates: List[float] = []
    rep8_rates: List[float] = []
    stuck_rates: List[float] = []
    churn_rates: List[float] = []
    early_cot_lens: List[float] = []
    late_cot_lens: List[float] = []
    early_art: List[float] = []
    late_art: List[float] = []
    explore_before_edit_turns: List[float] = []
    premature_patch_flags: List[float] = []
    post_patch_verify_counts: List[int] = []
    parallel_counts: List[int] = []
    silent_tool_rates: List[float] = []
    bash_overload_rates: List[float] = []
    err_rates: List[float] = []
    post_err_cots: List[int] = []
    post_ok_cots: List[int] = []
    mttr_vals: List[int] = []
    lucky_pass_flags: List[float] = []

    phase_counts: collections.Counter[str] = collections.Counter()
    verb_counts: collections.Counter[str] = collections.Counter()
    n_pass = 0
    n_eval = 0
    traj_rows: List[Dict[str, Any]] = []
    prog_cots: List[List[int]] = [[] for _ in range(5)]
    prog_tcs: List[List[int]] = [[] for _ in range(5)]
    prog_errs: List[List[float]] = [[] for _ in range(5)]

    for r in trajs:
        turns = r.turns
        if not turns:
            continue
        if r.reward is not None:
            n_eval += 1
            if r.reward >= 0.99:
                n_pass += 1

        n_tr = len(turns)
        turn_counts.append(n_tr)
        cw_list = [len(t.cot.split()) for t in turns]
        bw_list = [len(t.body.split()) for t in turns]
        cw_sum, bw_sum = sum(cw_list), sum(bw_list)
        cot_words_tot.append(cw_sum)
        body_words_tot.append(bw_sum)
        if cw_sum + bw_sum > 0:
            think_shares.append(cw_sum / (cw_sum + bw_sum) * 100.0)
        per_turn_cots.extend(w for w in cw_list if w > 0)

        non_empty_cots = [t.cot for t in turns if len(t.cot.split()) >= 15]
        if len(non_empty_cots) >= 6:
            k3 = len(non_empty_cots) // 3
            early_cot_lens.append(float(np.mean([len(c.split()) for c in non_empty_cots[:k3]])))
            late_cot_lens.append(float(np.mean([len(c.split()) for c in non_empty_cots[-k3:]])))
            ew = tokenize_words(strip_prose(" ".join(non_empty_cots[:k3])))
            lw = tokenize_words(strip_prose(" ".join(non_empty_cots[-k3:])))
            if ew and lw:
                early_art.append(sum(w in ARTICLES for w in ew) / len(ew) * 1000.0)
                late_art.append(sum(w in ARTICLES for w in lw) / len(lw) * 1000.0)

        empty_cot_n = 0
        rep8_n = 0
        tool_turns = 0
        silent_tool_turns = 0
        bash_calls = 0
        bash_overloads = 0
        err_turns = 0
        first_mod_idx: Optional[int] = None
        post_mod_verify = 0
        any_verify = False
        prev_sigs = set()
        stuck_n = 0
        edit_file_counts: collections.Counter[str] = collections.Counter()
        in_err_streak = False
        err_start_idx: Optional[int] = None
        traj_tcs_counts: List[int] = []

        for idx, t in enumerate(turns):
            cw = len(t.cot.split())
            if not t.cot.strip():
                empty_cot_n += 1
            elif cw >= 80 and has_8gram_repetition(t.cot):
                rep8_n += 1

            verbs = [tc.get("verb", "OTHER") for tc in t.tcs]
            is_mod = any(tc.get("is_modify") for tc in t.tcs)
            is_test = any(tc.get("is_test") for tc in t.tcs)

            if t.prev_err:
                ph = "DEBUG"
            elif is_test:
                ph = "VERIFY"
                any_verify = True
                if first_mod_idx is not None:
                    post_mod_verify += 1
            elif is_mod:
                ph = "IMPLEMENT"
                if first_mod_idx is None:
                    first_mod_idx = idx
            elif any(v == "PLAN" for v in verbs):
                ph = "PLAN"
            else:
                ph = "EXPLORE"
            phase_counts[ph] += 1

            if n_tr >= 4:
                b_idx = min(4, int(idx * 5 / n_tr))
                if cw > 0:
                    prog_cots[b_idx].append(cw)
                prog_tcs[b_idx].append(len(t.tcs))
                if t.tcs:
                    prog_errs[b_idx].append(1.0 if t.obs_err else 0.0)

            if t.tcs:
                tool_turns += 1
                parallel_counts.append(len(t.tcs))
                traj_tcs_counts.append(len(t.tcs))
                if not t.body.strip():
                    silent_tool_turns += 1
                cur_sigs = set()
                for tc in t.tcs:
                    v = tc.get("verb", "OTHER")
                    verb_counts[v] += 1
                    if v == "EXEC":
                        bash_calls += 1
                        if tc.get("is_overload"):
                            bash_overloads += 1
                    tgt = tc.get("target")
                    if tgt:
                        edit_file_counts[str(tgt)] += 1
                    sig = tc.get("sig")
                    if sig:
                        cur_sigs.add(str(sig))
                if cur_sigs and cur_sigs == prev_sigs:
                    stuck_n += 1
                prev_sigs = cur_sigs

            if idx > 0 and cw > 0:
                if t.prev_err:
                    post_err_cots.append(cw)
                else:
                    post_ok_cots.append(cw)

            if t.obs_err:
                err_turns += 1
                if not in_err_streak:
                    in_err_streak = True
                    err_start_idx = idx
            elif in_err_streak and err_start_idx is not None:
                mttr_vals.append(idx - err_start_idx)
                in_err_streak = False

        empty_cot_rates.append(empty_cot_n / n_tr * 100.0)
        rep8_rates.append(rep8_n / n_tr * 100.0)
        if tool_turns > 0:
            silent_tool_rates.append(silent_tool_turns / tool_turns * 100.0)
            stuck_rates.append(stuck_n / tool_turns * 100.0)
            err_rates.append(err_turns / tool_turns * 100.0)
        if bash_calls > 0:
            bash_overload_rates.append(bash_overloads / bash_calls * 100.0)
        churn_rates.append(100.0 if any(c >= 5 for c in edit_file_counts.values()) else 0.0)

        if first_mod_idx is not None:
            explore_before_edit_turns.append(first_mod_idx / max(1, n_tr) * 100.0)
            premature_patch_flags.append(100.0 if first_mod_idx < max(2, int(0.10 * n_tr)) else 0.0)
            post_patch_verify_counts.append(post_mod_verify)
        if r.reward is not None and r.reward >= 0.99:
            lucky_pass_flags.append(100.0 if not any_verify else 0.0)

        if r.reward is not None:
            traj_rows.append(
                {
                    "passed": r.reward >= 0.99,
                    "turns": n_tr,
                    "total_cot": cw_sum,
                    "err_pct": err_turns / tool_turns * 100.0 if tool_turns > 0 else None,
                    "rep8_pct": rep8_n / n_tr * 100.0,
                    "stuck_pct": stuck_n / tool_turns * 100.0 if tool_turns > 0 else 0.0,
                }
            )

    pass_rows = [x for x in traj_rows if x["passed"]]
    fail_rows = [x for x in traj_rows if not x["passed"]]
    pass_vs_fail: Optional[Dict[str, Any]] = None
    if len(pass_rows) >= 2 and len(fail_rows) >= 2:
        def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            def _med(k: str) -> Optional[float]:
                vs = [x[k] for x in rows if x[k] is not None]
                return round(float(np.median(vs)), 2) if vs else None

            return {
                "n": len(rows),
                "turns_med": _med("turns"),
                "total_cot_med": _med("total_cot"),
                "err_pct_med": _med("err_pct"),
                "rep8_pct_med": _med("rep8_pct"),
                "stuck_pct_med": _med("stuck_pct"),
            }

        pass_vs_fail = {"pass": _agg(pass_rows), "fail": _agg(fail_rows)}

    tot_ph = sum(phase_counts.values()) or 1
    tot_vb = sum(verb_counts.values()) or 1

    return {
        "n_trajs": len(turn_counts),
        "pass_rate_pct": round(n_pass / n_eval * 100.0, 1) if n_eval > 0 else None,
        "turns_median": round(float(np.median(turn_counts)), 1) if turn_counts else 0.0,
        "turns_p90": round(float(np.percentile(turn_counts, 90)), 1) if turn_counts else 0.0,
        "total_cot_median": round(float(np.median(cot_words_tot)), 1) if cot_words_tot else 0.0,
        "cot_per_turn_median": round(float(np.median(per_turn_cots)), 1) if per_turn_cots else 0.0,
        "thinking_share_pct": round(float(np.mean(think_shares)), 1) if think_shares else 0.0,
        "early_cot_mean": round(float(np.mean(early_cot_lens)), 1) if early_cot_lens else None,
        "late_cot_mean": round(float(np.mean(late_cot_lens)), 1) if late_cot_lens else None,
        "early_article_1k": round(float(np.mean(early_art)), 1) if early_art else None,
        "late_article_1k": round(float(np.mean(late_art)), 1) if late_art else None,
        "phases_pct": {k: round(phase_counts[k] / tot_ph * 100.0, 1) for k in ("EXPLORE", "PLAN", "IMPLEMENT", "VERIFY", "DEBUG")},
        "tool_verbs_pct": {k: round(v / tot_vb * 100.0, 1) for k, v in verb_counts.most_common()},
        "parallel_tools_mean": round(float(np.mean(parallel_counts)), 2) if parallel_counts else 0.0,
        "silent_tool_pct": round(float(np.mean(silent_tool_rates)), 1) if silent_tool_rates else None,
        "bash_overload_pct": round(float(np.mean(bash_overload_rates)), 1) if bash_overload_rates else None,
        "explore_before_edit_pct": round(float(np.mean(explore_before_edit_turns)), 1) if explore_before_edit_turns else None,
        "premature_patch_pct": round(float(np.mean(premature_patch_flags)), 1) if premature_patch_flags else None,
        "post_patch_verify_mean": round(float(np.mean(post_patch_verify_counts)), 2) if post_patch_verify_counts else None,
        "tool_err_rate_pct": round(float(np.mean(err_rates)), 1) if err_rates else None,
        "post_err_cot_ratio": round(float(np.median(post_err_cots)) / max(1.0, float(np.median(post_ok_cots))), 2)
        if (post_err_cots and post_ok_cots)
        else None,
        "mttr_turns": round(float(np.mean(mttr_vals)), 2) if mttr_vals else None,
        "empty_cot_turn_pct": round(float(np.mean(empty_cot_rates)), 1) if empty_cot_rates else 0.0,
        "rep8_turn_pct": round(float(np.mean(rep8_rates)), 2) if rep8_rates else 0.0,
        "stuck_loop_pct": round(float(np.mean(stuck_rates)), 2) if stuck_rates else 0.0,
        "edit_churn_traj_pct": round(float(np.mean(churn_rates)), 1) if churn_rates else 0.0,
        "lucky_pass_pct": round(float(np.mean(lucky_pass_flags)), 1) if lucky_pass_flags else None,
        "pass_vs_fail": pass_vs_fail,
        "stage_dynamics": [
            {
                "stage": f"{i * 20}–{(i + 1) * 20}%",
                "cot_median": round(float(np.median(prog_cots[i])), 1) if prog_cots[i] else 0.0,
                "tools_mean": round(float(np.mean(prog_tcs[i])), 2) if prog_tcs[i] else 0.0,
                "err_pct": round(float(np.mean(prog_errs[i]) * 100.0), 1) if prog_errs[i] else 0.0,
            }
            for i in range(5)
        ],
    }
