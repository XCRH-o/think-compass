"""Synthetic multi-style corpus generator for zero-download reproducible demos and tests."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List


_TOPICS = [
    ("parser", "tokenizer", "config.yaml", "parse_config"),
    ("scheduler", "worker pool", "queue.py", "drain_queue"),
    ("cache", "eviction policy", "lru.py", "evict_oldest"),
    ("router", "middleware", "server.py", "dispatch_request"),
    ("indexer", "inverted index", "search.py", "query_terms"),
    ("migrator", "schema diff", "migrate.sql", "apply_migration"),
    ("planner", "cost estimator", "optimizer.py", "choose_plan"),
    ("loader", "stream decoder", "reader.py", "decode_chunk"),
    ("validator", "constraint check", "rules.py", "verify_schema"),
    ("compiler", "constant folding", "ir.py", "fold_expr"),
    ("storage", "write-ahead log", "wal.py", "replay_entries"),
    ("metrics", "histogram bucket", "stats.py", "merge_buckets"),
]


def _make_turn(style: str, topic: tuple, rng: random.Random, step: int) -> Dict[str, object]:
    comp, sub, fname, fn = topic
    if style == "telegraphic":
        cot = (
            f"Need check {comp} behavior in `{fname}`. Inspect `{fn}` first; verify edge cases for {sub}. "
            f"Should avoid extra allocation. Need confirm null input path and test error handling. "
            f"Check return value shape, run unit test, verify clean pass. Also need ensure zero regression across {comp} callers."
        )
        body = f"Updated `{fn}` in `{fname}` to fix `{sub}` edge case. Verified with pytest."
    elif style == "telegraphic_peer":
        cot = (
            f"Need inspect `{fname}` around `{fn}`. Check {sub} state transition; should verify boundary values first. "
            f"Need test empty input and confirm `{comp}` output matches spec. "
            f"Run tests, inspect failure trace if any, ensure clean fix without breaking callers."
        )
        body = f"Fixed `{fn}` in `{fname}` for `{sub}`. All unit tests pass."
    elif style == "introspective":
        cot = (
            f"Let me carefully examine the {comp} module in `{fname}` first — I want to understand how the {sub} interacts with `{fn}`. "
            f"Hmm, actually, looking closely at this implementation, I think there might be a subtle assumption about ordering. "
            f"Let me trace through the logic step by step — if I change how the state is initialized, I should make sure I don't break anything else. "
            f"Hmm, let me double-check the existing tests before I commit to an edit."
        )
        body = f"I examined `{fname}` and resolved the issue in `{fn}` so that the {sub} behaves consistently. I also ran the test suite to verify the fix."
    elif style == "structured":
        cot = (
            f"**Goal**: Diagnose and fix the {comp} bug in `{fname}`!\n"
            f"- **Step 1**: Inspect `{fn}` and trace the {sub} lifecycle.\n"
            f"- **Step 2**: Check CRITICAL boundary conditions and invariants!\n"
            f"- **Step 3**: Patch the defect cleanly and verify EVERY test case!\n"
            f"- **Note**: MUST keep backward compatibility for all {comp} consumers!"
        )
        body = f"### Summary\n- Fixed `{fn}` in `{fname}`.\n- Verified **{sub}** invariants with unit tests."
    elif style == "independent_ood":
        cot = (
            f"First, consider the mathematical specification of the {comp} component. "
            f"Given a sequence of operations over the {sub}, the invariant requires that every transition preserves monotonicity. "
            f"Wait, suppose an adversarial input arrives before initialization completes; therefore the guard condition fails whenever the buffer is empty. "
            f"Consequently, adding an explicit precondition inside `{fn}` restores soundness. "
            f"Wait, let us verify whether any downstream module relies on the legacy fallback behavior before finalizing."
        )
        body = f"Restored the monotonicity invariant in `{fn}` (`{fname}`) by guarding empty-buffer transitions."
    else:  # api_summary trap
        cot = (
            f"Inspecting `{fname}` to understand the {comp} implementation and how `{fn}` manages the {sub}. "
            f"I'm checking the surrounding helper functions and I'm reviewing the test suite to confirm expected behavior. "
            f"Analyzing the edge cases carefully and I'm preparing a minimal patch to address the issue."
        )
        body = f"Patched `{fn}` in `{fname}` and verified tests."

    tcs = []
    if step == 0:
        tcs = [{"name": "read_file", "verb": "READ", "target": fname, "sig": f"READ:{fname}", "is_modify": False, "is_test": False, "is_overload": False}]
    elif step == 1:
        tcs = [{"name": "edit_file", "verb": "EDIT", "target": fname, "sig": f"EDIT:{fname}", "is_modify": True, "is_test": False, "is_overload": False}]
    elif step == 2:
        tcs = [{"name": "bash", "verb": "EXEC", "target": None, "sig": "EXEC:pytest", "is_modify": False, "is_test": True, "is_overload": False}]

    return {
        "cot": cot,
        "body": body if step == 3 else "",
        "tcs": tcs,
        "prev_err": bool(step == 2 and rng.random() < 0.25),
        "obs_err": bool(step == 1 and rng.random() < 0.25),
    }


def build_synthetic_demo_corpus(out_dir: Path, seed: int = 42) -> Path:
    """Create a 6-model synthetic corpus covering 3 archetypes, 1 close peer, 1 OOD model, and 1 summary trap."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    model_defs: List[Dict[str, str]] = [
        {"id": "anchor_telegraphic", "label": "Anchor-Telegraphic", "family": "fam_a", "style": "telegraphic", "color": "#0284c7", "archetype": "telegraphic"},
        {"id": "anchor_introspective", "label": "Anchor-Introspective", "family": "fam_b", "style": "introspective", "color": "#c2410c", "archetype": "introspective"},
        {"id": "anchor_structured", "label": "Anchor-Structured", "family": "fam_c", "style": "structured", "color": "#4f46e5", "archetype": "structured"},
        {"id": "candidate_tele_peer", "label": "Candidate-TelePeer", "family": "fam_d", "style": "telegraphic_peer", "color": "#0f766e", "archetype": "none"},
        {"id": "candidate_ood", "label": "Candidate-Independent", "family": "fam_e", "style": "independent_ood", "color": "#be123c", "archetype": "none"},
        {"id": "candidate_summary_trap", "label": "Candidate-SummaryTrap", "family": "fam_f", "style": "api_summary", "color": "#64748b", "archetype": "none"},
    ]

    cfg_models = []
    for m in model_defs:
        p = out_dir / f"{m['id']}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for idx, topic in enumerate(_TOPICS):
                turns = [_make_turn(m["style"], topic, rng, step) for step in range(4)]
                rec = {
                    "task_id": f"demo_task_{idx:02d}",
                    "turns": turns,
                    "reward": 1.0 if idx % 4 != 3 else 0.0,
                    "status": "ok",
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        cfg_models.append(
            {
                "id": m["id"],
                "label": m["label"],
                "family": m["family"],
                "benchmark": "synthetic-coding-12",
                "path": p.name,
                "color": m["color"],
                "archetype": m["archetype"],
            }
        )

    cfg = {
        "anchors": ["anchor_telegraphic", "anchor_introspective", "anchor_structured"],
        "enable_neural": True,
        "enable_bge": False,
        "exclude_summaries": True,
        "models": cfg_models,
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg_path
