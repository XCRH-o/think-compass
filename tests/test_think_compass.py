"""End-to-end test suite for ThinkCompass open-source package."""

from __future__ import annotations

import json
from pathlib import Path

from think_compass import (
    ThinkCompassPipeline,
    audit_cot_texts,
    mask_topic_free,
    render_html_report,
    render_markdown_summary,
    strip_prose,
    to_style_skeleton,
)
from think_compass.cli import main as cli_main
from think_compass.demo_data import build_synthetic_demo_corpus
from think_compass.schema import parse_record


def test_masking_removes_code_paths_and_content_words() -> None:
    raw = "Let me inspect /srv/app/parser.py and fix `parse_config`!\n```python\ndef parse_config(x):\n    return x + 1\n```\nNeed check edge cases 12345."
    pr = strip_prose(raw)
    assert "def parse_config" not in pr
    assert "/srv/app/parser.py" not in pr

    masked = mask_topic_free(raw)
    assert "[CODE]" in masked
    assert "[PATH]" in masked
    assert "[NUM]" in masked

    skel = to_style_skeleton(masked)
    assert "let" in skel
    assert "need" in skel
    assert "W" in skel


def test_schema_parsers_handle_messages_and_think_tags() -> None:
    rec_msg = {
        "instance_id": "swe_001",
        "passed": True,
        "messages": [
            {"role": "user", "content": "Fix bug"},
            {
                "role": "assistant",
                "content": "<think>Need inspect config.py first.</think>Running tests now.",
                "tool_calls": [{"function": {"name": "bash", "arguments": '{"command": "pytest -q"}'}}],
            },
            {"role": "tool", "content": "AssertionError: failed"},
            {"role": "assistant", "reasoning_content": "Wait, edge case failed.", "content": "Fixed."},
        ],
    }
    traj = parse_record(rec_msg)
    assert traj.task_id == "swe_001"
    assert traj.reward == 1.0
    assert len(traj.turns) == 2
    assert "Need inspect" in traj.turns[0].cot
    assert traj.turns[0].tcs[0]["is_test"] is True
    assert traj.turns[0].obs_err is True
    assert traj.turns[1].prev_err is True


def test_summary_auditor_flags_gerund_summaries() -> None:
    summaries = [
        "Inspecting the configuration loader and I'm checking all unit tests for regressions. Analyzing edge cases carefully.",
        "Reviewing the database migration script and I'm updating the schema validator to handle null entries.",
        "Running the test suite now and I'm verifying that every assertion passes cleanly without errors.",
    ] * 5
    res_sum = audit_cot_texts(summaries)
    assert res_sum.is_likely_summary is True
    assert res_sum.verdict == "likely_summary"

    raw_cots = [
        "Wait, let me check how the tokenizer splits edge cases — hmm, actually this branch skips empty lines.",
        "Need check boundary condition first. Should verify null path and run pytest.",
    ] * 5
    res_raw = audit_cot_texts(raw_cots)
    assert res_raw.is_likely_summary is False
    assert res_raw.verdict == "raw_cot"


def test_full_pipeline_scoring_ood_and_reports(tmp_path: Path) -> None:
    cfg_path = build_synthetic_demo_corpus(tmp_path / "corpus")
    pipe = ThinkCompassPipeline.from_config(cfg_path)
    result = pipe.run()
    payload = result.payload

    cot = payload["cot"]
    # Summary trap must be intercepted automatically
    assert "candidate_summary_trap" in cot["excluded_summaries"]
    assert "candidate_summary_trap" not in cot["models"]
    assert len(cot["models"]) == 5

    # Telegraphic peer must match telegraphic anchor most closely
    scores = cot["anchor_scoring"]["scores"]
    peer_aff = scores["candidate_tele_peer"]["affinities"]
    assert peer_aff["anchor_telegraphic"] > peer_aff["anchor_introspective"]
    assert peer_aff["anchor_telegraphic"] > peer_aff["anchor_structured"]

    # Independent OOD model must be flagged OOD or have lower max affinity than telegraphic peer
    ood_sc = scores["candidate_ood"]
    assert ood_sc["verdict"] == "ood" or max(ood_sc["affinities"].values()) < max(peer_aff.values())

    # Neural MLP matrix must be present
    assert "neural_mlp_cos" in cot["matrices"]
    assert "fusion_sim" in cot["matrices"]

    # Reports must serialize cleanly with zero NaN
    out_json = result.to_json(tmp_path / "analysis.json")
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["version"] == "0.1.0"

    md = render_markdown_summary(payload)
    assert "Anchor Affinities" in md
    assert "Candidate-TelePeer" in md

    html_p = render_html_report(payload, tmp_path / "report.html")
    html_txt = html_p.read_text(encoding="utf-8")
    assert "ThinkCompass" in html_txt
    assert "Candidate-TelePeer" in html_txt
    assert "NaN" not in json.dumps(payload)


def test_cli_demo_audit_and_compare(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_demo"
    assert cli_main(["demo", "--out", str(out_dir)]) == 0
    assert (out_dir / "analysis.json").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "report.html").exists()

    # Audit summary trap with --fail-on-summary must return exit code 1
    trap_p = out_dir / "corpus" / "candidate_summary_trap.jsonl"
    assert cli_main(["audit", str(trap_p), "--fail-on-summary"]) == 1

    # Audit raw anchor must return exit code 0
    raw_p = out_dir / "corpus" / "anchor_telegraphic.jsonl"
    assert cli_main(["audit", str(raw_p), "--fail-on-summary"]) == 0

    # Quick compare CLI
    peer_p = out_dir / "corpus" / "candidate_tele_peer.jsonl"
    assert cli_main(["compare", str(raw_p), str(peer_p), "--no-neural"]) == 0

    # Verify _manual_tfidf handles uppercase W/NL/CAPS against lowercase vocab
    from think_compass.fingerprint import _manual_tfidf
    import numpy as np

    x_up = _manual_tfidf(["let me W NL CAPS need check"], ["let", "w", "nl", "caps", "need"], np.ones(5, dtype=np.float32))
    assert (x_up > 0).sum() == 5

    # Export zero-text fingerprint pack & score a candidate against it (zero-pickle NPZ!)
    pack_p = out_dir / "pack" / "custom_pack.json"
    cfg_p = out_dir / "corpus" / "config.json"
    assert cli_main(["export-pack", "--config", str(cfg_p), "--out", str(pack_p)]) == 0
    assert pack_p.exists()
    proj_p = pack_p.with_name("custom_pack_projector.npz")
    assert proj_p.exists()
    with np.load(proj_p, allow_pickle=False) as z:
        assert all(z[k].dtype != object for k in z.files)

    score_out = out_dir / "score_out"
    assert cli_main(["score", str(peer_p), "--pack", str(pack_p), "--label", "PeerTest", "--out", str(score_out)]) == 0
    sc_data = json.loads((score_out / "score.json").read_text(encoding="utf-8"))
    assert sc_data["ranking"][0]["id"] in ("candidate_tele_peer", "anchor_telegraphic")
    assert (score_out / "score.md").exists()

    # Explicit nonexistent --pack must fail instead of silently falling back
    assert cli_main(["score", str(peer_p), "--pack", str(out_dir / "missing_pack.json")]) == 1
