"""Command-line interface for ThinkCompass (`think-compass`)."""

from __future__ import annotations

import argparse
import importlib.resources as importlib_resources
import json
import sys
from pathlib import Path
from typing import List, Optional

from .audit import audit_cot_records
from .fingerprint import export_fingerprint_pack, render_score_markdown, score_against_pack
from .pipeline import ModelSpec, ThinkCompassPipeline
from .report import render_html_report, render_markdown_summary
from .schema import load_trajectories


def _cmd_audit(args: argparse.Namespace) -> int:
    trajs = load_trajectories(args.input, max_records=args.max_records)
    res = audit_cot_records(trajs)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"File: {args.input}")
        print(f"Verdict: {res.verdict} (is_likely_summary={res.is_likely_summary})")
        print(
            f"Turns={res.n_turns} | Words={res.total_words} | "
            f"GerundOpeners={res.gerund_opener_pct}% | I'm-Ving={res.im_ving_per_10k}/10k | "
            f"MeanSentLen={res.mean_sent_len}w | Bullets={res.bullet_pct}%"
        )
        for reason in res.reasons:
            print(f"  - {reason}")
    return 1 if (args.fail_on_summary and res.is_likely_summary) else 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    pipe = ThinkCompassPipeline.from_config(args.config)
    if args.no_neural:
        pipe.enable_neural = False
    if args.enable_bge:
        pipe.enable_bge = True
    result = pipe.run()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_p = result.to_json(out_dir / "analysis.json")
    md_p = out_dir / "summary.md"
    md_p.write_text(render_markdown_summary(result.payload), encoding="utf-8")
    html_p = render_html_report(result.payload, out_dir / "report.html")
    print(f"Wrote {json_p}")
    print(f"Wrote {md_p}")
    print(f"Wrote {html_p}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    specs = [
        ModelSpec(id="model_a", path=args.model_a, label=args.label_a or Path(args.model_a).stem),
        ModelSpec(id="model_b", path=args.model_b, label=args.label_b or Path(args.model_b).stem),
    ]
    pipe = ThinkCompassPipeline(specs, enable_neural=not args.no_neural, exclude_summaries=False)
    res = pipe.run().payload
    m = res["cot"]["matrices"]
    if not m:
        print("Could not extract sufficient CoT text from both files.", file=sys.stderr)
        return 1
    la, lb = specs[0].label, specs[1].label
    print(f"Pairwise Comparison: {la}  <->  {lb}")
    print(f"  Unified Fusion Similarity : {m['fusion_sim']['model_a']['model_b']:.1f}%  (higher = closer)")
    print(f"  Function-Word BD          : {m['bd']['model_a']['model_b']:.3f} ({m['bd_sim']['model_a']['model_b']:.1f}%)")
    print(f"  Syntactic Skeleton (NoX)  : {m['nox_bc']['model_a']['model_b']:.1f}%")
    print(f"  25-d Discourse Cosine     : {m['disc_cos']['model_a']['model_b']:+.3f}")
    if "neural_mlp_cos" in m:
        print(f"  Topic-Free Neural MLP-64  : {m['neural_mlp_cos']['model_a']['model_b']:+.3f}")
    print(
        f"  Asymmetric 5-gram LM Δbpc : {la}->{lb} {m['lm_delta_bpc']['model_b']['model_a']:.3f}  |  "
        f"{lb}->{la} {m['lm_delta_bpc']['model_a']['model_b']:.3f}  (lower = closer)"
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out_p = render_html_report(payload, args.out)
    print(f"Wrote HTML report to {out_p}")
    return 0


def _resolve_default_pack(pack_arg: str) -> Optional[Path]:
    if pack_arg:
        p = Path(pack_arg)
        return p if p.exists() else None
    # 1. Bundled inside installed package (`think_compass/anchors/reference_pack.json`)
    try:
        res = importlib_resources.files("think_compass").joinpath("anchors", "reference_pack.json")
        res_p = Path(str(res))
        if res_p.exists():
            return res_p
    except Exception:
        pass
    # 2. Fallback relative to source checkout
    for rel in (
        Path(__file__).resolve().parent / "anchors" / "reference_pack.json",
        Path(__file__).resolve().parents[2] / "anchors" / "reference_pack.json",
    ):
        if rel.exists():
            return rel
    return None


def _cmd_score(args: argparse.Namespace) -> int:
    pack_path = _resolve_default_pack(args.pack)
    if pack_path is None:
        print(f"Reference fingerprint pack not found: {args.pack or '<bundled>'}", file=sys.stderr)
        return 1

    res = score_against_pack(
        args.input,
        pack_path,
        label=args.label or None,
        max_records=args.max_records,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        c = res["candidate"]
        a = res["anchor_scoring"]
        aud = c["audit"]
        print(f"=== ThinkCompass Scorecard: {c['label']} ({c['n_tasks']} tasks, {c['n_trajectories']} trajs) ===")
        if aud["is_likely_summary"]:
            print(f"WARNING: Input looks like rewritten API summaries ({aud['verdict']})! Scores may not reflect true raw CoT.")
        else:
            print(f"RAW CoT Audit: OK ({aud['verdict']})")
        anc_str = "  |  ".join(f"{x['label']}: {x['affinity']:.1f}% (Sig {x['signature']:.0f}%, BD {x['bd']:.2f})" for x in a["anchors"])
        print(f"Anchor Affinities (independent 0-100%): {anc_str}")
        print(f"Verdict: {a['verdict']}  |  Min Anchor BD: {a['min_anchor_bd']:.3f}  |  Orth BD: {a['orth_bd']:.3f} ({a['subspace_residual_pct']}%)")
        ax = c["axes_3d"]
        print(f"3-Axis Spectrum: X(Compress)={ax['x_compress']} · Y(Introspect)={ax['y_introspect']} · Z(Structure)={ax['z_structure']}")
        print("\nTop Closest Reference Models (Unified Fusion Similarity):")
        for idx, r in enumerate(res["ranking"][: args.top], 1):
            mlp_s = f"{r['neural_mlp_cos']:+.3f}" if r["neural_mlp_cos"] is not None else "  —  "
            print(
                f"  {idx:2d}. {r['label']:<26s}  Fusion {r['fusion_sim']:5.1f}%  |  "
                f"BD {r['bd']:.3f} ({r['bd_sim']:4.1f}%)  |  NoX {r['nox_bc']:4.1f}%  |  "
                f"MLP {mlp_s}  |  Disc {r['disc_cos']:+.2f}"
            )

    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "score.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "score.md").write_text(render_score_markdown(res), encoding="utf-8")
        print(f"\nSaved {out_dir / 'score.json'} and {out_dir / 'score.md'}")
    return 0


def _cmd_export_pack(args: argparse.Namespace) -> int:
    pipe = ThinkCompassPipeline.from_config(args.config)
    trajs_by_m = {s.id: load_trajectories(s.path, max_records=s.max_records) for s in pipe.models}
    meta = {
        s.id: {
            "label": s.label,
            "short": s.label,
            "family": s.family,
            "benchmark": s.benchmark,
            "color": s.color,
            "archetype": s.archetype,
        }
        for s in pipe.models
    }
    pack_p, proj_p = export_fingerprint_pack(trajs_by_m, meta, pipe.anchors, args.out, seed=pipe.seed)
    print(f"Exported zero-text fingerprint pack: {pack_p} ({pack_p.stat().st_size / 1024:.1f} KB)")
    print(f"Exported frozen style projector    : {proj_p} ({proj_p.stat().st_size / 1024:.1f} KB)")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .demo_data import build_synthetic_demo_corpus

    out_dir = Path(args.out)
    cfg_path = build_synthetic_demo_corpus(out_dir / "corpus")
    pipe = ThinkCompassPipeline.from_config(cfg_path)
    result = pipe.run()
    result.to_json(out_dir / "analysis.json")
    (out_dir / "summary.md").write_text(render_markdown_summary(result.payload), encoding="utf-8")
    html_p = render_html_report(result.payload, out_dir / "report.html")
    print(f"Demo complete! Open {html_p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="think-compass",
        description="Topic-free Chain-of-Thought stylometry, summary auditing, and agent behavioral diagnostics.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit", help="Audit a JSONL trajectory file for RAW CoT vs. API summary contamination.")
    p_aud.add_argument("input", help="Path to .jsonl / .jsonl.gz / .json trajectory file")
    p_aud.add_argument("--max-records", type=int, default=None)
    p_aud.add_argument("--json", action="store_true", help="Emit JSON output")
    p_aud.add_argument("--fail-on-summary", action="store_true", help="Exit with code 1 if likely summary")
    p_aud.set_defaults(func=_cmd_audit)

    p_an = sub.add_parser("analyze", help="Run full multi-model pipeline from a config JSON.")
    p_an.add_argument("--config", required=True, help="Path to models config JSON")
    p_an.add_argument("--out", default="output", help="Output directory")
    p_an.add_argument("--no-neural", action="store_true", help="Disable MLP/LDA neural style encoding")
    p_an.add_argument("--enable-bge", action="store_true", help="Enable optional ONNX BGE-small semantic encoding")
    p_an.set_defaults(func=_cmd_analyze)

    p_cmp = sub.add_parser("compare", help="Quickly compare two trajectory files side-by-side.")
    p_cmp.add_argument("model_a", help="Path to Model A trajectory file")
    p_cmp.add_argument("model_b", help="Path to Model B trajectory file")
    p_cmp.add_argument("--label-a", default="")
    p_cmp.add_argument("--label-b", default="")
    p_cmp.add_argument("--no-neural", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare)

    p_rep = sub.add_parser("report", help="Render an offline HTML report from a saved analysis.json.")
    p_rep.add_argument("input", help="Path to analysis.json")
    p_rep.add_argument("--out", default="report.html", help="Output HTML file")
    p_rep.set_defaults(func=_cmd_report)

    p_sc = sub.add_parser("score", help="Score a single model JSONL against a zero-text Reference Fingerprint Pack.")
    p_sc.add_argument("input", help="Path to your model's .jsonl / .jsonl.gz / .json trajectory file")
    p_sc.add_argument("--pack", default="", help="Optional path to custom reference_pack.json (defaults to bundled 18-model pack)")
    p_sc.add_argument("--label", default="", help="Display label for your model")
    p_sc.add_argument("--max-records", type=int, default=None)
    p_sc.add_argument("--top", type=int, default=10, help="Number of closest reference models to print")
    p_sc.add_argument("--out", default="", help="Optional output directory for score.json and score.md")
    p_sc.add_argument("--json", action="store_true", help="Emit full JSON to stdout")
    p_sc.set_defaults(func=_cmd_score)

    p_exp = sub.add_parser("export-pack", help="Export a zero-raw-text Reference Fingerprint Pack from a config JSON.")
    p_exp.add_argument("--config", required=True, help="Path to models config JSON")
    p_exp.add_argument("--out", default="anchors/reference_pack.json", help="Output fingerprint pack JSON path")
    p_exp.set_defaults(func=_cmd_export_pack)

    p_demo = sub.add_parser("demo", help="Generate a synthetic multi-style corpus and run an end-to-end demo.")
    p_demo.add_argument("--out", default="demo_out", help="Output directory for synthetic demo")
    p_demo.set_defaults(func=_cmd_demo)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
