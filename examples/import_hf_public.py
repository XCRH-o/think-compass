#!/usr/bin/env python3
"""Example script showing how to convert a public HuggingFace reasoning dataset to ThinkCompass JSONL.

Requires optional dependency: `pip install datasets`

Example (public open-weights reasoning dataset):
    python3 examples/import_hf_public.py \
        --dataset open-thoughts/OpenThoughts-114k \
        --split train \
        --limit 200 \
        --out data/openthoughts_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from think_compass.schema import split_think_tags


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert a public HF reasoning dataset into ThinkCompass JSONL.")
    ap.add_argument("--dataset", required=True, help="HuggingFace dataset repo ID")
    ap.add_argument("--config", default=None, help="Optional dataset config name")
    ap.add_argument("--split", default="train", help="Dataset split")
    ap.add_argument("--limit", type=int, default=200, help="Max trajectories to export")
    ap.add_argument("--out", required=True, help="Output .jsonl path")
    args = ap.parse_args()

    from datasets import load_dataset  # type: ignore

    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_p.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(ds):
            if written >= args.limit:
                break
            cot = str(row.get("reasoning_content") or row.get("thinking") or row.get("thought") or "").strip()
            body = str(row.get("content") or row.get("response") or row.get("answer") or "").strip()
            if not cot and isinstance(row.get("conversations"), list):
                for msg in row["conversations"]:
                    if msg.get("from") in ("gpt", "assistant"):
                        tc, tb = split_think_tags(str(msg.get("value", "")))
                        if tc:
                            cot, body = tc, tb
                            break
            if not cot and "<think>" in body.lower():
                cot, body = split_think_tags(body)
            if not cot:
                continue
            rec = {
                "task_id": str(row.get("id") or f"hf_{idx:05d}"),
                "turns": [{"cot": cot, "body": body, "tcs": []}],
                "reward": None,
                "status": "ok",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(f"Exported {written} trajectories to {out_p}")


if __name__ == "__main__":
    main()
