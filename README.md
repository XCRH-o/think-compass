# ThinkCompass

**Topic-Free Chain-of-Thought (CoT) Stylometry, Raw-vs-Summary Authenticity Auditing, Open-Set Neural Style Fingerprinting & Coding-Agent Behavioral Diagnostics.**

[English](README.md) | [简体中文](README_CN.md)

---

## Why ThinkCompass?

When evaluating reasoning LLMs or coding agents, standard benchmark pass rates tell you *whether* a model solved a task—not **how it thinks**, **whether its reasoning style closely mirrors a reference model family**, **whether an API is secretly returning rewritten action summaries instead of raw CoT**, or **what behavioral pathologies cause failures**.

**ThinkCompass** is a general-purpose, zero-hardcoding Python toolkit and CLI that turns raw model trajectory JSONL files into:

1. **RAW CoT vs. API Summary Authenticity Audit** — Automatically flags datasets where `reasoning_content` is a rewritten third-party summary (e.g., high gerund openers `"Inspecting..."` or `"I'm checking..."` narration) before it contaminates stylometric matrices.
2. **Golden-8 Topic-Free CoT Stylometry** — Strips code blocks, file paths, URLs, numbers, and domain nouns, then computes:
   - **L1 Lexical Baseline**: 150 neutral closed-class function words — Classic Burrows' Delta (`BD`), Cosine Delta, JS Similarity, and split-half noise floor (`Self-BD`).
   - **L2 Syntax & Character LM**: Content-free function-word+punctuation trigrams (`NoX`) and asymmetric Witten-Bell 5-gram character LM cross-entropy (`Δbpc`, surfacing one-way stylistic coverage / distillation asymmetry).
   - **L3 Structure & Cognitive Flow**: Topic-free SVD style embeddings + 7-state cognitive role Markov transitions (`Orient / Plan / Hypothesize / Deduce / Verify / Backtrack / Commit`).
   - **L4 Discourse & Distinctive Terms**: 25 reasoning discourse markers, 20 scalar style features, interpretable 3-axis spectrum (`Telegraphic Compression`, `First-Person Introspection`, `Structured Tension`), and Monroe et al. *Fightin' Words* log-odds.
3. **Decoupled Multi-Anchor Scoring & QR Orthogonal OOD Detection** — Scores any model against configurable reference anchors on an **independent 0–100% scale** (never forced to sum to 100%), with optional archetype signature gates and **QR orthogonal residual distance (`orth_bd`)** so genuinely independent models are cleanly identified as **OOD** instead of falsely absorbed into an anchor.
4. **Open-Set Topic-Free Neural Style Representation** — Replaces all open-class content words with `W` and fits a 64-d nonlinear MLP bottleneck + Shrinkage LDA projector (plus optional CPU ONNX `BAAI/bge-small-en-v1.5` semantic vectors).
5. **Coding-Agent Behavioral & Pathology Telemetry** — Tracks turns, thinking share, 5-phase workflow (`EXPLORE / PLAN / IMPLEMENT / VERIFY / DEBUG`), tool-verb mix, premature patching, error recovery (`MTTR`), 8-gram repetition loops, stuck-tool loops, and Pass-vs-Fail stratification.
6. **Self-Contained Bilingual Offline Report** — Generates a single-file HTML report (zero CDN dependencies, instant EN/中文 toggle, interactive pairwise comparator, matrix view, and model profiles) plus a GitHub-ready Markdown summary.

---

## Quick Start

### Use as a One-Click Agent Skill (Claude Code / Antigravity / Codex)

This entire repository is a ready-to-use **Agent Skill** ([`SKILL.md`](SKILL.md)) with an auto-bootstrapping one-click launcher ([`scripts/run.sh`](scripts/run.sh)):

```bash
# Install directly into your coding agent's skills directory (e.g., Antigravity / Codex / Agent Skills)
git clone https://github.com/XCRH-o/think-compass.git ~/.gemini/config/skills/think-compass

# Or run any workflow in 1 command (auto-bootstraps venv if needed)
bash scripts/run.sh score my_model.jsonl --label "My-Model" --out out
bash scripts/run.sh audit my_model.jsonl
bash scripts/run.sh serve          # opens the interactive dashboard on http://127.0.0.1:8765/
```

### Installation (Python Library & CLI)

```bash
pip install -e .

# Optional: enable CPU ONNX BGE-small semantic embeddings
pip install -e ".[neural]"
```

### 1-Command Reproducible Demo (Zero Download)

```bash
think-compass demo --out demo_out
```

This synthesizes a 6-model benchmark covering 3 style archetypes, 1 close derivative, 1 out-of-distribution independent model, and 1 API-summary trap (automatically intercepted by the auditor!), producing:
- `demo_out/analysis.json` — full structured telemetry
- `demo_out/summary.md` — Markdown report
- `demo_out/report.html` — interactive bilingual offline report

### CLI Usage

```bash
# 1. Score ANY of your own models against the bundled 23-model Reference Fingerprint Pack (zero raw trajectories included!)
think-compass score my_model.jsonl --label "My-Model" --out my_score

# 2. Audit whether a trajectory JSONL contains true RAW CoT or rewritten API summaries
think-compass audit my_model.jsonl --fail-on-summary

# 3. Quickly compare any two model trajectory files in the terminal
think-compass compare model_a.jsonl model_b.jsonl --label-a "Model A" --label-b "Model B"

# 4. Run full multi-model analysis from a config JSON
think-compass analyze --config examples/config.example.json --out output

# 5. Export your own zero-raw-text Reference Fingerprint Pack
think-compass export-pack --config examples/config.example.json --out anchors/custom_pack.json

# 6. Re-render HTML report from an existing analysis.json
think-compass report output/analysis.json --out output/report.html
```

### Python API

```python
from think_compass import (
    ModelSpec,
    ThinkCompassPipeline,
    audit_cot_records,
    load_trajectories,
    render_html_report,
    render_markdown_summary,
)

# Audit a single file
trajs = load_trajectories("path/to/model.jsonl")
print(audit_cot_records(trajs))

# Run multi-model pipeline
pipe = ThinkCompassPipeline(
    models=[
        ModelSpec(id="ref_a", path="ref_a.jsonl", label="Ref A", family="fam_a", archetype="telegraphic"),
        ModelSpec(id="ref_b", path="ref_b.jsonl", label="Ref B", family="fam_b", archetype="introspective"),
        ModelSpec(id="ref_c", path="ref_c.jsonl", label="Ref C", family="fam_c", archetype="structured"),
        ModelSpec(id="cand",  path="cand.jsonl",  label="Candidate", family="fam_x"),
    ],
    anchors=["ref_a", "ref_b", "ref_c"],
)
result = pipe.run()
result.to_json("out/analysis.json")
render_html_report(result.payload, "out/report.html")
print(render_markdown_summary(result.payload))
```

---

## Supported Input Formats

`think_compass.schema.load_trajectories` automatically detects and normalizes `.jsonl`, `.jsonl.gz`, and `.json` files in any of three common formats:

1. **Native multi-turn format**: `{"task_id": "...", "turns": [{"cot": "...", "body": "...", "tcs": [...]}], "reward": 1.0}`
2. **OpenAI / Anthropic / SWE-agent chat `messages`**: extracts `reasoning_content`, `thinking` content blocks, `<think>...</think>` tags, `tool_calls`, and tool error observations automatically.
3. **Single-turn reasoning QA**: `{"id": "...", "reasoning_content": "...", "content": "...", "correct": true}`.

See [`examples/import_hf_public.py`](examples/import_hf_public.py) for importing public HuggingFace reasoning datasets (such as open-weights DeepSeek-R1 / OpenThoughts / SWE-Gym trajectories).

---

## Documentation

- [Methodology Whitepaper (English)](docs/methodology.md)
- [方法论白皮书（中文）](docs/methodology_cn.md)

## Development & Testing

```bash
pytest -q
python3 scripts/check_sanitization.py
```

## Bundled Reference Fingerprint Pack (`src/think_compass/anchors/`)

To let anyone score their own model against the Big-Three anchors and 20 peer models **without distributing any raw trajectories or task prompts**, this package bundles a compact, zero-raw-text statistical fingerprint pack (automatically packaged in wheels so `think-compass score my_model.jsonl` works from any directory):
- `src/think_compass/anchors/reference_pack.json` — pure numeric style profiles (150 neutral function-word frequencies, 25 discourse markers, 20 scalar metrics, content-free function-word+punctuation `NoX` trigrams, 7×7 cognitive transition matrices, and QR anchor-plane basis for OOD detection).
- `src/think_compass/anchors/reference_pack_projector.npz` — frozen content-free SVD-48 and `W`-masked Neural MLP-64 weights + reference centroids (saved as zero-pickle Unicode arrays for cross-version NumPy portability; vocabulary contains **zero open-class content words**), enabling instant zero-retrain neural style similarity in ~1 second via `think-compass score`.

## Static Web Showcase (GitHub Pages)

This repository includes a pure-static, zero-backend interactive showcase dashboard at [`docs/index.html`](docs/index.html) (containing aggregate stylometric statistics and generic function/reasoning-word distributions—all raw trajectory excerpts and task-specific entity terms have been stripped) plus [`.github/workflows/pages.yml`](.github/workflows/pages.yml) (which runs `scripts/check_sanitization.py` as a pre-deploy gate) for 1-click GitHub Pages hosting:
1. Push to GitHub (`main` branch).
2. Open **Settings → Pages → Source** and select **GitHub Actions** (or **Deploy from a branch → `main` / `/docs`**).
3. To generate your own report from custom trajectories, run `think-compass analyze --config ... --out out` (or `think-compass demo --out demo_out`).

## License

**MIT + NO CLAUDE License (`MITNC-1.0`)** (`LicenseRef-MITNC-1.0`) — see [LICENSE](LICENSE).
Note: `MITNC-1.0` is a source-available license (not OSI-approved due to its entity-specific exclusion clause).
