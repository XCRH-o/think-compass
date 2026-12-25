---
name: think-compass
description: >
  One-click LLM Chain-of-Thought (CoT) stylometry, RAW-vs-Summary authenticity auditing,
  Big-Three / 18-model reference similarity scoring, and coding-agent behavioral diagnostics.
  Use whenever the user asks to analyze or compare LLM thinking/CoT styles, check whether a
  new model or checkpoint resembles GPT / Claude Opus / Gemini / DeepSeek / Kimi / Qwen / GLM /
  MiniMax, audit whether `reasoning_content` is true raw CoT or an API summary, run a pairwise
  model comparison, diagnose agent trajectory behavior/pathologies, or launch the ThinkCompass
  interactive web dashboard.
  （当用户要求分析或对比大模型思考/CoT风格、测新模型像哪家参考模型、检测思维链是否被改写成摘要、
  对比两个模型轨迹、诊断Agent行为病灶，或一键启动 ThinkCompass 看板时使用本技能。）
---

# ThinkCompass — One-Click CoT Stylometry & Agent Diagnostics Skill

This entire repository works both as a standalone Python package (`think-compass`) and as a
**zero-config Agent Skill**. Everything runs from the skill directory via the single entrypoint
`scripts/run.sh`, which automatically locates an existing Python (`numpy/scipy/scikit-learn`)
or bootstraps a local `.venv` on first run. In read-only skill directories, set
`THINK_COMPASS_PYTHON=/path/to/python3` to point directly at a preinstalled interpreter.

## Bundled Assets (Ready Out of the Box)

| Path | Purpose |
| :--- | :--- |
| `scripts/run.sh` | One-click launcher (`setup`, `score`, `audit`, `compare`, `analyze`, `demo`, `serve`) |
| `src/think_compass/anchors/reference_pack.json` | Zero-raw-text statistical fingerprints of 18 reference models (Big-Three anchors + 15 peer models) |
| `src/think_compass/anchors/reference_pack_projector.npz` | Frozen content-free SVD-48 & `W`-masked Neural MLP-64 style projector (zero-pickle Unicode arrays) |
| `docs/index.html` | Pure-static offline showcase dashboard (25 models, aggregate stats & generic function/reasoning-word distributions; raw trajectory excerpts stripped) |

---

## Quick Decision Tree (Pick the Right One-Click Command)

Resolve `SKILL_DIR` to the directory containing this `SKILL.md`, then run:

### 1. Score a New Model Against All 18 Reference Models (Most Common)
Use when the user provides a single `.jsonl`, `.jsonl.gz`, or `.json` file (supports native turns, OpenAI/Anthropic/SWE-agent `messages`, `<think>` tags, or single-turn QA):
```bash
bash "$SKILL_DIR/scripts/run.sh" score /path/to/model.jsonl --label "My-Model" --out ./think_compass_out
```
Outputs:
- Terminal scorecard (RAW CoT audit, decoupled 0–100% Big-Three affinities, QR orthogonal OOD verdict, X/Y/Z 3-axis coordinates, Top-10 closest reference models across Fusion / BD / NoX / Neural MLP / Discourse)
- `./think_compass_out/score.json` and `./think_compass_out/score.md`

### 2. Audit Whether `reasoning_content` Is True RAW CoT or a Rewritten Summary
Always run this (or inspect the audit block in `score`) before trusting similarity scores from a commercial API:
```bash
bash "$SKILL_DIR/scripts/run.sh" audit /path/to/model.jsonl --fail-on-summary
```
- Flags third-person gerund openers (`>= 30%`, e.g., `"Inspecting..."`) and uniform `"I'm <verb>ing"` narration (`>= 60/10k words`).
- Note on sampling: standalone `audit` inspects the first 500 non-empty reasoning turns, while `score`'s embedded audit inspects up to 6 turns per trajectory (capped at 500 turns), so slight percentage differences are expected when both verdicts agree.
- **Rule**: Never mix `likely_summary` traces into RAW CoT similarity comparisons.

### 3. Quick Side-by-Side Comparison of Two Trajectory Files
```bash
bash "$SKILL_DIR/scripts/run.sh" compare /path/to/model_a.jsonl /path/to/model_b.jsonl --label-a "Model A" --label-b "Model B"
```

### 4. Full Multi-Model Pipeline + Bilingual Offline HTML Report
Prepare a `config.json` following `examples/config.example.json`, then run:
```bash
bash "$SKILL_DIR/scripts/run.sh" analyze /path/to/config.json --out ./think_compass_report
```
Generates `analysis.json`, `summary.md`, and a zero-CDN interactive `report.html` (with EN/中文 toggle).
To also export your own zero-raw-text fingerprint pack:
```bash
bash "$SKILL_DIR/scripts/run.sh" export-pack /path/to/config.json --out ./custom_pack.json
```

### 5. One-Click Local Web Dashboard Preview
Start a local static server for the bundled showcase (`docs/`) or a generated report folder:
```bash
bash "$SKILL_DIR/scripts/run.sh" serve                 # serves docs/ on http://127.0.0.1:8765/
bash "$SKILL_DIR/scripts/run.sh" serve ./out 8800      # serves custom folder on port 8800
```

### 6. One-Click Reproducible Synthetic Demo (No Data Required)
```bash
bash "$SKILL_DIR/scripts/run.sh" demo --out ./demo_out
```

---

## How to Interpret & Report Results to the User

When summarizing ThinkCompass output for the user, always explain metrics in plain language:
- **Unified Fusion Similarity (`0–100%`, higher = closer)**: Balanced composite combining neutral function-word absolute distance (`BD`), function-word direction (`Cosine Delta`), 25-d discourse markers, and `W`-masked Neural MLP-64 style embeddings.
- **Function-Word BD (Burrows' Delta, lower = closer)**: Topic-free lexical distance across 150 closed-class English function words (`0` = identical, `0.25–0.45` ≈ same-model split-half floor, `0.45–0.75` = closely aligned, `> 1.15` = distinct style families).
- **Decoupled Anchor Affinities (`0–100%`, NOT forced to sum to 100%)**: Each reference anchor is scored independently via `Core^0.58 × Sig^0.42`.
- **Verdict Tiers**:
  - `tight`: Strong single-pole alignment (`>= 65%` and leading #2 by `>= 18%`)
  - `hybrid`: Blends two poles (`#2 >= 48%` and gap `< 18%`)
  - `biased`: Moderate tilt (`45–65%`)
  - `ood`: **Independent style** — far from all anchors (`min_anchor_bd >= anchor_min_gap * 0.98`, or high QR orthogonal residual `orth_bd >= 0.90` with `< 62%` max affinity, or all affinities `< 45%`).
- **Benchmark Comparability**: CoT *language style* generalizes well across benchmarks, whereas *agent behavioral metrics* (turns, thinking length, error rate, pass rate) should only be compared across matched benchmarks and scaffolds.

For complete mathematical details, read `docs/methodology.md` (EN) or `docs/methodology_cn.md` (中文).
