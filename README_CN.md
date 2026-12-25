# ThinkCompass（思考风格罗盘）

**面向大模型思维链（CoT）的去话题文体学分析、RAW/摘要真伪审计、开放集神经风格指纹与 Coding-Agent 行为病理诊断工具包。**

[English](README.md) | [简体中文](README_CN.md)

---

## 为什么做 ThinkCompass？

评测推理大模型或 Coding Agent 时，通过率只能告诉你“做没做对”，却回答不了几个更关键的问题：
- 两个模型的**思考风格到底有多像**，像在用词习惯、句式节奏还是口癖过渡词？
- 某个接口返回的 `reasoning_content` 到底是**原生思考（RAW CoT）**，还是被改写过的**行为摘要**？
- 一个新模型是贴近某个参照系，还是**与所有参照模型都不像的独立派（OOD）**？
- 失败轨迹背后到底卡在**过早改代码、8-gram 复读循环、工具原地打转，还是缺验证**？

**ThinkCompass** 是一套完全配置驱动、零硬编码的 Python 工具库与命令行工具，喂入任意模型的 JSONL 轨迹即可输出完整量化分析与离线交互报告：

1. **RAW CoT 与 API 摘要真伪审计器**：自动检测第三人称动名词句首（如 `"Inspecting..."`）与 `"I'm <verb>ing"` 叙述占比，在进入相似度矩阵前拦截摘要污染。
2. **Golden-8 四层去话题文体学**：剥离代码块、文件路径、URL、数字与专有名词，仅保留纯语言骨架：
   - **L1 词法底色**：150 个中性英语功能词的 Classic Burrows' Delta (`BD`)、Cosine Delta、JS 相似度与劈半噪声下限 (`Self-BD`)。
   - **L2 句法与字符分布**：屏蔽实词后的虚词+标点 3-gram 重合度 (`NoX`)，以及非对称 Witten-Bell 5-gram 字符语言模型交叉熵 (`Δbpc`，可识别单向风格覆盖/蒸馏不对称性)。
   - **L3 结构与认知流**：去话题 SVD 风格嵌入 + 7 状态认知角色转移矩阵（`定位 / 规划 / 假设 / 推导 / 验证 / 回溯 / 定稿`）。
   - **L4 话语与显著词**：25 维思考口癖、20 项标量特征、可解释三轴（电报压缩度 / 第一人称内省 / 结构化张力）及 Monroe *Fightin' Words* 显著词。
3. **解耦多锚点独立计分 & QR 正交 OOD 检测**：对用户自定义的任意参照锚点分别给出 **0–100% 独立相似度**（不强行归一为 100%），结合可选的原型指纹门控与 150 维空间 **QR 正交残差 (`orth_bd`)**，准确识别与参照模型都不像的**独立派（OOD）**。
4. **开放集去话题神经风格表征**：将所有开放实词统一掩码为 `W`，训练 64 维非线性 MLP 瓶颈与 Shrinkage LDA 度量空间（并支持可选的 CPU ONNX `BAAI/bge-small-en-v1.5` 语义向量）。
5. **Coding-Agent 行为与病理诊断**：统计轮次、思考占比、五阶段工作流（探索/规划/实现/验证/调试）、工具动词结构、过早修改、报错恢复轮次（MTTR）、8-gram 复读、卡死循环与 Pass-vs-Fail 分层对比。
6. **单文件双语离线交互报告**：零外部 CDN 依赖，一键切换 **中文 / EN**，包含锚点罗盘、两两模型直比面板、全库相似度矩阵与单模型档案，同时导出 Markdown 摘要。

---

## 快速上手

### 作为「一键式 Agent Skill」直接使用（支持 Claude Code / Antigravity / Codex）

整个仓库本身就是一个开箱即用的完整 **Agent Skill**（根目录 [`SKILL.md`](SKILL.md) + 自动初始化启动脚本 [`scripts/run.sh`](scripts/run.sh)）：

```bash
# 克隆到你的 Agent 技能目录即可自动触发（例如 Antigravity / Codex / 通用 Agent Skills）
git clone https://github.com/XCRH-o/think-compass.git ~/.gemini/config/skills/think-compass

# 或直接用一条命令一键启动（首次运行自动建虚拟环境并安装依赖）
bash scripts/run.sh score my_model.jsonl --label "我的模型" --out out
bash scripts/run.sh audit my_model.jsonl
bash scripts/run.sh serve          # 一键本地拉起交互式看板 http://127.0.0.1:8765/
```

### 作为 Python 工具库与 CLI 安装

```bash
pip install -e .

# 可选：开启 CPU ONNX BGE-small 语义向量编码
pip install -e ".[neural]"
```

### 一条命令跑通可复现 Demo（无需联网下载）

```bash
think-compass demo --out demo_out
```

内置合成 6 组模型轨迹（3 个典型风格锚点 + 1 个近邻模型 + 1 个独立派 OOD 模型 + 1 个会被自动拦截的 API 摘要样本），约 2 秒产出：
- `demo_out/analysis.json` — 结构化完整指标
- `demo_out/summary.md` — Markdown 评测摘要
- `demo_out/report.html` — 离线双语交互 HTML 报告

### 常用 CLI 命令

```bash
# 1. 用内置 18 模型「零原文统计指纹包」直接给你自己的模型打分（支持 pip 安装后任意目录零参数调用）
think-compass score my_model.jsonl --label "我的模型" --out my_score

# 2. 审计轨迹文件是否为原生 RAW CoT（若疑似摘要返回非零退出码）
think-compass audit my_model.jsonl --fail-on-summary

# 3. 终端快速对比任意两个模型轨迹文件
think-compass compare model_a.jsonl model_b.jsonl --label-a "模型A" --label-b "模型B"

# 4. 按配置文件运行完整多模型分析流水线
think-compass analyze --config examples/config.example.json --out output

# 5. 从你自己的模型集导出零原文统计指纹包
think-compass export-pack --config examples/config.example.json --out anchors/custom_pack.json

# 6. 从已保存的 analysis.json 重新渲染 HTML 报告
think-compass report output/analysis.json --out output/report.html
```

### Python 调用示例

```python
from think_compass import (
    ModelSpec,
    ThinkCompassPipeline,
    audit_cot_records,
    load_trajectories,
    render_html_report,
    render_markdown_summary,
)

# 审计单个轨迹文件
trajs = load_trajectories("path/to/model.jsonl")
print(audit_cot_records(trajs))

# 运行多模型分析流水线
pipe = ThinkCompassPipeline(
    models=[
        ModelSpec(id="ref_a", path="ref_a.jsonl", label="参照A", family="fam_a", archetype="telegraphic"),
        ModelSpec(id="ref_b", path="ref_b.jsonl", label="参照B", family="fam_b", archetype="introspective"),
        ModelSpec(id="ref_c", path="ref_c.jsonl", label="参照C", family="fam_c", archetype="structured"),
        ModelSpec(id="cand",  path="cand.jsonl",  label="待测模型", family="fam_x"),
    ],
    anchors=["ref_a", "ref_b", "ref_c"],
)
result = pipe.run()
result.to_json("out/analysis.json")
render_html_report(result.payload, "out/report.html")
print(render_markdown_summary(result.payload))
```

---

## 支持的轨迹格式

`load_trajectories` 自动兼容 `.jsonl`、`.jsonl.gz` 与 `.json` 三类主流格式：
1. **标准多轮格式**：`{"task_id": "...", "turns": [{"cot": "...", "body": "...", "tcs": [...]}], "reward": 1.0}`
2. **OpenAI / Anthropic / SWE-agent `messages` 对话格式**：自动抽取 `reasoning_content`、`thinking` 内容块、`<think>...</think>` 标签、`tool_calls` 及工具报错观测。
3. **单轮推理解题格式**：`{"id": "...", "reasoning_content": "...", "content": "...", "correct": true}`。

公开 HuggingFace 推理数据集导入模板见 [`examples/import_hf_public.py`](examples/import_hf_public.py)。

---

## 文档与测试

- [方法论白皮书（中文）](docs/methodology_cn.md)
- [Methodology Whitepaper (English)](docs/methodology.md)

```bash
pytest -q
python3 scripts/check_sanitization.py
```

## 内置 18 模型「零原文参考指纹包」（`src/think_compass/anchors/`）

为了让社区任何人**无需拿到任何原始轨迹**就能测自己模型与御三家及主流模型的相似度，Python 包内直接随 wheel 附带了一套纯数字统计指纹包（任意目录直接运行 `think-compass score my_model.jsonl` 即可）：
- `src/think_compass/anchors/reference_pack.json`：仅含纯数值特征（150 维中性英语虚词频率、25 维思考口癖、20 项标量指标、纯虚词+标点 `NoX` 三元组、7×7 认知转移矩阵及 QR 正交 OOD 基底），**不含一句原文或题目内容**；
- `src/think_compass/anchors/reference_pack_projector.npz`：冻结的去话题 SVD-48 与全实词掩码 `W` 神经 MLP-64 投影器权重及参照模型中心向量（无 pickle 纯 Unicode 数组，兼容 NumPy 1.24–2.x，词表零实词），执行 `think-compass score my_model.jsonl` 即可在 1–2 秒内完成零重训全套打分与排名。

## 静态网页展示托管（GitHub Pages）

本仓库内置纯静态、零后端的交互式展示看板 [`docs/index.html`](docs/index.html)（仅保留聚合风格相似度统计与通用功能词/推理常用词分布，已剔除原始轨迹原文与题目专有词），并附带已接入前置卫生门禁的 [`.github/workflows/pages.yml`](.github/workflows/pages.yml)：
1. 将代码推到 GitHub 的 `main` 分支；
2. 在仓库 **Settings → Pages → Source** 中选择 **GitHub Actions**（或直接选 **Deploy from a branch → `main` 分支 `/docs` 目录**），即可自动获得公网静态访问地址；
3. 如需用你自己的轨迹生成报告，运行 `think-compass analyze --config ... --out out`（或 `think-compass demo --out demo_out`）即可。

## 开源协议

**MIT + NO CLAUDE License (`MITNC-1.0`)**（`LicenseRef-MITNC-1.0`）— 详见 [LICENSE](LICENSE)。
说明：`MITNC-1.0` 属于“源码可用（Source-Available）”自定义协议（因排斥特定主体，不属于严格 OSI 认证协议）。
