# ThinkCompass Methodology

[English](methodology.md) | [简体中文](methodology_cn.md)

## 1. Topic-Free Masking & Hygiene First

Raw reasoning traces from coding or math benchmarks are heavily dominated by task-specific vocabulary (file paths, variable names, stack traces, library identifiers). Comparing raw text embeddings directly conflates **what problem the model solved** with **how the model thinks**.

ThinkCompass applies two hygiene stages before feature extraction:
1. **Prose Stripping (`strip_prose`)**: Removes fenced code blocks, inline code, URLs, file paths, and syntax-dense code lines.
2. **Content-Word Skeleton Masking (`to_style_skeleton`)**: Replaces all open-class topic words with a single placeholder `W`, retaining only closed-class function words, reasoning discourse scaffolds, punctuation, casing cues, and line breaks.
3. **RAW vs. Summary Audit (`audit_cot_texts`)**: Flags third-party rewritten summaries that masquerade as reasoning traces by checking gerund turn openers (`>= 30%`, e.g., `"Inspecting..."`) and uniform first-person progressive narration (`"I'm checking..." >= 60/10k words`).

## 2. Golden-8 Multi-Layer Stylometry

All statistics are aggregated with **equal weight per task** (preventing a single 200-turn trajectory from dominating) and standardized with **equal weight per model family** (preventing multi-checkpoint families from biasing corpus means/std).

| Layer | Feature | Metric | Direction |
| :--- | :--- | :--- | :--- |
| **L1 Lexical** | 150 neutral closed-class English function words | Classic Burrows' Delta (`BD`), Cosine Delta, JS Similarity, split-half `Self-BD` | Lower `BD` = closer (`BD=0` identical) |
| **L2 Syntax & LM** | Function-word+punctuation 3-grams (`NoX`) & 5-gram Witten-Bell char LM | Bhattacharyya overlap (`NoX`, %) & asymmetric cross-entropy (`Δbpc`) | Higher `NoX` / lower `Δbpc` = closer |
| **L3 Structure** | Topic-free skeleton TF-IDF SVD-48 + 7-state cognitive Markov chain | Cosine similarity & transition JSD | Higher = closer |
| **L4 Discourse** | 25 discourse markers + 20 scalar style features + Fightin' Words | Log-frequency cosine + Dirichlet log-odds (`z`) | Higher cosine = closer |
| **Neural (Optional)** | `W`-masked style skeleton MLP-64 + Shrinkage LDA (+ optional BGE ONNX) | Family-centered cosine similarity | Higher = closer |

### Unified Fusion Similarity

Pure Manhattan Burrows' Delta (`BD`) can penalize two models pointing in the same stylistic direction when one is more extreme (e.g., an even terser checkpoint). ThinkCompass computes a balanced fusion distance:

$$d_{\text{fusion}}(a,b) = 0.44 \cdot \frac{\text{BD}(a,b)}{1.15} + 0.20 \cdot d_{\cos}(a,b) + 0.14 \sqrt{1 - \cos_{\text{disc}}(a,b)} + 0.22 \sqrt{1 - \cos_{\text{mlp}}(a,b)}$$

mapped to an intuitive $0\text{–}100\%$ similarity via $\exp(-(d_{\text{fusion}}/0.88)^{1.75}) \times 100\%$.

## 3. Decoupled Multi-Anchor Scoring & QR Orthogonal OOD Detection

Forced-softmax classification sums probabilities to 100%, which silently pushes out-of-distribution (OOD) models onto the nearest reference anchor. ThinkCompass decouples every anchor $a$:

1. **Spatial Core Affinity**:
   $$\text{Core}(m, a) = 0.45 \exp\left(-(\text{BD}(m,a)/\tau_a)^{1.7}\right) + 0.30\,\max\!\left(0, \frac{\cos_{\text{emb}}-0.15}{0.85}\right) + 0.25\,\max\!\left(0, \frac{\cos_{\text{disc}}-0.35}{0.65}\right)^{1.4}$$
2. **Optional Archetype Signature Gate (`Sig(m, a) ∈ [0, 1]`)**: Square-root scaled hallmarks for `telegraphic`, `introspective`, or `structured` archetypes (prevents plain natural English prose without introspective markers from falsely triggering an introspective anchor).
3. **Final Independent Affinity**:
   $$\text{Aff}(m, a) = \text{Core}(m, a)^{0.58} \times \text{Sig}(m, a)^{0.42} \times 100\%$$
4. **QR Orthogonal OOD Test**: In 150-d standardized function-word space, the reference anchors span an affine subspace $Q$. For any candidate model $m$, the orthogonal component $r_\perp = (z_m - \bar{a}) - Q Q^\top (z_m - \bar{a})$ yields `orth_bd = mean(|r_perp|)`. Models whose nearest anchor BD exceeds the inter-anchor gap, whose `orth_bd >= 0.90` with `< 62%` max affinity, or whose affinities all fall `< 45%` are explicitly classified as **Independent (OOD)**.

## 4. Coding-Agent Behavioral & Pathology Diagnostics

Because reasoning **language style** is largely domain-invariant while **behavioral scale** depends strongly on benchmark difficulty and scaffold, ThinkCompass tracks behavioral metrics separately:
- Scale & budget: median/P90 turns, CoT words per turn, thinking share (`CoT / (CoT + Body)`), early-vs-late reasoning drift.
- 5-phase workflow (`EXPLORE / PLAN / IMPLEMENT / VERIFY / DEBUG`), premature patch rate, post-patch verification count.
- Tool mechanics & recovery: verb distribution, parallel calls per turn, bash overloading, tool error rate, post-error CoT expansion ratio, Mean Time To Recovery (`MTTR`).
- Pathologies: empty-CoT turn %, 8-gram repetition loop %, stuck identical-tool loop %, file edit churn %, and Pass-vs-Fail stratification.
