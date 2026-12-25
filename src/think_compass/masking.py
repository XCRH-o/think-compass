"""Topic-free prose extraction and content-word skeleton masking.

Removes code fences, inline code, URLs, file paths, identifiers, and numeric literals
so stylometric and neural encoders measure *how* a model thinks rather than *what* task
it is solving.
"""

from __future__ import annotations

import re
from typing import List, Set, Tuple

# 150 neutral closed-class English function words (no domain nouns or catchphrases)
NEUTRAL_FUNC_WORDS: List[str] = list(
    dict.fromkeys(
        [
            "the", "to", "of", "and", "a", "in", "is", "it", "for", "that", "on", "with", "as", "be", "this",
            "we", "i", "not", "or", "by", "from", "are", "at", "but", "if", "can", "so", "have", "an", "all",
            "will", "should", "need", "now", "also", "just", "only", "no", "yes", "do", "does", "did",
            "has", "had", "was", "were", "been", "being", "would", "could", "may", "might", "must", "shall",
            "there", "here", "where", "when", "what", "which", "who", "how", "why", "then", "than", "more",
            "most", "some", "any", "each", "every", "both", "either", "neither", "other", "another", "same",
            "such", "very", "too", "quite", "still", "already", "yet", "again", "even", "well", "back",
            "up", "down", "out", "into", "over", "under", "about", "after", "before", "between", "through",
            "during", "without", "within", "via", "per", "my", "our", "your", "their", "its", "me", "us",
            "them", "him", "her", "these", "those", "one", "two", "first", "next", "last", "however",
            "therefore", "thus", "since", "because", "while", "though", "although", "unless", "until",
            "whether", "once", "almost", "enough", "own", "few", "many", "much", "less", "least",
            "above", "below", "off", "against", "around", "toward", "towards", "across", "along",
        ]
    )
)
FUNC_SET: Set[str] = set(NEUTRAL_FUNC_WORDS)
SKELETON_PUNCT: Set[str] = {".", "?", "!", ",", ";", ":", "—", "–", "→"}

ARTICLES: Set[str] = {"the", "a", "an"}
COPULAS: Set[str] = {"is", "are", "was", "were", "be", "been", "being", "am"}
PRON_I: Set[str] = {"i", "me", "my", "i'll", "i'm", "i've", "i'd"}
PRON_WE: Set[str] = {"we", "us", "our", "we'll", "we're", "we've", "we'd"}

TECH_CAPS: Set[str] = {
    "API", "CLI", "CSV", "JSON", "SQL", "URL", "HTTP", "HTTPS", "CPU", "GPU", "RAM", "UTC", "EOF",
    "STD", "MIN", "MAX", "RMS", "MLE", "ODE", "PDE", "FFT", "SVD", "PCA", "JSONL", "HTML", "YAML",
    "TOML", "UTF", "ASCII", "POSIX", "REGEX", "DNA", "RNA", "NAN", "INF", "PDF", "PNG", "SVG",
    "TCP", "UDP", "DNS", "SSH", "TLS", "SSL", "PID", "UID", "GID", "DIR", "PWD", "CWD", "ENV",
    "TMP", "VAR", "LOG", "XML", "CSS", "DOM", "AST", "CFG", "DAG", "BFS", "DFS", "LRU", "FIFO",
    "LIFO", "SHA", "MD5", "AES", "RSA", "JWT", "CRUD", "REST", "GRPC", "ORM", "SDK", "IDE", "GIT",
    "PR", "CI", "CD", "QA", "QC", "ML", "AI", "LLM", "NLP", "RL", "SFT", "PPO", "DPO", "KL",
    "AUC", "ROC", "FPR", "TPR", "MSE", "MAE", "RMSE", "WT", "REF", "ALT",
}

STYLE_KEEP: Set[str] = FUNC_SET | {
    "they", "like", "way", "hence", "otherwise", "instead", "different", "several", "nor", "beside",
    "beyond", "near", "upon", "else", "twice", "always", "never", "often", "sometimes", "usually",
    "likely", "probably", "possibly", "perhaps", "maybe", "actually", "really", "simply", "clearly",
    "obviously", "exactly", "specifically", "especially", "roughly", "approx", "wait", "hmm", "okay",
    "ok", "right", "let", "lets", "needs", "check", "verify", "ensure", "look", "see", "think",
    "try", "make", "sure", "find", "start", "second", "final", "done", "good", "great", "im", "ill",
    "ive", "dont", "cant", "wont", "isnt", "arent", "doesnt", "didnt", "thats", "theres", "heres",
    "weve", "id", "wed", "you",
}

FENCE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
INLINE_CODE_RE = re.compile(r"`[^`\n]{1,120}`")
URL_RE = re.compile(r"https?://\S+")
PATH_RE = re.compile(r"(?:^|\s)(?:/[\w.\-/]{3,}|[\w.\-]+/[\w.\-/]{3,})")
FILE_EXT_RE = re.compile(
    r"(?:/[\w.\-]+){2,}|\b[\w.\-]+\.(?:py|js|ts|tsx|go|rs|cpp|c|h|java|json|yaml|yml|toml|md|sh|txt|csv|sql|html|css)\b",
    re.IGNORECASE,
)
SNAKE_CAMEL_RE = re.compile(r"\b(?:[a-zA-Z]+_[a-zA-Z0-9_]+|[a-z]+[A-Z][a-zA-Z0-9]+)\b")
HEX_NUM_RE = re.compile(r"\b(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b")
CODE_LINE_RE = re.compile(
    r"^(import |from |def |class |return |for |while |if __name__|#include|const |let |var |function |SELECT |CREATE )"
)
CODE_SYM_RE = re.compile(r"[{}[\]();=<>_/]")
WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
SKEL_TOK_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|[.?!,;:—–→]")
TOK_STYLE_RE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|[!?;:—\-]+|\*\*|\n")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def strip_prose(text: str) -> str:
    """Strip code fences, inline code, code-like lines, URLs, and file paths."""
    t = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = FENCE_RE.sub(" ", t)
    t = INLINE_CODE_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    out_lines: List[str] = []
    for line in t.splitlines():
        s = line.strip()
        if not s:
            continue
        if CODE_LINE_RE.match(s):
            continue
        if len(s) > 10 and len(CODE_SYM_RE.findall(s)) / len(s) > 0.22:
            continue
        out_lines.append(s)
    t = "\n".join(out_lines)
    t = PATH_RE.sub(" ", t)
    return t


def tokenize_words(text: str) -> List[str]:
    """Extract lowercase alphabetic word tokens (preserving contractions)."""
    return [w.lower() for w in WORD_RE.findall(text)]


def extract_nox_trigrams(text: str) -> List[Tuple[str, str, str]]:
    """Extract content-free function-word + punctuation trigrams (NoX representation)."""
    toks: List[str] = []
    for tok in SKEL_TOK_RE.findall(text):
        tl = tok.lower()
        if tl in FUNC_SET or tok in SKELETON_PUNCT:
            toks.append(tl if tl in FUNC_SET else tok)
    return list(zip(toks, toks[1:], toks[2:]))


def mask_topic_free(text: str) -> str:
    """Replace code, URLs, paths, identifiers, and numeric literals with placeholders."""
    s = FENCE_RE.sub(" [CODE] ", text)
    s = INLINE_CODE_RE.sub(" [CODE] ", s)
    s = URL_RE.sub(" [URL] ", s)
    s = FILE_EXT_RE.sub(" [PATH] ", s)
    s = SNAKE_CAMEL_RE.sub(" [ID] ", s)
    s = HEX_NUM_RE.sub(" [NUM] ", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def to_style_skeleton(masked_text: str) -> str:
    """Replace all open-class content words with `W`, preserving style & discourse scaffold."""
    out: List[str] = []
    for m in TOK_STYLE_RE.finditer(masked_text):
        tok = m.group(0)
        if tok == "\n":
            out.append("NL")
        elif not tok[0].isalpha():
            out.append(tok)
        else:
            lo = tok.lower().replace("'", "")
            if lo in STYLE_KEEP:
                out.append(tok.lower())
            elif len(tok) >= 3 and tok.isupper() and tok not in TECH_CAPS:
                out.append("CAPS")
            else:
                out.append("W")
    return " ".join(out)
