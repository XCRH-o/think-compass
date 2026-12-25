"""Unified trajectory schema and multi-format JSONL loaders."""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

THINK_TAG_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
TEST_CMD_RE = re.compile(
    r"\b(pytest|unittest|cargo\s+test|go\s+test|npm\s+test|jest|vitest|mvn\s+test|ctest|phpunit|rspec)\b",
    re.IGNORECASE,
)
MODIFY_CMD_RE = re.compile(
    r"(?:>>?|\bsed\s+-i|\bpatch\b|\btee\b|\bcat\s+<<|\brm\b|\bmv\b|\bcp\b|\bgit\s+apply\b)",
    re.IGNORECASE,
)
OVERLOAD_CMD_RE = re.compile(
    r"(?:^\s*(?:cat|head|tail|sed|awk|grep|rg|find|ls|wc)\b|python3?\s+-c\s+['\"].{80,})",
    re.IGNORECASE,
)
ERR_OBS_RE = re.compile(
    r"(?:traceback \(most recent call last\)|exit code[:\s]+[1-9]|command failed|syntaxerror|typeerror|nameerror|importerror|filenotfounderror|assertionerror|\berror:|\bfailed\b)",
    re.IGNORECASE,
)


@dataclass
class ToolCall:
    """Normalized representation of a single agent tool invocation."""

    name: str
    verb: str = "OTHER"
    target: Optional[str] = None
    sig: Optional[str] = None
    is_modify: bool = False
    is_test: bool = False
    is_overload: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "verb": self.verb,
            "target": self.target,
            "sig": self.sig,
            "is_modify": self.is_modify,
            "is_test": self.is_test,
            "is_overload": self.is_overload,
        }


@dataclass
class Turn:
    """Single assistant reasoning + response + tool-use turn."""

    cot: str = ""
    body: str = ""
    tcs: List[Dict[str, Any]] = field(default_factory=list)
    prev_err: bool = False
    obs_err: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cot": self.cot,
            "body": self.body,
            "tcs": self.tcs,
            "prev_err": self.prev_err,
            "obs_err": self.obs_err,
        }


@dataclass
class Trajectory:
    """Normalized task trajectory for a model."""

    task_id: str
    turns: List[Turn] = field(default_factory=list)
    reward: Optional[float] = None
    status: str = "ok"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "turns": [t.to_dict() for t in self.turns],
            "reward": self.reward,
            "status": self.status,
            "metadata": self.metadata,
        }


def split_think_tags(text: str) -> Tuple[str, str]:
    """Extract `<think>...</think>` blocks into `(cot, body)`."""
    if not text:
        return "", ""
    matches = THINK_TAG_RE.findall(text)
    if not matches:
        return "", text.strip()
    cot = "\n\n".join(m.strip() for m in matches if m.strip())
    body = THINK_TAG_RE.sub("", text).strip()
    return cot, body


def normalize_tool_call(raw_tc: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize heterogeneous OpenAI/Anthropic/agent tool calls into canonical verbs."""
    if "verb" in raw_tc and "is_modify" in raw_tc:
        return dict(raw_tc)

    fn = raw_tc.get("function") if isinstance(raw_tc.get("function"), dict) else {}
    name = str(raw_tc.get("name") or fn.get("name") or raw_tc.get("tool") or "tool")
    nl = name.lower()
    args = raw_tc.get("arguments", raw_tc.get("input", fn.get("arguments", "")))
    if isinstance(args, str):
        try:
            args_dict = json.loads(args) if args.strip().startswith("{") else {"raw": args}
        except Exception:
            args_dict = {"raw": args}
    elif isinstance(args, dict):
        args_dict = args
    else:
        args_dict = {}

    cmd = str(args_dict.get("command") or args_dict.get("cmd") or args_dict.get("raw") or "")
    target = args_dict.get("path") or args_dict.get("file_path") or args_dict.get("filename")
    if target is not None:
        target = str(target)

    verb = "OTHER"
    is_modify = False
    is_test = False
    is_overload = False

    if any(k in nl for k in ("bash", "shell", "exec", "terminal", "run_command", "cmd")):
        verb = "EXEC"
        is_test = bool(TEST_CMD_RE.search(cmd))
        is_modify = bool(MODIFY_CMD_RE.search(cmd))
        is_overload = bool(OVERLOAD_CMD_RE.search(cmd))
    elif any(k in nl for k in ("edit", "write", "patch", "replace", "create_file", "str_replace")):
        verb = "EDIT"
        is_modify = True
    elif any(k in nl for k in ("read", "view", "cat", "open_file")):
        verb = "READ"
    elif any(k in nl for k in ("search", "grep", "glob", "find", "list")):
        verb = "SEARCH"
    elif any(k in nl for k in ("plan", "todo", "think")):
        verb = "PLAN"
    elif any(k in nl for k in ("test", "pytest", "verify")):
        verb = "TEST"
        is_test = True

    sig = f"{verb}:{target or cmd[:80].strip()}"
    return ToolCall(
        name=name,
        verb=verb,
        target=target,
        sig=sig,
        is_modify=is_modify,
        is_test=is_test,
        is_overload=is_overload,
    ).to_dict()


def _extract_content_and_thinking(content: Any, explicit_cot: str = "") -> Tuple[str, str]:
    """Handle string or Anthropic-style content block lists."""
    cots: List[str] = [explicit_cot.strip()] if explicit_cot and explicit_cot.strip() else []
    bodies: List[str] = []
    if isinstance(content, str):
        if not cots and "<think>" in content.lower():
            tc, tb = split_think_tags(content)
            if tc:
                cots.append(tc)
            if tb:
                bodies.append(tb)
        elif content.strip():
            bodies.append(content.strip())
    elif isinstance(content, list):
        for blk in content:
            if isinstance(blk, str):
                if blk.strip():
                    bodies.append(blk.strip())
                continue
            if not isinstance(blk, dict):
                continue
            btype = str(blk.get("type") or "").lower()
            if btype in ("thinking", "reasoning", "thought"):
                t = str(blk.get("thinking") or blk.get("text") or blk.get("reasoning") or "").strip()
                if t:
                    cots.append(t)
            elif btype in ("text", "output_text", ""):
                t = str(blk.get("text") or blk.get("content") or "").strip()
                if t:
                    if not cots and "<think>" in t.lower():
                        tc, tb = split_think_tags(t)
                        if tc:
                            cots.append(tc)
                        if tb:
                            bodies.append(tb)
                    else:
                        bodies.append(t)
    return "\n\n".join(cots).strip(), "\n\n".join(bodies).strip()


def _obs_has_error(msg: Dict[str, Any]) -> bool:
    if msg.get("is_error") or msg.get("error"):
        return True
    txt = msg.get("content")
    if isinstance(txt, list):
        txt = " ".join(str(b.get("text") or b.get("content") or "") for b in txt if isinstance(b, dict))
    return bool(ERR_OBS_RE.search(str(txt or "")[:2000]))


def parse_record(rec: Dict[str, Any], idx: int = 0) -> Trajectory:
    """Parse any common LLM trajectory JSON record into a canonical `Trajectory`."""
    tid = str(rec.get("task_id") or rec.get("instance_id") or rec.get("id") or f"task_{idx:05d}")
    reward = rec.get("reward")
    if reward is None and "correct" in rec:
        reward = 1.0 if rec["correct"] else 0.0
    elif reward is None and "passed" in rec:
        reward = 1.0 if rec["passed"] else 0.0
    elif reward is not None:
        try:
            reward = float(reward)
        except (TypeError, ValueError):
            reward = None
    status = str(rec.get("status") or "ok")

    # Format 1: Native ThinkCompass format with `turns`
    if isinstance(rec.get("turns"), list):
        turns: List[Turn] = []
        for t in rec["turns"]:
            if not isinstance(t, dict):
                continue
            explicit_cot = str(t.get("cot") or t.get("thinking") or t.get("reasoning_content") or "")
            raw_body = t.get("body") if "body" in t else t.get("content", "")
            cot, body = _extract_content_and_thinking(raw_body, explicit_cot)
            raw_tcs = t.get("tcs") or t.get("tool_calls") or []
            tcs = [normalize_tool_call(tc) for tc in raw_tcs if isinstance(tc, dict)]
            turns.append(
                Turn(
                    cot=cot,
                    body=body,
                    tcs=tcs,
                    prev_err=bool(t.get("prev_err", False)),
                    obs_err=bool(t.get("obs_err", False)),
                )
            )
        return Trajectory(task_id=tid, turns=turns, reward=reward, status=status)

    # Format 2: Chat `messages` list (OpenAI / Anthropic / SWE-agent)
    if isinstance(rec.get("messages"), list):
        turns = []
        prev_err = False
        for msg in rec["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").lower()
            if role == "assistant":
                explicit_cot = str(
                    msg.get("reasoning_content")
                    or msg.get("thinking")
                    or msg.get("reasoning")
                    or msg.get("thought")
                    or ""
                )
                cot, body = _extract_content_and_thinking(msg.get("content", ""), explicit_cot)
                raw_tcs = list(msg.get("tool_calls") or [])
                if isinstance(msg.get("content"), list):
                    for blk in msg["content"]:
                        if isinstance(blk, dict) and blk.get("type") == "tool_use":
                            raw_tcs.append(blk)
                tcs = [normalize_tool_call(tc) for tc in raw_tcs if isinstance(tc, dict)]
                turns.append(Turn(cot=cot, body=body, tcs=tcs, prev_err=prev_err, obs_err=False))
                prev_err = False
            elif role in ("tool", "observation", "environment"):
                is_err = _obs_has_error(msg)
                if turns:
                    turns[-1].obs_err = turns[-1].obs_err or is_err
                prev_err = is_err
        return Trajectory(task_id=tid, turns=turns, reward=reward, status=status)

    # Format 3: Single-turn QA / reasoning record
    explicit_cot = str(
        rec.get("reasoning_content")
        or rec.get("thinking")
        or rec.get("cot")
        or rec.get("thought")
        or ""
    )
    raw_body = rec.get("content") if "content" in rec else rec.get("response", rec.get("answer", ""))
    cot, body = _extract_content_and_thinking(raw_body, explicit_cot)
    turns = [Turn(cot=cot, body=body)] if (cot or body) else []
    return Trajectory(task_id=tid, turns=turns, reward=reward, status=status)


def load_trajectories(path: Union[str, Path], max_records: Optional[int] = None) -> List[Trajectory]:
    """Load trajectories from `.jsonl`, `.jsonl.gz`, or `.json` file."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    trajs: List[Trajectory] = []
    with opener(p, "rt", encoding="utf-8") as fh:
        if p.suffix == ".json":
            raw = json.load(fh)
            items: Sequence[Dict[str, Any]] = raw if isinstance(raw, list) else raw.get("records", [raw])
            for idx, item in enumerate(items):
                if max_records is not None and len(trajs) >= max_records:
                    break
                if isinstance(item, dict):
                    trajs.append(parse_record(item, idx))
        else:
            for idx, line in enumerate(fh):
                if max_records is not None and len(trajs) >= max_records:
                    break
                s = line.strip()
                if not s:
                    continue
                trajs.append(parse_record(json.loads(s), idx))
    return trajs


def iter_cot_texts(trajs: Iterable[Trajectory]) -> Iterable[str]:
    for r in trajs:
        for t in r.turns:
            if t.cot.strip():
                yield t.cot
