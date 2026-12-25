#!/usr/bin/env bash
# One-click launcher for ThinkCompass (works both as an Agent Skill and standalone CLI wrapper).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$REPO_DIR/.venv"

pick_python() {
  # 1. Explicit override
  if [[ -n "${THINK_COMPASS_PYTHON:-}" ]] && [[ -x "$THINK_COMPASS_PYTHON" ]]; then
    echo "$THINK_COMPASS_PYTHON"
    return 0
  fi
  # 2. Local skill virtualenv
  if [[ -x "$VENV_DIR/bin/python3" ]]; then
    echo "$VENV_DIR/bin/python3"
    return 0
  fi
  # 3. Active python3 if core deps are already available
  if command -v python3 >/dev/null 2>&1; then
    if python3 -c "import numpy, scipy, sklearn" >/dev/null 2>&1; then
      command -v python3
      return 0
    fi
  fi
  return 1
}

ensure_env() {
  if PY="$(pick_python)"; then
    echo "$PY"
    return 0
  fi
  echo "[ThinkCompass] Bootstrapping isolated virtualenv at $VENV_DIR ..." >&2
  python3 -m venv "$VENV_DIR" >&2
  "$VENV_DIR/bin/pip" install --quiet --upgrade pip >&2
  "$VENV_DIR/bin/pip" install --quiet -e "$REPO_DIR" >&2
  echo "$VENV_DIR/bin/python3"
}

usage() {
  cat <<'EOF'
ThinkCompass One-Click Launcher

Usage:
  bash scripts/run.sh setup
  bash scripts/run.sh score <model.jsonl> [--label NAME] [--pack PATH] [--out DIR] [--top N] [--json]
  bash scripts/run.sh audit <model.jsonl> [--fail-on-summary] [--json]
  bash scripts/run.sh compare <model_a.jsonl> <model_b.jsonl> [--label-a A] [--label-b B]
  bash scripts/run.sh analyze <config.json> [--out DIR] [--no-neural] [--enable-bge]
  bash scripts/run.sh export-pack <config.json> [--out PATH]
  bash scripts/run.sh demo [--out DIR]
  bash scripts/run.sh serve [DIR=docs] [PORT=8765]
  bash scripts/run.sh test
EOF
}

CMD="${1:-help}"
shift || true

case "$CMD" in
  help|-h|--help)
    usage
    ;;
  setup)
    if [[ ! -x "$VENV_DIR/bin/python3" ]]; then
      python3 -m venv "$VENV_DIR"
    fi
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" install -e "$REPO_DIR[dev]"
    echo "[ThinkCompass] Setup complete! Python: $VENV_DIR/bin/python3"
    ;;
  score)
    PY="$(ensure_env)"
    if [[ $# -lt 1 ]]; then
      echo "Error: missing <model.jsonl>" >&2; usage; exit 2
    fi
    INPUT="$1"; shift
    HAS_PACK=0
    for arg in "$@"; do
      if [[ "$arg" == "--pack" || "$arg" == --pack=* ]]; then HAS_PACK=1; fi
    done
    if [[ "$HAS_PACK" -eq 0 ]]; then
      PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m think_compass.cli score "$INPUT" --pack "$REPO_DIR/src/think_compass/anchors/reference_pack.json" "$@"
    else
      PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m think_compass.cli score "$INPUT" "$@"
    fi
    ;;
  audit)
    PY="$(ensure_env)"
    PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m think_compass.cli audit "$@"
    ;;
  compare)
    PY="$(ensure_env)"
    PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m think_compass.cli compare "$@"
    ;;
  analyze)
    PY="$(ensure_env)"
    if [[ $# -lt 1 ]]; then
      echo "Error: missing <config.json>" >&2; usage; exit 2
    fi
    CFG="$1"; shift
    PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m think_compass.cli analyze --config "$CFG" "$@"
    ;;
  export-pack)
    PY="$(ensure_env)"
    if [[ $# -lt 1 ]]; then
      echo "Error: missing <config.json>" >&2; usage; exit 2
    fi
    CFG="$1"; shift
    PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m think_compass.cli export-pack --config "$CFG" "$@"
    ;;
  demo)
    PY="$(ensure_env)"
    PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m think_compass.cli demo "$@"
    ;;
  serve)
    SERVE_DIR="${1:-$REPO_DIR/docs}"
    PORT="${2:-8765}"
    echo "[ThinkCompass] Serving $SERVE_DIR at http://127.0.0.1:$PORT/ (Ctrl+C to stop)"
    exec python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$SERVE_DIR"
    ;;
  test)
    PY="$(ensure_env)"
    if ! "$PY" -c "import pytest" >/dev/null 2>&1; then
      if [[ ! -x "$VENV_DIR/bin/python3" ]]; then
        python3 -m venv "$VENV_DIR" >&2
      fi
      "$VENV_DIR/bin/pip" install --quiet -e "$REPO_DIR[dev]" >&2
      PY="$VENV_DIR/bin/python3"
    fi
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m pytest -W error -o cache_dir=/tmp/think_compass_pytest_cache -q "$REPO_DIR/tests"
    PYTHONDONTWRITEBYTECODE=1 "$PY" "$REPO_DIR/scripts/check_sanitization.py"
    ;;
  *)
    echo "Unknown command: $CMD" >&2
    usage
    exit 2
    ;;
esac
