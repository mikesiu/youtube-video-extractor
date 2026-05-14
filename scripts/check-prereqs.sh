#!/usr/bin/env bash
# Optional sanity checks before `honcho start` or local multi-process dev.
# Exits 0 if everything looks OK, 1 if something is missing or unreachable.

set -u

fail=0

have() { command -v "$1" >/dev/null 2>&1; }

echo "== Command-line tools =="
for cmd in ffmpeg deno; do
  if have "$cmd"; then
    echo "  OK  $cmd"
  else
    echo "  MISSING  $cmd (see README system dependencies)"
    fail=1
  fi
done

echo "== Redis (localhost:6379) =="
if have redis-cli; then
  if redis-cli ping 2>/dev/null | grep -q PONG; then
    echo "  OK  redis responds to PING"
  else
    echo "  FAIL  redis-cli could not get PONG — start redis-server or use Docker Compose"
    fail=1
  fi
else
  if timeout 1 bash -c 'echo -n >/dev/tcp/127.0.0.1/6379' 2>/dev/null; then
    echo "  OK  TCP 6379 is open (install redis-cli for a clearer check)"
  else
    echo "  FAIL  nothing listening on 6379 — start redis-server or use Docker Compose"
    fail=1
  fi
fi

echo "== Ollama (http://localhost:11434) =="
if have curl; then
  if curl -sf "http://localhost:11434/api/version" >/dev/null; then
    echo "  OK  Ollama HTTP API reachable"
  else
    echo "  FAIL  Ollama not reachable — run: ollama serve"
    fail=1
  fi
else
  echo "  SKIP  curl not installed; verify Ollama yourself"
fi

if [[ "$fail" -ne 0 ]]; then
  echo ""
  echo "Fix the items above, then run honcho start (or docker compose up)."
  exit 1
fi

echo ""
echo "Prerequisites look good for API + worker + frontend (Honcho path)."
