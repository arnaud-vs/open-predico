#!/usr/bin/env bash
# Stop the lab: the agent loops, their Claude sessions, the check-ins and caffeinate. Then check
# that no frozen file changed in any worktree (lab/launch.sh recorded their hashes).
LAB_HOME="${LAB_HOME:-$HOME/dev/open-predico-lab}"
LEDGER="$LAB_HOME/ledger"
if [ -f "$LEDGER/pids" ]; then
  while read -r pid; do
    pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null
  done < "$LEDGER/pids"
  rm -f "$LEDGER/pids"
fi
# headless sessions started from a lab worktree
for p in $(pgrep -f "claude -p" 2>/dev/null); do
  case "$(lsof -a -p "$p" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')" in
    "$LAB_HOME"/*) kill -TERM "$p" 2>/dev/null ;;
  esac
done
echo "lab stopped $(date -u +%FT%TZ)"
if [ -f "$LEDGER/frozen.sha256" ]; then
  for wt in "$LAB_HOME"/be-d1 "$LAB_HOME"/es-energy "$LAB_HOME"/es-price; do
    [ -d "$wt" ] || continue
    (cd "$wt" && shasum -a 256 -c "$LEDGER/frozen.sha256" --quiet 2>/dev/null) \
      && echo "$(basename "$wt"): frozen files intact" \
      || echo "$(basename "$wt"): FROZEN FILES CHANGED, review before using its results"
  done
fi
