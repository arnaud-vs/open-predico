#!/usr/bin/env bash
# Start the lab: 3 agents (be-d1, es-energy, es-price), each a loop of headless Claude Code
# sessions in its own worktree and branch lab/<agent>, for LAB_HOURS (24). See lab/README.md.
#
#   lab/launch.sh            # from the repo, in your own terminal (it needs your credentials)
#   lab/tokens.sh            # token totals per agent;   lab/stop.sh   # stop everything
#
# Settings (env): LAB_HOME (~/dev/open-predico-lab), LAB_MODEL (claude-opus-5-5), LAB_HOURS (24),
# LAB_MAX_ITER (60 sessions per agent), TOKEN_CAP (tokens per agent, all four kinds; also
# read each iteration from $LAB_HOME/ledger/token_cap, so it can be recalibrated live).
set -euo pipefail
trap '' HUP  # survive a closed terminal; lab/stop.sh ends it

REPO="$(cd "$(dirname "$0")/.." && pwd)"
export LAB_HOME="${LAB_HOME:-$HOME/dev/open-predico-lab}"
MODEL="${LAB_MODEL:-claude-opus-5-5}"
HOURS="${LAB_HOURS:-24}"
MAX_ITER="${LAB_MAX_ITER:-60}"
TOKEN_CAP="${TOKEN_CAP:-150000000}"
AGENTS=(be-d1 es-energy es-price)
LEDGER="$LAB_HOME/ledger"

command -v claude >/dev/null || { echo "claude CLI not found"; exit 1; }
command -v uv >/dev/null || { echo "uv not found"; exit 1; }
[ -f "$LEDGER/pids" ] && { echo "a lab seems to run ($LEDGER/pids); lab/stop.sh first"; exit 1; }

mkdir -p "$LEDGER" "$LAB_HOME/data"
[ -f "$LEDGER/token_cap" ] || echo "$TOKEN_CAP" > "$LEDGER/token_cap"
[ -f "$LAB_HOME/FINDINGS.md" ] || cp "$REPO/lab/FINDINGS.md" "$LAB_HOME/FINDINGS.md"
START="$(date +%s)"
echo "$START" > "$LEDGER/start"
(cd "$REPO" && shasum -a 256 lab/README.md lab/guard.py lab/settings.json lab/launch.sh \
  lab/stop.sh lab/tokens.sh lab/modal_lab.py lab/notify.py lab/log_attempt.py lab/tokens.py lab/plot.py lab/*/BRIEF.md \
  src/openpredico/evaluation/holdout.py src/openpredico/evaluation/metrics.py \
  tests/test_holdout.py) > "$LEDGER/frozen.sha256"

for a in "${AGENTS[@]}"; do
  wt="$LAB_HOME/$a"
  if [ ! -d "$wt" ]; then
    git -C "$REPO" worktree add -q -b "lab/$a" "$wt" main
  fi
  (cd "$wt" && uv sync -q --extra ml)
done

# one Telegram message: setup + preflight; on a failure it reports it and we stop here
if ! (cd "$REPO" && LAB_START="$START" uv run --extra ml python lab/notify.py start \
      --model "$MODEL" --hours "$HOURS"); then
  echo "preflight failed (see Telegram / output above): agents not started"; exit 1
fi

caffeinate -i -t $((HOURS * 3600 + 900)) &
echo $! >> "$LEDGER/pids"

prompt() {  # $1 agent, $2 elapsed hours, $3 final?
  local a="$1" h="$2" usd
  usd="$(cd "$REPO" && python3 -c "
import csv,pathlib;p=pathlib.Path('$LEDGER/$a-costs.csv')
print(round(sum(float(r['cost']) for r in csv.DictReader(p.open())),2) if p.exists() else 0)")"
  local head="You are the open-predico lab agent '$a'. Hour $h of $HOURS; Modal spent \$$usd of \$3.33.
First read, in full: lab/README.md, lab/$a/BRIEF.md, lab/$a/JOURNAL.md, lab/$a/STATUS.md,
\$LAB_HOME/FINDINGS.md ($LAB_HOME/FINDINGS.md), and check replies: python lab/notify.py inbox."
  if [ "$3" = final ]; then
    echo "$head
This is your LAST session: finish what runs, then write lab/$a/REPORT.md as README.md > Final
report says (everything tried, top 3 configs, what to do next), update STATUS.md, commit, stop."
  else
    echo "$head
Then do the next one to three experiments (about 30-60 minutes of work), following README.md:
log every attempt with lab/log_attempt.py, append to JOURNAL.md, update STATUS.md, commit on
your branch, and end your turn. The launcher starts your next session."
  fi
}

tokens_of() {  # cumulative tokens of agent $1
  python3 -c "
import csv,pathlib;p=pathlib.Path('$LEDGER/$1-tokens.csv')
print(sum(int(r['input'])+int(r['output'])+int(r['cache_read'])+int(r['cache_creation']) for r in csv.DictReader(p.open())) if p.exists() else 0)"
}

agent_loop() {
  local a="$1" wt="$LAB_HOME/$1" i=0 final=no
  local log="$wt/lab/$a/session.log"
  while :; do
    local now el cap used
    now="$(date +%s)"; el=$(( (now - START) / 3600 ))
    (( now - START >= HOURS * 3600 )) && break
    (( i >= MAX_ITER )) && { echo "$a: iteration cap" >> "$log"; break; }
    cap="$(cat "$LEDGER/token_cap")"; used="$(tokens_of "$a")"
    if (( used >= cap )); then
      [ "$final" = done ] && { echo "$a: token cap $cap reached" >> "$log"; break; }
      final=yes  # one last session to write the report
    fi
    (( now - START >= (HOURS - 1) * 3600 )) && [ "$final" = no ] && final=yes
    local kind=normal; [ "$final" = yes ] && kind=final
    local out="$LEDGER/$a-last.json"
    # no Predico credentials in the agents' environment: they must never submit (names only, no values)
    (cd "$wt" && env $(env | cut -d= -f1 | grep -i predico | sed 's/^/-u /') LAB_AGENT="$a" LAB_START="$START" OPENPREDICO_LAB=1 \
      LAB_GUARD="$REPO/lab/guard.py" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      nice -n 15 claude -p "$(prompt "$a" "$el" "$kind")" --model "$MODEL" \
        --settings "$REPO/lab/settings.json" --permission-mode bypassPermissions \
        --add-dir "$LAB_HOME" --output-format json < /dev/null > "$out" 2>> "$log") || true
    python3 "$REPO/lab/tokens.py" record "$a" "$out" "$i" "$START" >> "$log" 2>&1 || true
    [ "$kind" = final ] && final=done
    [ "$final" = done ] && break
    i=$((i + 1)); sleep 5
  done
  echo "$a: stopped at $(date -u +%FT%TZ)" >> "$log"
}

checkins() {
  for h in 1 3 6 12 18 24; do
    local at=$((START + h * 3600 - (h == 24 ? 300 : 0)))
    while (( $(date +%s) < at )); do sleep 60; done
    (cd "$REPO" && python3 lab/notify.py checkin --hour "$h") >> "$LEDGER/checkins.log" 2>&1 || true
  done
}

for a in "${AGENTS[@]}"; do
  agent_loop "$a" &
  echo $! >> "$LEDGER/pids"
done
checkins &
echo $! >> "$LEDGER/pids"
( sleep $((HOURS * 3600 + 600)); "$REPO/lab/stop.sh" ) &
echo $! >> "$LEDGER/pids"
echo "lab started $(date -u +%FT%TZ): agents ${AGENTS[*]}, model $MODEL, $HOURS h, cap $(cat "$LEDGER/token_cap") tokens/agent"
echo "logs: $LAB_HOME/<agent>/lab/<agent>/session.log; tokens: lab/tokens.sh; stop: lab/stop.sh"
wait
