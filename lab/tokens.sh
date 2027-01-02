#!/usr/bin/env bash
# Claude token totals per lab agent (from $LAB_HOME/ledger/<agent>-tokens.csv).
exec python3 "$(dirname "$0")/tokens.py" totals
