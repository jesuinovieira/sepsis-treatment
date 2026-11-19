#!/usr/bin/env bash
# PreToolUse guard: block any tool call that references credentialed MIMIC data.
#
# Reads the hook payload (JSON) from stdin and greps the whole payload, so it
# covers Bash/PowerShell commands, Read/Edit/Write file paths, Glob/Grep
# patterns and agent prompts alike. Fail-closed: settings.json sets
# onFailure=block, so a crash here also blocks the call.
#
# Only the open MIMIC-IV demo (data/demo/) may be touched by an LLM session.
# See CLAUDE.md "Data access rules".

payload="$(cat)"

# Team decision 2026-11-09 (docs/decisions.md): a session may RUN a numbered pipeline
# script on full data and see what it prints (aggregates only). Allowed only as one
# plain command on one line: no pipe, redirect, chaining, substitution or second line.
# Reading the files stays blocked below. jq missing -> no exception (fail closed).
tool="$(printf '%s' "$payload" | jq -r '.tool_name // empty' 2>/dev/null)"
cmd="$(printf '%s' "$payload" | jq -r '.tool_input.command // empty' 2>/dev/null)"
pipeline='^(uv run )?python scripts/(mimic/)?[0-9][0-9]_[a-z0-9_]+\.py( +--[a-z][a-z-]*([= ][A-Za-z0-9_.-]+)?)* *$'
if [ "$tool" = "Bash" ] && [[ "$cmd" != *$'\n'* ]] && printf '%s' "$cmd" | grep -Eq "$pipeline"; then
  exit 0
fi

# Patterns that identify credentialed data (case-insensitive, extended regex).
#   data/full, data\full, data\full   -> the credentialed data tree in this repo
#   MIMIC_FULL                         -> env var naming the cluster path
#   --data full / --data=full          -> pipeline CLI flag selecting full data
#   physionet.org/files/mimiciv|mimic-iv-ed|mimic-iv-note -> credentialed downloads
blocked='data[/\]+full|MIMIC_FULL|--data[= ]+full|physionet\.org/files/(mimiciv|mimic-iv-ed|mimic-iv-note)/'

if printf '%s' "$payload" | sed -E 's#configs[/\\]+data[/\\]+full\.yaml##g' | grep -Eiq "$blocked"; then
  cat <<'JSON'
{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":"Blocked by .claude/hooks/guard_data.sh: this call references credentialed MIMIC-IV data (data/full, MIMIC_FULL, --data full, or a credentialed PhysioNet URL). LLM sessions may only touch the open demo under data/demo/. See CLAUDE.md."}}
JSON
  exit 0
fi

exit 0
