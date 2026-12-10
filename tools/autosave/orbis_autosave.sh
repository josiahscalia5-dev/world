#!/usr/bin/env bash
# Orbis autosave and handoff loop. Local only: no network, no credits, no AI calls.
#
# Every ORBIS_AUTOSAVE_INTERVAL seconds (default 300 = 5 minutes) it:
#   1. snapshots the whole working tree (tracked and untracked files; .gitignore is respected) as a commit on the
#      local ref refs/autosave/orbis. It uses a private index file, so the working tree, the real index and every
#      branch stay untouched. Snapshots are never pushed. A pass with no changes adds nothing.
#   2. rebuilds deliverables/handoff/ORBIS_CONTINUE.md (git-ignored) from docs/CHECKPOINT.md plus the live git
#      state, and copies it, with a ready-to-paste prompt for the next session, to %USERPROFILE%\Downloads\ORBIS_HANDOFF\.
#
# Only one loop runs at a time: a second start sees the heartbeat in .git/ and exits.
#   bash tools/autosave/orbis_autosave.sh           # the loop (run it in the background)
#   bash tools/autosave/orbis_autosave.sh --once    # one pass, then exit
# Restore one file from the latest snapshot:   git checkout refs/autosave/orbis -- <path>
# List the snapshots:                          git log --oneline refs/autosave/orbis
# Stop the loop: end the process, or delete .git/orbis-autosave.heartbeat and it stops within one interval.

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1
INTERVAL="${ORBIS_AUTOSAVE_INTERVAL:-300}"
REF="refs/autosave/orbis"
GITDIR="$(git rev-parse --absolute-git-dir)" || exit 1
IDX="$GITDIR/orbis-autosave.index"
BEAT="$GITDIR/orbis-autosave.heartbeat"
OUT="$ROOT/deliverables/handoff"
if [ -n "${USERPROFILE:-}" ] && command -v cygpath >/dev/null 2>&1; then
  COPY="$(cygpath -u "$USERPROFILE")/Downloads/ORBIS_HANDOFF"
else
  COPY="$HOME/Downloads/ORBIS_HANDOFF"
fi
COPY="${ORBIS_HANDOFF_COPY:-$COPY}"
LOG="$OUT/autosave.log"
MAXFILE=$((50 * 1024 * 1024))   # untracked files above 50 MB are left out of snapshots
mkdir -p "$OUT" "$COPY"
export GIT_AUTHOR_NAME="Orbis autosave" GIT_AUTHOR_EMAIL="autosave@localhost"
export GIT_COMMITTER_NAME="Orbis autosave" GIT_COMMITTER_EMAIL="autosave@localhost"

log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >> "$LOG"; }

winpath() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else echo "$1"; fi; }

snapshot() {
  SNAP="failed"
  [ -f "$IDX" ] || GIT_INDEX_FILE="$IDX" git read-tree HEAD || return 1
  local -a skip=()
  local f size
  while IFS= read -r f; do
    [ -f "$f" ] || continue
    size=$(stat -c %s -- "$f" 2>/dev/null || echo 0)
    if [ "$size" -gt "$MAXFILE" ]; then skip+=(":(exclude)$f"); log "left out (over 50 MB): $f"; fi
  done < <(git ls-files --others --exclude-standard)
  GIT_INDEX_FILE="$IDX" git -c core.safecrlf=false add -A -- . "${skip[@]}" 2>>"$LOG" || { log "git add failed"; return 1; }
  local tree prev prevtree="" parent commit
  tree=$(GIT_INDEX_FILE="$IDX" git write-tree) || return 1
  prev=$(git rev-parse -q --verify "$REF^{commit}" 2>/dev/null || true)
  [ -n "$prev" ] && prevtree=$(git rev-parse "$prev^{tree}")
  if [ "$tree" = "$prevtree" ]; then SNAP="unchanged (${prev:0:9})"; return 0; fi
  parent=${prev:-$(git rev-parse HEAD)}
  commit=$(printf 'Autosave %s (branch %s at %s)\n' "$(date '+%Y-%m-%d %H:%M:%S %z')" \
    "$(git rev-parse --abbrev-ref HEAD)" "$(git rev-parse --short HEAD)" | git commit-tree "$tree" -p "$parent") || return 1
  if [ -n "$prev" ]; then git update-ref -m "orbis autosave" "$REF" "$commit" "$prev" || return 1
  else git update-ref -m "orbis autosave" "$REF" "$commit" || return 1; fi
  SNAP="saved ${commit:0:9}"
}

write_handoff() {
  local now utc tmp
  now=$(date '+%Y-%m-%d %H:%M %Z'); utc=$(date -u '+%Y-%m-%d %H:%M UTC')
  tmp="$OUT/.ORBIS_CONTINUE.md.tmp"
  {
    echo "# Orbis: continue here"
    echo
    echo "Rebuilt every $((INTERVAL / 60)) minutes by \`tools/autosave/orbis_autosave.sh\` (local only, no credits)."
    echo "Last rebuilt: $now ($utc). Snapshot: $SNAP."
    echo
    echo "- Project folder: \`$(winpath "$ROOT")\`"
    echo "- GitHub: https://github.com/josiahscalia5-dev/world (public repository)"
    echo "- Branch \`$(git rev-parse --abbrev-ref HEAD)\`, last commit: \`$(git log -1 --format='%h %s')\`"
    echo "- Latest autosave snapshot: \`$REF\` = \`$(git rev-parse -q --short --verify "$REF" 2>/dev/null || echo none)\`"
    echo "  (restore a file: \`git checkout $REF -- <path>\`; list: \`git log --oneline $REF\`)"
    echo
    echo "## Read these first, in order"
    echo
    echo "1. This file, then \`docs/CHECKPOINT.md\` (the working session keeps it current; copied below)."
    echo "2. \`docs/AI_HANDOFF_BRIEF.md\`: the owner's rules (no spending, licenses, honesty) and the architecture."
    echo "3. \`docs/STATUS.md\`: the single source of truth for the engine (decisions, numbers, open work)."
    echo "4. Website work: \`docs/WEBSITE_DESIGN_BRIEF.md\` and \`design/homepage-concepts/round-3/BRIEF.md\`."
    echo
    echo "Keep this loop running while you work: \`bash tools/autosave/orbis_autosave.sh\` in the background."
    echo "It refuses to start a second copy. Do not start, restart or overwrite work without reading the checkpoint."
    echo
    echo "---"
    echo
    if [ -f docs/CHECKPOINT.md ]; then cat docs/CHECKPOINT.md; else echo "(docs/CHECKPOINT.md is missing)"; fi
    echo
    echo "---"
    echo
    echo "## Uncommitted changes right now (\`git status --short\`)"
    echo
    echo '```'
    git -c core.quotepath=off status --short | head -100
    echo '```'
    echo
    echo "## Files changed in the last 3 hours"
    echo
    echo '```'
    find . \( -path ./.git -o -path ./.venv -o -path ./deliverables -o -path ./node_modules -o -name __pycache__ \
      -o -path ./orbis.egg-info -o -path ./.pytest_cache \) -prune -o -type f -mmin -180 -printf '%TY-%Tm-%Td %TH:%TM  %p\n' \
      2>/dev/null | sort -r | head -60
    echo '```'
  } > "$tmp" && mv -f "$tmp" "$OUT/ORBIS_CONTINUE.md"
  cp -f "$OUT/ORBIS_CONTINUE.md" "$COPY/ORBIS_CONTINUE.md" 2>>"$LOG"
  cat > "$COPY/ORBIS_NEXT_SESSION_PROMPT.md" <<EOF
Continue my existing Orbis project exactly where the last Claude Code session stopped.
The project is the local git repository $(winpath "$ROOT") (GitHub: josiahscalia5-dev/world, branch claude/practical-tesla-d2761u).
First read $(winpath "$OUT")\\ORBIS_CONTINUE.md (a copy is in $(winpath "$COPY")), then docs/CHECKPOINT.md,
docs/AI_HANDOFF_BRIEF.md, docs/STATUS.md and, for website work, docs/WEBSITE_DESIGN_BRIEF.md and the round-3 BRIEF.md.
Do not restart the project, overwrite unsaved changes or repeat finished work. Keep the 5-minute autosave running
(bash tools/autosave/orbis_autosave.sh, in the background; it will not start twice) without asking me each time.
Do not spend money or credits without my authorization.
EOF
}

once() {
  snapshot || log "snapshot failed"
  write_handoff || log "handoff failed"
  log "pass: $SNAP"
  if [ "$(wc -l < "$LOG")" -gt 400 ]; then tail -n 200 "$LOG" > "$LOG.tmp" && mv -f "$LOG.tmp" "$LOG"; fi
}

if [ "${1:-}" = "--once" ]; then once; echo "$SNAP"; exit 0; fi

if [ -f "$BEAT" ]; then
  age=$(( $(date +%s) - $(stat -c %Y "$BEAT" 2>/dev/null || echo 0) ))
  if [ "$age" -lt $((INTERVAL + 90)) ]; then
    echo "An Orbis autosave loop is already running (heartbeat ${age}s old). Not starting a second one."
    exit 0
  fi
fi
echo "$$" > "$BEAT"
trap 'rm -f "$BEAT"' EXIT
log "loop started (pid $$, every ${INTERVAL}s)"
echo "Orbis autosave loop started: every ${INTERVAL}s; handoff in $(winpath "$OUT") and $(winpath "$COPY")"
while :; do
  [ -f "$BEAT" ] || { log "heartbeat removed: loop stops"; trap - EXIT; exit 0; }
  touch "$BEAT"
  once
  sleep "$INTERVAL"
done
