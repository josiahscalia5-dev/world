#!/usr/bin/env bash
# Claude Duet checkpoint: commit, secret check, push to the current duet/* branch, and back up outside git.
# Usage: scripts/duet_checkpoint.sh "short message"      (run from the repo root)
# Never pushes main or another agent's branch, never force-pushes, never merges.
set -euo pipefail
msg="${1:-checkpoint}"
branch="$(git rev-parse --abbrev-ref HEAD)"
case "$branch" in duet/*) ;; *) echo "refusing: current branch '$branch' is not a duet/* branch" >&2; exit 2;; esac
backup_dir="${ORBIS_BACKUP_DIR:-/mnt/project-files/orbis-duet}"

git add -A
# block secrets and private material before anything is committed or pushed
if git diff --cached --name-only | grep -E '(^|/)(\.env|.*\.pem|.*\.key|id_rsa.*|credentials.*\.json|secrets?\..*)$|^deliverables/' ; then
  echo "refusing: a credentials-like or private file is staged (listed above)" >&2; git reset -q; exit 3
fi
if git diff --cached -U0 -- . ':!scripts/duet_checkpoint.sh' | grep -E '^\+' | grep -Ei '(sk-[a-z0-9]{20,}|hf_[a-z0-9]{30,}|ghp_[a-z0-9]{30,}|aws_secret|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY|api[_-]?key *[:=] *["'"'"'][^"'"'"' ]{12,})'; then
  echo "refusing: something that looks like a secret is staged (lines above)" >&2; git reset -q; exit 3
fi
if ! git diff --cached --quiet; then
  git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
fi
for i in 1 2 3 4; do git push -q -u origin "$branch" && break || sleep $((2**i)); done
head="$(git rev-parse --short HEAD)"
if [ -d "$(dirname "$backup_dir")" ]; then
  mkdir -p "$backup_dir"
  base="$(git merge-base HEAD origin/claude/practical-tesla-d2761u 2>/dev/null || git rev-list --max-parents=0 HEAD | tail -1)"
  git bundle create "$backup_dir/${branch//\//-}.bundle" "$base..$branch" >/dev/null 2>&1
  git archive --format=tar.gz -o "$backup_dir/${branch//\//-}-source.tar.gz" HEAD
  cp -f ORBIS_HANDOFF.md DUET_CHANGES.md "$backup_dir/" 2>/dev/null || true
  printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$branch" "$head" >> "$backup_dir/CHECKPOINTS.log"
fi
echo "checkpoint $branch $head"
