#!/usr/bin/env bash
# Copy everything git ignores (models, datasets, caches, runs) to your server, without the venvs.
# Fill in the 3 lines below, then:  bash scripts/sync_ignored.sh --dry-run   (check)   and   bash scripts/sync_ignored.sh   (copy)
# Run it again any time: rsync only sends what changed. Pull back to a new machine by swapping the two paths.
SSH_KEY=~/.ssh/keys/id_rsa           # private key file
DEST=user@10.0.0.1:/srv/lego   # remote folder (created if missing)
PORT=22

cd "$(dirname "$0")/.." || exit 1
LIST=$(mktemp); trap 'rm -f "$LIST"' EXIT
git status --ignored --short | sed -n 's/^!! //p' | grep -Ev '^(\.venv|\.venv-label|graphify-out)/$|__pycache__|\.ipynb_checkpoints|(^|/)\.env|\.pem$|\.key$|id_rsa|secret|token|credential' > "$LIST"   # secrets that happen to be git-ignored must not be uploaded
echo "$(wc -l < "$LIST") ignored entries"
# -r is needed: --files-from switches off the recursion that -a implies, so without it the folders (runs/, dataset/) arrive empty. No sudo: root would use root's ssh settings, not yours.
rsync -avhr --partial --progress --files-from="$LIST" -e "ssh -i $SSH_KEY -p $PORT" "$@" . "$DEST/"
