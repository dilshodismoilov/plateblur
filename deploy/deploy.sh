#!/usr/bin/env bash
# Runs on the VPS as the forced command of the GitHub Actions SSH key.
# Moves the checkout to the given commit, updates dependencies when they changed, restarts the bot.
# Everything is inside main() so bash reads the whole file before git replaces it.
set -euo pipefail

main() {
    local app_dir service sha req_hash
    app_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    service=plateblur-bot
    sha="${SSH_ORIGINAL_COMMAND:-${1:-}}"

    if [[ ! "$sha" =~ ^[0-9a-f]{40}$ ]]; then
        echo "usage: deploy.sh <40-character commit sha>" >&2
        exit 2
    fi

    cd "$app_dir"
    git fetch --quiet origin main
    git reset --quiet --hard "$sha"
    echo "checked out $(git log -1 --format='%h %s')"

    req_hash="$(sha256sum bot/requirements.txt | cut -d' ' -f1)"
    if [[ ! -x .venv/bin/python || "$(cat .venv/.requirements-hash 2>/dev/null)" != "$req_hash" ]]; then
        echo "installing dependencies"
        [[ -x .venv/bin/python ]] || ~/.local/bin/uv venv --quiet --python 3.12 .venv
        ~/.local/bin/uv pip install --quiet --python .venv/bin/python \
            --index-strategy unsafe-best-match -r bot/requirements.txt
        echo "$req_hash" > .venv/.requirements-hash
    fi

    sudo systemctl restart "$service"
    sleep 15
    if [[ "$(systemctl show -p ActiveState --value "$service")" != active ||
          "$(systemctl show -p NRestarts --value "$service")" != 0 ]]; then
        echo "$service did not stay up:" >&2
        journalctl -u "$service" -n 30 --no-pager >&2
        exit 1
    fi
    echo "$service is running"
}

main "$@"
