#!/usr/bin/env bash
set -euo pipefail

export REPO_URL="${repo_url}"
export APP_DIR="/home/ubuntu/turbo_picker"

sudo -u ubuntu env REPO_URL="$REPO_URL" APP_DIR="$APP_DIR" bash <<'BOOTSTRAP'
set -euo pipefail

sudo apt-get update
sudo apt-get install -y git curl python3.11 python3.11-venv

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [ ! -d "$APP_DIR/.git" ]; then
  git clone "$REPO_URL" "$APP_DIR"
else
  git -C "$APP_DIR" pull --ff-only
fi

cd "$APP_DIR"
/home/ubuntu/.local/bin/uv sync
sudo cp infra/systemd/turbo-meta-picker.service /etc/systemd/system/turbo-meta-picker.service
sudo systemctl daemon-reload
sudo systemctl enable turbo-meta-picker.service
sudo systemctl restart turbo-meta-picker.service
BOOTSTRAP
