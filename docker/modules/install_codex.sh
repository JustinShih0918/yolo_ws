#!/bin/bash
set -e

if [ "$CODEX" != "YES" ] && [ "$CODEX" != "yes" ] && [ "$CODEX" != "y" ] && [ "$CODEX" != "Y" ]; then
    echo "Skipping Codex installation (set CODEX to YES/yes/y/Y to enable)"
    exit 0
fi

# Ref: https://developers.openai.com/codex/cli/
# Install Codex CLI
# This script is intended to be run inside the Dockerfile during build.
echo "Installing Codex CLI"
REQUIRED_NODE_MAJOR=20

# Install Node.js (LTS) via NodeSource to ensure modern JS features.
# Ubuntu's default nodejs can be too old for the Codex CLI wrapper.
sudo apt-get update && sudo apt-get install -y \
    ca-certificates \
    curl \
    gnupg \
    && sudo rm -rf /var/lib/apt/lists/*

curl -fsSL https://deb.nodesource.com/setup_24.x | sudo -E bash -
sudo apt-get update && sudo apt-get install -y \
    nodejs \
    && sudo rm -rf /var/lib/apt/lists/*

if ! command -v node >/dev/null 2>&1 && command -v nodejs >/dev/null 2>&1; then
    # Ubuntu's distro package may expose only `nodejs`; normalize it so downstream tools find `node`.
    sudo ln -sf "$(command -v nodejs)" /usr/local/bin/node
fi

if ! command -v npm >/dev/null 2>&1; then
    echo "npm not found after Node.js installation; installing npm explicitly"
    sudo apt-get update && sudo apt-get install -y \
        npm \
        && sudo rm -rf /var/lib/apt/lists/*
fi

NODE_VERSION="$(node --version 2>/dev/null || true)"
NODE_MAJOR="$(printf '%s' "$NODE_VERSION" | sed -E 's/^v([0-9]+).*/\1/')"
if [ -z "$NODE_MAJOR" ] || [ "$NODE_MAJOR" -lt "$REQUIRED_NODE_MAJOR" ]; then
    echo "Detected Node.js version '${NODE_VERSION:-missing}', upgrading to a modern release"
    sudo npm install -g n
    sudo n 24
    hash -r
fi

# Install Codex CLI globally
sudo npm install -g @openai/codex

echo "Codex CLI installed successfully!"
echo "Version information:"
node --version || true
npm --version || true
codex --version || true

echo "Codex installation completed!"
