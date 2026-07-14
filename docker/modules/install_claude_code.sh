#!/bin/bash
set -e

if [ "$CLAUDE_CODE" != "YES" ] && [ "$CLAUDE_CODE" != "yes" ] && [ "$CLAUDE_CODE" != "y" ] && [ "$CLAUDE_CODE" != "Y" ]; then
    echo "Skipping Claude Code installation (set CLAUDE_CODE to YES/yes/y/Y to enable)"
    exit 0
fi

# Ref: https://code.claude.com/docs/en/setup
# Install Claude Code CLI
# This script is intended to be run inside the Dockerfile during build.
echo "Installing Claude Code CLI"

# Claude Code's npm package requires Node.js 22+.
# Install a modern Node.js runtime if it is missing or too old.
sudo apt-get update && sudo apt-get install -y \
    ca-certificates \
    curl \
    gnupg \
    && sudo rm -rf /var/lib/apt/lists/*

if ! command -v node >/dev/null 2>&1; then
    curl -fsSL https://deb.nodesource.com/setup_24.x | sudo -E bash -
    sudo apt-get update && sudo apt-get install -y \
        nodejs \
        && sudo rm -rf /var/lib/apt/lists/*
fi

NODE_VERSION="$(node --version 2>/dev/null || true)"
NODE_MAJOR="$(printf '%s' "$NODE_VERSION" | sed -E 's/^v([0-9]+).*/\1/')"
if [ -z "$NODE_MAJOR" ] || [ "$NODE_MAJOR" -lt 22 ]; then
    echo "Detected Node.js version '${NODE_VERSION:-missing}', upgrading to a modern release"
    sudo npm install -g n
    sudo n 24
    hash -r
fi

# Install Claude Code as the current user so the binary lands in ~/.local/bin,
# which is already on PATH in this image.
npm config set prefix "$HOME/.local"
npm install -g @anthropic-ai/claude-code

echo "Claude Code CLI installed successfully!"
echo "Version information:"
node --version || true
npm --version || true
claude --version || true

echo "Claude Code installation completed!"
