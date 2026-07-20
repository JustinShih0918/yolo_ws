# syntax=docker/dockerfile:1.7
# Base Image: https://hub.docker.com/_/ubuntu/tags?name=22.04
FROM ubuntu:22.04 AS amd64
# Base Image: https://hub.docker.com/_/ubuntu/tags?name=22.04
FROM ubuntu:22.04 AS arm64

# Use docker automatic platform args to select the base image.
# It may be `arm64` or `amd64` depending on the platform.
# Ref: https://docs.docker.com/reference/dockerfile/#automatic-platform-args-in-the-global-scope
FROM $TARGETARCH
ARG TARGETARCH

# Keep downloaded packages for caching purposes
# Ref: https://github.com/moby/buildkit/blob/master/frontend/dockerfile/docs/reference.md#example-cache-apt-packages
RUN rm -f /etc/apt/apt.conf.d/docker-clean; echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep-cache

# Upgrade packages
# Ref: https://pythonspeed.com/articles/security-updates-in-docker/
# Ref: https://github.com/moby/buildkit/blob/master/frontend/dockerfile/docs/reference.md#example-cache-apt-packages
# Ref: https://github.com/moby/buildkit/issues/1673#issuecomment-1264502398
# Ref: https://github.com/moby/buildkit/issues/1673#issuecomment-1987107404
RUN --mount=type=cache,target=/var/cache/apt,sharing=private \
    apt-get update && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

# Install common tools
RUN --mount=type=cache,target=/var/cache/apt,sharing=private \
    apt-get update && apt-get install -y \
    ca-certificates \
    curl \
    git \
    git-lfs \
    htop \
    iputils-ping \
    jq \
    nano \
    net-tools \
    netcat-openbsd \
    nmap \
    p7zip-full \
    tmux \
    tree \
    unzip \
    vim \
    wget \
    zip \
    && rm -rf /var/lib/apt/lists/*

# Install Python runtime
RUN --mount=type=cache,target=/var/cache/apt,sharing=private \
    apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Arguments for the default user
ARG USERNAME=user
ARG USER_UID=1000

# Install sudo and create a user with sudo privileges
# Ref: https://stackoverflow.com/a/65434659
RUN --mount=type=cache,target=/var/cache/apt,sharing=private \
    apt-get update && apt-get install -y sudo \
    && useradd -m -s /bin/bash -u $USER_UID -G sudo $USERNAME \
    && echo '%sudo ALL=(ALL) NOPASSWD:ALL' >> /etc/sudoers \
    && rm -rf /var/lib/apt/lists/*

USER $USERNAME
ENV HOME=/home/$USERNAME
ENV PATH=/home/$USERNAME/.local/bin:/home/$USERNAME/bin:$PATH

# Create user bin directories specified in `~/.profile`
# Together with .bashrc, this allows invoking executables in the same shell after installing to either location
RUN mkdir /home/$USERNAME/bin
RUN mkdir -p /home/$USERNAME/.local/bin
RUN printf '\n# Load workspace runtime environment when available.\nif [ -f /workspace/scripts/runtime/print_container_shell_env.py ]; then\n    eval "$(/usr/bin/python3 /workspace/scripts/runtime/print_container_shell_env.py 2>/dev/null || true)"\nfi\n' >> /home/$USERNAME/.bashrc
RUN printf '\n# Load workspace runtime environment when available.\nif [ -f /workspace/scripts/runtime/print_container_shell_env.py ]; then\n    eval "$(/usr/bin/python3 /workspace/scripts/runtime/print_container_shell_env.py 2>/dev/null || true)"\nfi\n' >> /home/$USERNAME/.profile

# Create cache directories with correct ownership to avoid permission issues after volume mount
RUN mkdir -p /home/$USERNAME/.cache/pip

# Set TERM to prevent Isaac Lab error during docker build:
#    'ansi+tabs': unknown terminal type.
ENV TERM=xterm-256color

# Install custom tools
RUN --mount=type=cache,target=/var/cache/apt,sharing=private \
    sudo apt-get update && sudo apt-get install -y \
    git-extras \
    && sudo rm -rf /var/lib/apt/lists/*

# Install ultralytics YOLO
ARG ULTRALYTICS=""
ARG PYTORCH_INDEX_URL=""
COPY --chown=$USERNAME:$USERNAME \
     modules/install_ultralytics.sh /tmp/install_ultralytics.sh
RUN --mount=type=cache,target=/var/cache/apt,sharing=private \
    sed -i 's/\r$//' /tmp/install_ultralytics.sh \
    && bash /tmp/install_ultralytics.sh \
    && rm /tmp/install_ultralytics.sh

# Claude Code CLI configuration (installed last since the installation is fast)
ARG CLAUDE_CODE=""
COPY --chown=$USERNAME:$USERNAME \
     modules/install_claude_code.sh /tmp/install_claude_code.sh
RUN --mount=type=cache,target=/var/cache/apt,sharing=private \
    sed -i 's/\r$//' /tmp/install_claude_code.sh \
    && bash /tmp/install_claude_code.sh \
    && rm /tmp/install_claude_code.sh

# Codex CLI configuration
ARG CODEX=""
COPY --chown=$USERNAME:$USERNAME \
     modules/install_codex.sh /tmp/install_codex.sh
RUN --mount=type=cache,target=/var/cache/apt,sharing=private \
    sed -i 's/\r$//' /tmp/install_codex.sh \
    && bash /tmp/install_codex.sh \
    && rm /tmp/install_codex.sh
# TODO: Install more optional development tools here
WORKDIR /workspace
ENTRYPOINT []
CMD ["/bin/bash"]
