"""Print container runtime environment variables as shell exports."""

from __future__ import annotations

import shlex
from pathlib import Path

from container_runtime import configure_container_runtime


def main() -> None:
    workspace_root = Path(__file__).resolve().parents[2]
    runtime = configure_container_runtime(workspace_root)

    for key in [
        "YOLO_CONFIG_DIR",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "CLAUDE_CODE_CERT_STORE",
    ]:
        value = runtime.get(key, "")
        if value:
            print(f"export {key}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
