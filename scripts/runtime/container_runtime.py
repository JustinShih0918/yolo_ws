"""Configure writable Ultralytics state and certificate environment variables."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def _existing_system_ca_bundle() -> Path | None:
    candidates = [
        Path("/etc/ssl/certs/ca-certificates.crt"),
        Path("/etc/pki/tls/certs/ca-bundle.crt"),
        Path("/etc/ssl/cert.pem"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def configure_container_runtime(workspace_root: Path) -> dict[str, str]:
    """
    Prepare writable runtime directories and optional custom CA handling for
    containerized training environments.
    """
    workspace_root = workspace_root.resolve()

    ultralytics_config_dir = workspace_root / ".config" / "Ultralytics"
    ultralytics_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ultralytics_config_dir))

    custom_cert_dirs = [
        workspace_root / "docker" / "certs",
        workspace_root / "certs",
    ]
    custom_cert_files = sorted(
        cert_path
        for cert_dir in custom_cert_dirs
        if cert_dir.exists()
        for cert_path in cert_dir.glob("*.crt")
        if cert_path.is_file()
    )

    merged_bundle = workspace_root / ".certs" / "ca-certificates.crt"
    merged_bundle.parent.mkdir(parents=True, exist_ok=True)

    system_bundle = _existing_system_ca_bundle()
    wrote_bundle = False

    if system_bundle and system_bundle.exists():
        shutil.copyfile(system_bundle, merged_bundle)
        wrote_bundle = True

    if custom_cert_files:
        mode = "ab" if wrote_bundle else "wb"
        with merged_bundle.open(mode) as merged_file:
            for cert_path in custom_cert_files:
                cert_bytes = cert_path.read_bytes()
                if wrote_bundle:
                    merged_file.write(b"\n")
                merged_file.write(cert_bytes)
                if not cert_bytes.endswith(b"\n"):
                    merged_file.write(b"\n")
                wrote_bundle = True

    if wrote_bundle:
        bundle_path = str(merged_bundle)
        os.environ["SSL_CERT_FILE"] = bundle_path
        os.environ["REQUESTS_CA_BUNDLE"] = bundle_path
        os.environ["CURL_CA_BUNDLE"] = bundle_path
        os.environ["NODE_EXTRA_CA_CERTS"] = bundle_path
        os.environ.setdefault("CLAUDE_CODE_CERT_STORE", "bundled,system")

    return {
        "YOLO_CONFIG_DIR": os.environ["YOLO_CONFIG_DIR"],
        "SSL_CERT_FILE": os.environ.get("SSL_CERT_FILE", ""),
        "REQUESTS_CA_BUNDLE": os.environ.get("REQUESTS_CA_BUNDLE", ""),
        "CURL_CA_BUNDLE": os.environ.get("CURL_CA_BUNDLE", ""),
        "NODE_EXTRA_CA_CERTS": os.environ.get("NODE_EXTRA_CA_CERTS", ""),
        "CLAUDE_CODE_CERT_STORE": os.environ.get("CLAUDE_CODE_CERT_STORE", ""),
        "CUSTOM_CA_COUNT": str(len(custom_cert_files)),
    }
