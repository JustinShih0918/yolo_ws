"""Pluggable image-transfer transports shared by the sender and receiver.

The communication benchmark splits the pin-into-hole pipeline across two
containers: a minimal sender that only pushes raw frame bytes, and the YOLO
receiver that decodes + preprocesses + infers. This module is the wire between
them. It is imported by *both* containers, so it must stay pure-stdlib (no numpy,
no cv2) — the sender image (python:3-alpine) has nothing else installed.

Wire framing (one message, big-endian length prefixes)::

    [u32 header_len][header_json][u32 payload_len][payload_bytes]

Every request carries a JSON header (seq, t_send, fmt, dims, crop center) plus
the image payload; every ACK is a header-only reply (payload_len == 0). A final
request with ``{"done": true}`` tells the server to stop.

Four transports, selected by name:

    shm-file      file handoff over a shared tmpfs volume (the "no-wire" floor)
    unix-socket   AF_UNIX stream socket over a shared volume (kernel IPC, no TCP)
    tcp-bridge    AF_INET stream over a Docker user-defined bridge (veth, shapeable)
    tcp-host      AF_INET stream over host/loopback networking

tcp-bridge and tcp-host share the same AF_INET client/server code; they differ
only in which host/network compose wires up (and whether netem can shape it).
"""

from __future__ import annotations

import glob
import json
import os
import socket
import struct
import time

TCP_TRANSPORTS = ("tcp-bridge", "tcp-host", "tcp")
ALL_TRANSPORTS = ("shm-file", "unix-socket", "tcp-bridge", "tcp-host")

# AF_UNIX exists on the Linux containers we run in, but not on a Windows host;
# guard so importing/using the TCP path stays portable for local testing.
_AF_UNIX = getattr(socket, "AF_UNIX", None)

DEFAULT_PORT = 9099
DEFAULT_UNIX_PATH = "/shm/comm.sock"
DEFAULT_SHM_DIR = "/shm/frames"

_LEN = struct.Struct("!I")
_POLL_INTERVAL_S = 0.0002  # 200 us busy-poll for the file-handoff transport
_READY_MARKER = ".ready"   # receiver writes this AFTER stale-cleanup (shm-file handshake)


# --------------------------------------------------------------------------- #
# Framing
# --------------------------------------------------------------------------- #
def pack_frame(header: dict, payload: bytes = b"") -> bytes:
    """Serialize a header + payload into a single length-prefixed message."""
    header_bytes = json.dumps(header).encode("utf-8")
    return _LEN.pack(len(header_bytes)) + header_bytes + _LEN.pack(len(payload)) + payload


def unpack_frame(buffer: bytes) -> tuple[dict, bytes]:
    """Inverse of :func:`pack_frame` for a complete in-memory buffer (file handoff)."""
    offset = 0
    (header_len,) = _LEN.unpack_from(buffer, offset)
    offset += _LEN.size
    header = json.loads(buffer[offset : offset + header_len])
    offset += header_len
    (payload_len,) = _LEN.unpack_from(buffer, offset)
    offset += _LEN.size
    payload = buffer[offset : offset + payload_len]
    return header, payload


def _recv_exactly(sock: socket.socket, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining > 0:
        chunk = sock.recv(min(65536, remaining))
        if not chunk:
            raise ConnectionError("peer closed the connection mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_frame_sock(sock: socket.socket, header: dict, payload: bytes = b"") -> None:
    sock.sendall(pack_frame(header, payload))


def recv_frame_sock(sock: socket.socket) -> tuple[dict, bytes]:
    (header_len,) = _LEN.unpack(_recv_exactly(sock, _LEN.size))
    header = json.loads(_recv_exactly(sock, header_len))
    (payload_len,) = _LEN.unpack(_recv_exactly(sock, _LEN.size))
    payload = _recv_exactly(sock, payload_len)
    return header, payload


# --------------------------------------------------------------------------- #
# Socket transport (AF_INET for tcp-*, AF_UNIX for unix-socket)
# --------------------------------------------------------------------------- #
class SocketClient:
    def __init__(self, family: int, address):
        self.family = family
        self.address = address
        self.sock: socket.socket | None = None

    def connect(self, retries: int = 120, delay: float = 0.5) -> None:
        last_error: Exception | None = None
        for _ in range(retries):
            try:
                sock = socket.socket(self.family, socket.SOCK_STREAM)
                if self.family == socket.AF_INET:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.connect(self.address)
                self.sock = sock
                return
            except OSError as error:  # server not up yet
                last_error = error
                time.sleep(delay)
        raise ConnectionError(f"could not connect to {self.address}: {last_error}")

    def send_frame(self, header: dict, payload: bytes) -> dict:
        send_frame_sock(self.sock, header, payload)
        ack, _ = recv_frame_sock(self.sock)
        return ack

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class SocketServer:
    def __init__(self, family: int, address):
        self.family = family
        self.address = address

    def serve(self, handler) -> int:
        """Accept one client and process frames until the done sentinel. Returns count."""
        if self.family == _AF_UNIX and os.path.exists(self.address):
            os.unlink(self.address)  # clear a stale socket file

        listener = socket.socket(self.family, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(self.address)
        listener.listen(1)
        print(f"[receiver] listening on {self.address}", flush=True)

        conn, _ = listener.accept()
        if self.family == socket.AF_INET:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        processed = 0
        try:
            while True:
                header, payload = recv_frame_sock(conn)
                if header.get("done"):
                    send_frame_sock(conn, {"seq": header.get("seq", -1), "bye": True})
                    break
                send_frame_sock(conn, handler(header, payload))
                processed += 1
        finally:
            conn.close()
            listener.close()
            if self.family == _AF_UNIX and os.path.exists(self.address):
                os.unlink(self.address)
        return processed


# --------------------------------------------------------------------------- #
# Shared-memory / file-handoff transport (tmpfs volume)
# --------------------------------------------------------------------------- #
# Requests land as ``req_<seq>.msg`` and replies as ``ack_<seq>.msg`` in a shared
# tmpfs directory. Writes are atomic (temp file + os.replace) so a reader never
# sees a partial frame. The sender is synchronous (one outstanding frame), so at
# most one request file exists at a time.
class ShmFileClient:
    def __init__(self, directory: str):
        self.directory = directory

    def connect(self, retries: int = 120, delay: float = 0.5) -> None:
        # Wait for the receiver's readiness marker. Checking mere dir existence is
        # not enough: the dir persists across cells, so we could start writing
        # requests before the new receiver finished its stale-file cleanup and
        # race it. The receiver publishes the marker AFTER cleanup and removes it
        # on exit, so its presence means "cleaned up and safe to send".
        marker = os.path.join(self.directory, _READY_MARKER)
        for _ in range(retries):
            if os.path.exists(marker):
                return
            time.sleep(delay)
        raise ConnectionError(f"receiver never became ready: {marker}")

    def send_frame(self, header: dict, payload: bytes) -> dict:
        seq = header["seq"]
        data = pack_frame(header, payload)
        tmp_path = os.path.join(self.directory, f".req_{seq}.tmp")
        req_path = os.path.join(self.directory, f"req_{seq}.msg")
        with open(tmp_path, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, req_path)

        ack_path = os.path.join(self.directory, f"ack_{seq}.msg")
        while not os.path.exists(ack_path):
            time.sleep(_POLL_INTERVAL_S)
        with open(ack_path, "rb") as handle:
            ack_bytes = handle.read()
        os.remove(ack_path)
        ack, _ = unpack_frame(ack_bytes)
        return ack

    def close(self) -> None:
        pass


class ShmFileServer:
    def __init__(self, directory: str):
        self.directory = directory

    def serve(self, handler) -> int:
        os.makedirs(self.directory, exist_ok=True)
        marker = os.path.join(self.directory, _READY_MARKER)
        # Clear any stale request/ack files from a previous run, THEN publish
        # readiness. The client only starts writing requests after it sees this
        # fresh marker, so our cleanup can never wipe a live request.
        for stale in glob.glob(os.path.join(self.directory, "*.msg")):
            os.remove(stale)
        with open(marker + ".tmp", "wb") as handle:
            handle.write(b"ready")
        os.replace(marker + ".tmp", marker)
        print(f"[receiver] watching {self.directory}", flush=True)

        processed = 0
        try:
            while True:
                requests = sorted(glob.glob(os.path.join(self.directory, "req_*.msg")))
                if not requests:
                    time.sleep(_POLL_INTERVAL_S)
                    continue
                req_path = requests[0]
                with open(req_path, "rb") as handle:
                    header, payload = unpack_frame(handle.read())
                seq = header.get("seq", -1)

                if header.get("done"):
                    self._write_ack(seq, {"seq": seq, "bye": True})
                    os.remove(req_path)
                    break

                ack = handler(header, payload)
                self._write_ack(seq, ack)
                os.remove(req_path)
                processed += 1
        finally:
            # Retract readiness so the next cell's client waits for a fresh marker.
            # Do NOT delete *.msg here: the sender is still polling for the
            # done-sentinel ACK we just wrote, and the next receiver's startup
            # clears stale messages before it republishes the marker anyway.
            try:
                os.remove(marker)
            except OSError:
                pass
        return processed

    def _write_ack(self, seq: int, ack: dict) -> None:
        tmp_path = os.path.join(self.directory, f".ack_{seq}.tmp")
        ack_path = os.path.join(self.directory, f"ack_{seq}.msg")
        with open(tmp_path, "wb") as handle:
            handle.write(pack_frame(ack))
        os.replace(tmp_path, ack_path)


# --------------------------------------------------------------------------- #
# Factories
# --------------------------------------------------------------------------- #
def make_client(transport: str, host: str, port: int, unix_path: str, shm_dir: str):
    if transport in TCP_TRANSPORTS:
        return SocketClient(socket.AF_INET, (host, port))
    if transport == "unix-socket":
        if _AF_UNIX is None:
            raise RuntimeError("unix-socket transport requires AF_UNIX (Linux only)")
        return SocketClient(_AF_UNIX, unix_path)
    if transport == "shm-file":
        return ShmFileClient(shm_dir)
    raise ValueError(f"unknown transport: {transport}")


def make_server(transport: str, port: int, unix_path: str, shm_dir: str):
    if transport in TCP_TRANSPORTS:
        return SocketServer(socket.AF_INET, ("0.0.0.0", port))
    if transport == "unix-socket":
        if _AF_UNIX is None:
            raise RuntimeError("unix-socket transport requires AF_UNIX (Linux only)")
        return SocketServer(_AF_UNIX, unix_path)
    if transport == "shm-file":
        return ShmFileServer(shm_dir)
    raise ValueError(f"unknown transport: {transport}")
