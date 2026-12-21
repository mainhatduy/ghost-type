"""Native macOS AVFoundation Desk View camera bridge."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

SWIFT_SOURCE_PATH = Path(__file__).resolve().parent / "native_desk_view.swift"
CACHE_DIR = Path.home() / ".cache" / "ghost-type"
LIST_TIMEOUT_S = 10.0
MAX_FRAME_BYTES = 10 * 1024 * 1024  # 10 MB safety cap
_FRAME_HEADER = struct.Struct(">I")


def _binary_cache_path(source_path: Path = SWIFT_SOURCE_PATH) -> Path:
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()[:16]
    return CACHE_DIR / f"desk_view_capture-{digest}"


def ensure_native_helper_binary(source_path: Path = SWIFT_SOURCE_PATH) -> Path | None:
    """Compile native_desk_view.swift lazily on macOS and return the cached binary path."""
    if sys.platform != "darwin":
        return None
    swiftc = shutil.which("swiftc")
    if swiftc is None:
        return None
    if not source_path.exists():
        raise FileNotFoundError(f"Native Desk View helper source not found: {source_path}")

    binary_path = _binary_cache_path(source_path)
    if binary_path.exists() and os.access(binary_path, os.X_OK):
        return binary_path

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="desk_view_capture-", suffix=".tmp", dir=CACHE_DIR)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        proc = subprocess.run(
            [swiftc, "-O", str(source_path), "-o", str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"Failed to compile native Desk View helper: {detail}")
        tmp_path.chmod(0o755)
        tmp_path.replace(binary_path)
        return binary_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def list_native_desk_view_cameras() -> list[dict[str, str]]:
    """Return discovered native macOS Desk View cameras as [{'id': ..., 'name': ...}]."""
    if sys.platform != "darwin":
        return []
    if shutil.which("swiftc") is None:
        return []

    binary = ensure_native_helper_binary()
    if binary is None:
        return []

    try:
        proc = subprocess.run(
            [str(binary), "--list"],
            capture_output=True,
            text=True,
            timeout=LIST_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Native Desk View camera discovery timed out after {LIST_TIMEOUT_S:.0f}s."
        ) from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"Native Desk View camera discovery failed: {detail}")

    try:
        raw = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from native Desk View helper: {exc}") from exc

    if not isinstance(raw, list):
        return []

    cameras: list[dict[str, str]] = []
    for item in raw:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]:
            name = item.get("name")
            cameras.append(
                {
                    "id": item["id"],
                    "name": name if isinstance(name, str) and name else item["id"],
                }
            )
    return cameras


async def read_length_prefixed_frame(
    reader: asyncio.StreamReader,
    *,
    max_frame_bytes: int = MAX_FRAME_BYTES,
) -> bytes | None:
    """Read one 4-byte big-endian length-prefixed frame from an async stream.

    Returns None on clean EOF at a frame boundary. Raises RuntimeError on invalid
    length, oversized frame, or truncated payload.
    """
    try:
        header = await reader.readexactly(_FRAME_HEADER.size)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise RuntimeError("Truncated frame header from native Desk View stream.") from exc

    (frame_len,) = _FRAME_HEADER.unpack(header)
    if frame_len == 0:
        raise RuntimeError("Received empty frame (length 0) from native Desk View stream.")
    if frame_len > max_frame_bytes:
        raise RuntimeError(
            f"Native Desk View frame size {frame_len} exceeds max {max_frame_bytes} bytes."
        )

    try:
        return await reader.readexactly(frame_len)
    except asyncio.IncompleteReadError as exc:
        raise RuntimeError(
            f"Truncated frame payload from native Desk View stream "
            f"(got {len(exc.partial)} of {frame_len} bytes)."
        ) from exc


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=2.0)
    except TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        await proc.wait()


async def stream_native_camera(
    device_id: str | None = None,
    fps: int = 60,
    quality: float = 0.72,
) -> AsyncIterator[bytes]:
    """Stream JPEG frames from a native macOS Desk View camera as an async generator."""
    if sys.platform != "darwin":
        raise RuntimeError("Native Desk View camera capture is only supported on macOS.")
    binary = await asyncio.to_thread(ensure_native_helper_binary)
    if binary is None:
        raise RuntimeError("swiftc is required to build the native Desk View camera helper.")

    cmd = [str(binary), "--stream", "--fps", str(int(fps)), "--quality", f"{float(quality):.3f}"]
    if device_id:
        cmd.extend(["--device-id", device_id])

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=MAX_FRAME_BYTES,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None

    try:
        while True:
            frame = await read_length_prefixed_frame(proc.stdout)
            if frame is None:
                break
            yield frame

        returncode = await proc.wait()
        if returncode != 0:
            stderr_text = (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
            detail = stderr_text or f"native helper exited with code {returncode}"
            raise RuntimeError(f"Native Desk View camera error: {detail}")
    finally:
        await _terminate_process(proc)
