"""
Lightweight Pure-Python RTSP Pre-Flight Prober.

Verifies RTSP camera / NVR channel availability BEFORE allocating GStreamer
pipelines or Axelera Metis AIPU cores:
- Sends TCP + RTSP DESCRIBE (with RFC 2617 MD5 Digest and Basic auth support).
- Staggers probes to the same host:port (e.g. multi-channel Dahua/Hikvision NVRs)
  to prevent NVR RTSP daemon connection storms and 503/drop errors.
- Returns exact RTSP status codes (200 OK, 401 Unauthorized, 404 Not Found,
  503 Service Unavailable, TCP timeout/reset) for clear diagnostics.
"""

from __future__ import annotations

import base64
import hashlib
import re
import socket
import time
import urllib.parse
from typing import Dict, List, Optional, Tuple


def strip_tile_prefix(source: str) -> str:
    """Strips Voyager 'tile[...]:' prefix if present."""
    if source.startswith("tile[") and "]:" in source:
        return source.split("]:", 1)[1]
    return source


def is_rtsp_source(source: str) -> bool:
    """Returns True if the source string represents an RTSP/RTSPS URL."""
    clean = strip_tile_prefix(source).strip().lower()
    return clean.startswith("rtsp://") or clean.startswith("rtsps://")


def rtsp_host_port(source: str) -> Optional[Tuple[str, int]]:
    """Extracts (host, port) for an RTSP URL, or None for non-RTSP sources."""
    if not is_rtsp_source(source):
        return None
    clean = strip_tile_prefix(source).strip()
    try:
        parsed = urllib.parse.urlsplit(clean)
        if not parsed.hostname:
            return None
        return (parsed.hostname.lower(), int(parsed.port or 554))
    except Exception:
        return None


def mask_rtsp_url(source: str) -> str:
    """Masks embedded credentials in an RTSP URL for safe logging."""
    return re.sub(r"://[^@/]+@", "://***@", source)


def _recv_rtsp_headers(sock: socket.socket) -> str:
    """Reads bytes from an RTSP socket until the header terminator (CRLF CRLF)."""
    chunks: List[bytes] = []
    total = 0
    max_bytes = 16384
    while total < max_bytes:
        data = sock.recv(4096)
        if not data:
            break
        chunks.append(data)
        total += len(data)
        buf = b"".join(chunks)
        if b"\r\n\r\n" in buf:
            return buf.split(b"\r\n\r\n", 1)[0].decode("latin-1", errors="replace")
    return b"".join(chunks).decode("latin-1", errors="replace")


def _parse_status_line(headers: str) -> Tuple[int, str]:
    """Parses 'RTSP/1.0 200 OK' -> (200, 'OK'). Returns (0, '') on failure."""
    if not headers:
        return 0, ""
    first_line = headers.splitlines()[0].strip()
    m = re.match(r"^RTSP/\d+\.\d+\s+(\d{3})\s*(.*)$", first_line, re.IGNORECASE)
    if not m:
        return 0, first_line[:80]
    return int(m.group(1)), m.group(2).strip()


def _build_auth_header(
    headers: str,
    method: str,
    uri: str,
    username: str,
    password: str,
) -> Optional[str]:
    """Constructs an RFC 2617 Digest or Basic Authorization header from WWW-Authenticate."""
    www_auth_lines = [
        line.split(":", 1)[1].strip()
        for line in headers.splitlines()[1:]
        if line.lower().startswith("www-authenticate:")
    ]
    if not www_auth_lines:
        return None

    # Prefer Digest over Basic (required by Dahua / Hikvision NVRs)
    digest_line = next((h for h in www_auth_lines if h.lower().startswith("digest ")), None)
    if digest_line:
        params: Dict[str, str] = {}
        for k, v1, v2 in re.findall(r'(\w+)=(?:"([^"]*)"|([^,\s]+))', digest_line):
            params[k.lower()] = v1 if v1 != "" else v2
        realm = params.get("realm", "")
        nonce = params.get("nonce", "")
        opaque = params.get("opaque")
        qop_raw = params.get("qop", "")
        alg = params.get("algorithm", "MD5").upper()

        hash_fn = hashlib.sha256 if "SHA-256" in alg or "SHA256" in alg else hashlib.md5
        ha1 = hash_fn(f"{username}:{realm}:{password}".encode("utf-8")).hexdigest()
        ha2 = hash_fn(f"{method}:{uri}".encode("utf-8")).hexdigest()

        if "auth" in [q.strip().lower() for q in qop_raw.split(",") if q.strip()]:
            nc = "00000001"
            cnonce = "0a4f113b8c2e19d4"
            resp = hash_fn(f"{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}".encode("utf-8")).hexdigest()
            parts = [
                f'username="{username}"',
                f'realm="{realm}"',
                f'nonce="{nonce}"',
                f'uri="{uri}"',
                f'response="{resp}"',
                'qop=auth',
                f'nc={nc}',
                f'cnonce="{cnonce}"',
            ]
        else:
            resp = hash_fn(f"{ha1}:{nonce}:{ha2}".encode("utf-8")).hexdigest()
            parts = [
                f'username="{username}"',
                f'realm="{realm}"',
                f'nonce="{nonce}"',
                f'uri="{uri}"',
                f'response="{resp}"',
            ]
        if opaque is not None:
            parts.append(f'opaque="{opaque}"')
        return "Digest " + ", ".join(parts)

    basic_line = next((h for h in www_auth_lines if h.lower().startswith("basic")), None)
    if basic_line:
        token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        return f"Basic {token}"

    return None


def probe_rtsp_url(source: str, timeout_s: float = 4.0) -> Tuple[bool, str, float]:
    """Probes an RTSP stream with a lightweight TCP + RTSP DESCRIBE handshake.

    Returns:
        (ok, status_detail, latency_ms)
        Non-RTSP sources (USB, files, synthetic) return (True, "non-rtsp", 0.0).
    """
    if not is_rtsp_source(source):
        return True, "non-rtsp", 0.0

    clean = strip_tile_prefix(source).strip()
    if clean.lower().startswith("rtsps://"):
        # TLS RTSP streams bypass plain-socket probe
        return True, "rtsps-bypass", 0.0

    parsed = urllib.parse.urlsplit(clean)
    host = parsed.hostname
    if not host:
        return False, "invalid RTSP host", 0.0
    port = int(parsed.port or 554)
    username = urllib.parse.unquote(parsed.username or "")
    password = urllib.parse.unquote(parsed.password or "")

    path_q = parsed.path or "/"
    if parsed.query:
        path_q = f"{path_q}?{parsed.query}"
    clean_uri = f"rtsp://{host}:{port}{path_q}"

    t0 = time.monotonic()
    sock: Optional[socket.socket] = None
    try:
        sock = socket.create_connection((host, port), timeout=timeout_s)
        sock.settimeout(timeout_s)

        req1 = (
            f"DESCRIBE {clean_uri} RTSP/1.0\r\n"
            f"CSeq: 1\r\n"
            f"User-Agent: GStreamer/1.20.7\r\n"
            f"Accept: application/sdp\r\n"
            f"\r\n"
        ).encode("utf-8")
        sock.sendall(req1)
        resp1 = _recv_rtsp_headers(sock)
        code, reason = _parse_status_line(resp1)

        if code == 401 and (username or password):
            auth_hdr = _build_auth_header(resp1, "DESCRIBE", clean_uri, username, password)
            if auth_hdr:
                req2 = (
                    f"DESCRIBE {clean_uri} RTSP/1.0\r\n"
                    f"CSeq: 2\r\n"
                    f"User-Agent: GStreamer/1.20.7\r\n"
                    f"Accept: application/sdp\r\n"
                    f"Authorization: {auth_hdr}\r\n"
                    f"\r\n"
                ).encode("utf-8")
                try:
                    sock.sendall(req2)
                    resp2 = _recv_rtsp_headers(sock)
                except OSError:
                    resp2 = ""

                # Some NVRs close the TCP socket after 401; reconnect once with auth header
                if not resp2:
                    try:
                        sock.close()
                    except Exception:
                        pass
                    sock = socket.create_connection((host, port), timeout=timeout_s)
                    sock.settimeout(timeout_s)
                    sock.sendall(req2)
                    resp2 = _recv_rtsp_headers(sock)

                code, reason = _parse_status_line(resp2)

        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)

        if code in (200, 301, 302):
            return True, f"RTSP {code} {reason}".strip(), latency_ms
        if code == 0:
            return False, "empty/closed RTSP response (NVR dropped connection)", latency_ms
        if code == 401:
            return False, "RTSP 401 Unauthorized (check camera/NVR credentials)", latency_ms
        if code == 404:
            return False, "RTSP 404 Not Found (channel offline or invalid stream URL)", latency_ms
        if code in (453, 503):
            return False, f"RTSP {code} {reason} (NVR busy / stream limit)".strip(), latency_ms
        return False, f"RTSP {code} {reason}".strip(), latency_ms

    except socket.timeout:
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return False, f"TCP/RTSP timeout after {timeout_s:.1f}s", latency_ms
    except ConnectionRefusedError:
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return False, f"connection refused on {host}:{port}", latency_ms
    except OSError as e:
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return False, f"network error: {e}", latency_ms
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def probe_rtsp_sources(
    cam_sources: List[Tuple[str, str]],
    timeout_s: float = 4.0,
    same_host_stagger_s: float = 0.35,
    transient_retries: int = 1,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str, str]]]:
    """Probes a list of (cam_id, source_url) sequentially with per-NVR staggering.

    Returns:
        (reachable: [(cam_id, source_url)], unreachable: [(cam_id, source_url, reason)])
    """
    reachable: List[Tuple[str, str]] = []
    unreachable: List[Tuple[str, str, str]] = []
    last_host_probe: Dict[Tuple[str, int], float] = {}

    for cam_id, src in cam_sources:
        hp = rtsp_host_port(src)
        if hp is not None and hp in last_host_probe:
            elapsed = time.monotonic() - last_host_probe[hp]
            if elapsed < same_host_stagger_s:
                time.sleep(same_host_stagger_s - elapsed)

        ok, detail, lat_ms = probe_rtsp_url(src, timeout_s=timeout_s)
        if hp is not None:
            last_host_probe[hp] = time.monotonic()

        # Retry once on transient NVR drop / timeout / 503
        attempts = 0
        while not ok and attempts < transient_retries and not detail.startswith("RTSP 401") and not detail.startswith("RTSP 404"):
            attempts += 1
            time.sleep(max(0.4, same_host_stagger_s))
            ok, detail, lat_ms = probe_rtsp_url(src, timeout_s=timeout_s)
            if hp is not None:
                last_host_probe[hp] = time.monotonic()

        if ok:
            if detail != "non-rtsp":
                print(f"[RTSP PROBE] {cam_id} ({mask_rtsp_url(src)}): OK ({detail}, {lat_ms:.0f}ms)")
            reachable.append((cam_id, src))
        else:
            print(f"[RTSP PROBE] {cam_id} ({mask_rtsp_url(src)}): UNREACHABLE ({detail})")
            unreachable.append((cam_id, src, detail))

    return reachable, unreachable
