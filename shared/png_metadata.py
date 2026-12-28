"""Lossless PNG chunk processor for AI Studio V1.2:
1. Master Archive PNG: Losslessly injects ComfyUI `prompt` & `workflow` tEXt chunks after IHDR without re-encoding pixels.
2. Clean Share Copy & Cloud GPU Sanitizer: Strips all tEXt, zTXt, iTXt, eXIf, tIME chunks and verifies pixel identity.
3. Metadata Reader: Safely parses PNG tEXt/iTXt/zTXt and A1111 parameters with size & depth limits (V1.2 §5.2).
"""
from __future__ import annotations

import hashlib
import io
import json
import struct
import zlib
from typing import Any, Dict, List, Tuple

from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
METADATA_CHUNK_TYPES = {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"}
MAX_PNG_BYTES = 80 * 1024 * 1024
MAX_TEXT_CHUNK_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 64_000_000


def parse_png_chunks(png_bytes: bytes) -> List[Tuple[bytes, bytes]]:
    if len(png_bytes) > MAX_PNG_BYTES:
        raise ValueError("PNG exceeds safety size limit")
    if not png_bytes.startswith(PNG_SIGNATURE):
        raise ValueError("invalid PNG signature")
    chunks: List[Tuple[bytes, bytes]] = []
    offset = 8
    total = len(png_bytes)
    while offset < total:
        if offset + 8 > total:
            raise ValueError("truncated PNG chunk header")
        length, ctype = struct.unpack(">I4s", png_bytes[offset : offset + 8])
        offset += 8
        if offset + length + 4 > total:
            raise ValueError(f"truncated PNG chunk {ctype!r}")
        data = png_bytes[offset : offset + length]
        offset += length
        (expected_crc,) = struct.unpack(">I", png_bytes[offset : offset + 4])
        offset += 4
        actual_crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"PNG chunk CRC mismatch in {ctype!r}")
        chunks.append((ctype, data))
        if ctype == b"IEND":
            break
    if not chunks or chunks[0][0] != b"IHDR" or chunks[-1][0] != b"IEND":
        raise ValueError("PNG missing IHDR or IEND")
    return chunks


def encode_png_chunks(chunks: List[Tuple[bytes, bytes]]) -> bytes:
    parts = [PNG_SIGNATURE]
    for ctype, data in chunks:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        parts.append(struct.pack(">I4s", len(data), ctype))
        parts.append(data)
        parts.append(struct.pack(">I", crc))
    return b"".join(parts)


def make_text_chunk(keyword: str, text_value: str) -> Tuple[bytes, bytes]:
    kw_bytes = keyword.encode("latin-1")
    if b"\x00" in kw_bytes or not (1 <= len(kw_bytes) <= 79):
        raise ValueError("invalid PNG tEXt keyword")
    val_bytes = text_value.encode("latin-1")
    return b"tEXt", kw_bytes + b"\x00" + val_bytes


def strip_png_metadata(png_bytes: bytes) -> bytes:
    """Remove all metadata chunks without re-encoding IDAT pixel stream."""
    chunks = parse_png_chunks(png_bytes)
    clean_chunks = [(ct, d) for ct, d in chunks if ct not in METADATA_CHUNK_TYPES]
    return encode_png_chunks(clean_chunks)


def inject_comfyui_png_metadata(
    png_bytes: bytes,
    prompt_graph: Dict[str, Any],
    workflow_canvas: Dict[str, Any] | None = None,
) -> bytes:
    """Losslessly inject ComfyUI `prompt` and `workflow` tEXt chunks right after IHDR.

    Uses ensure_ascii=True JSON serialization so tEXt is 100% pure ASCII Latin-1 compatible
    with native ComfyUI, Diffusion Toolkit, Krita AI Diffusion, and SwarmUI.
    """
    chunks = parse_png_chunks(png_bytes)
    base_chunks = [(ct, d) for ct, d in chunks if ct not in METADATA_CHUNK_TYPES]
    injected: List[Tuple[bytes, bytes]] = [base_chunks[0]]  # IHDR first
    prompt_json = json.dumps(prompt_graph, ensure_ascii=True, separators=(",", ":"))
    injected.append(make_text_chunk("prompt", prompt_json))
    if workflow_canvas is not None:
        workflow_json = json.dumps(workflow_canvas, ensure_ascii=True, separators=(",", ":"))
        injected.append(make_text_chunk("workflow", workflow_json))
    injected.extend(base_chunks[1:])
    return encode_png_chunks(injected)


def extract_png_metadata(png_bytes: bytes) -> Dict[str, Any]:
    """Extract ComfyUI `prompt`, `workflow`, or A1111 `parameters` safely."""
    chunks = parse_png_chunks(png_bytes)
    texts: Dict[str, str] = {}
    for ctype, data in chunks:
        if len(data) > MAX_TEXT_CHUNK_BYTES:
            raise ValueError("PNG text metadata chunk exceeds safety limit")
        if ctype == b"tEXt":
            nul = data.find(b"\x00")
            if nul > 0:
                kw = data[:nul].decode("latin-1")
                texts[kw] = data[nul + 1 :].decode("latin-1", errors="replace")
        elif ctype == b"zTXt":
            nul = data.find(b"\x00")
            if nul > 0 and nul + 2 <= len(data) and data[nul + 1] == 0:
                kw = data[:nul].decode("latin-1")
                decomp = zlib.decompressobj().decompress(data[nul + 2 :], MAX_TEXT_CHUNK_BYTES)
                texts[kw] = decomp.decode("latin-1", errors="replace")
        elif ctype == b"iTXt":
            nul = data.find(b"\x00")
            if nul > 0 and nul + 3 <= len(data):
                kw = data[:nul].decode("latin-1")
                comp_flag = data[nul + 1]
                rest = data[nul + 3 :]
                # Skip language tag and translated keyword (2 NULs)
                n1 = rest.find(b"\x00")
                if n1 >= 0:
                    n2 = rest.find(b"\x00", n1 + 1)
                    if n2 >= 0:
                        body = rest[n2 + 1 :]
                        if comp_flag == 1:
                            body = zlib.decompressobj().decompress(body, MAX_TEXT_CHUNK_BYTES)
                        texts[kw] = body.decode("utf-8", errors="replace")

    result: Dict[str, Any] = {"raw_keys": sorted(texts.keys()), "prompt": None, "workflow": None, "parameters": None}
    if "prompt" in texts:
        result["prompt"] = json.loads(texts["prompt"])
    if "workflow" in texts:
        result["workflow"] = json.loads(texts["workflow"])
    if "parameters" in texts:
        result["parameters"] = texts["parameters"]
    return result


def pixel_digest_and_size(image_bytes: bytes) -> Tuple[str, int, int, str]:
    """Decode image, enforce pixel limit, and return (raw_rgba_sha256, width, height, format)."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        w, h = img.size
        if w <= 0 or h <= 0 or (w * h) > MAX_PIXELS:
            raise ValueError(f"invalid image dimensions {w}x{h}")
        fmt = (img.format or "").upper()
        rgba = img.convert("RGBA")
        digest = hashlib.sha256(rgba.tobytes()).hexdigest()
        return digest, w, h, fmt
