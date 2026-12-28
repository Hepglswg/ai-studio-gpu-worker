"""Spec-compliant age-encryption.org/v1 (X25519) + Ed25519 receipt signing & password/TOTP crypto.

Interoperates byte-for-byte with official `age` CLI (https://c2sp.org/age) and `age-encryption` JS/TS library.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import struct
import time
from typing import Iterable, Tuple

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

AGE_HEADER_LINE = b"age-encryption.org/v1\n"
AGE_X25519_INFO = b"age-encryption.org/v1/X25519"
STREAM_CHUNK_SIZE = 64 * 1024

# --- BIP-173 Bech32 (checksum constant 1) for age1... / AGE-SECRET-KEY-1... ---
_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_MAP = {c: i for i, c in enumerate(_BECH32_CHARSET)}


def _bech32_polymod(values: Iterable[int]) -> int:
    gen = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
    chk = 1
    for v in values:
        b = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            if (b >> i) & 1:
                chk ^= gen[i]
    return chk


def _bech32_hrp_expand(hrp: str) -> list[int]:
    return [ord(x) >> 5 for x in hrp] + [0] + [ord(x) & 31 for x in hrp]


def _convertbits(data: Iterable[int], frombits: int, tobits: int, pad: bool = True) -> list[int]:
    acc = 0
    bits = 0
    ret: list[int] = []
    maxv = (1 << tobits) - 1
    max_acc = (1 << (frombits + tobits - 1)) - 1
    for value in data:
        if value < 0 or (value >> frombits):
            raise ValueError("invalid bit conversion input")
        acc = ((acc << frombits) | value) & max_acc
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            ret.append((acc >> bits) & maxv)
    if pad:
        if bits:
            ret.append((acc << (tobits - bits)) & maxv)
    elif bits >= frombits or ((acc << (tobits - bits)) & maxv):
        raise ValueError("invalid padding in bech32 data")
    return ret


def bech32_encode(hrp: str, raw: bytes, uppercase: bool = False) -> str:
    hrp_low = hrp.lower()
    data5 = _convertbits(raw, 8, 5, pad=True)
    values = _bech32_hrp_expand(hrp_low) + data5
    polymod = _bech32_polymod(values + [0, 0, 0, 0, 0, 0]) ^ 1
    checksum = [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]
    out = hrp_low + "1" + "".join(_BECH32_CHARSET[d] for d in data5 + checksum)
    return out.upper() if uppercase else out


def bech32_decode(bech: str) -> Tuple[str, bytes]:
    if bech != bech.lower() and bech != bech.upper():
        raise ValueError("mixed-case bech32 string rejected")
    s = bech.lower()
    pos = s.rfind("1")
    if pos < 1 or pos + 7 > len(s):
        raise ValueError("invalid bech32 separator")
    hrp = s[:pos]
    data_part = s[pos + 1 :]
    try:
        data = [_BECH32_MAP[c] for c in data_part]
    except KeyError as exc:
        raise ValueError("invalid bech32 character") from exc
    if _bech32_polymod(_bech32_hrp_expand(hrp) + data) != 1:
        raise ValueError("bech32 checksum mismatch")
    raw = bytes(_convertbits(data[:-6], 5, 8, pad=False))
    return hrp, raw


def _b64_raw_encode(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii").rstrip("=")


def _b64_raw_decode(s: str) -> bytes:
    if "=" in s or "\r" in s or "\n" in s:
        raise ValueError("age base64 must be unpadded canonical raw")
    rem = len(s) % 4
    if rem == 1:
        raise ValueError("invalid base64 length")
    padded = s + ("=" * ((4 - rem) % 4))
    out = base64.b64decode(padded, validate=True)
    if _b64_raw_encode(out) != s:
        raise ValueError("non-canonical base64 rejected")
    return out


def _hkdf_sha256(ikm: bytes, salt: bytes | None, info: bytes, length: int = 32) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=salt if salt else None,
        info=info,
    ).derive(ikm)


def generate_age_keypair() -> Tuple[str, str]:
    """Return (recipient_pubkey 'age1...', secret_identity 'AGE-SECRET-KEY-1...')."""
    priv = x25519.X25519PrivateKey.generate()
    raw_priv = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    raw_pub = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    recipient = bech32_encode("age", raw_pub, uppercase=False)
    identity = bech32_encode("age-secret-key-", raw_priv, uppercase=True)
    return recipient, identity


def age_pubkey_from_identity(identity: str) -> str:
    hrp, raw_priv = bech32_decode(identity.strip())
    if hrp != "age-secret-key-" or len(raw_priv) != 32:
        raise ValueError("invalid AGE-SECRET-KEY identity")
    priv = x25519.X25519PrivateKey.from_private_bytes(raw_priv)
    raw_pub = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return bech32_encode("age", raw_pub, uppercase=False)


def validate_age_recipient(recipient: str) -> bytes:
    hrp, raw_pub = bech32_decode(recipient.strip())
    if hrp != "age" or len(raw_pub) != 32:
        raise ValueError("invalid age1 recipient key")
    return raw_pub


def age_encrypt(plaintext: bytes, recipients: list[str]) -> bytes:
    """Encrypt bytes to one or more age1... X25519 recipients following C2SP age v1."""
    if not recipients:
        raise ValueError("at least one age recipient required")
    file_key = os.urandom(16)
    stanzas: list[bytes] = []
    for rec in recipients:
        rec_pub_bytes = validate_age_recipient(rec)
        rec_pub = x25519.X25519PublicKey.from_public_bytes(rec_pub_bytes)
        eph_priv = x25519.X25519PrivateKey.generate()
        eph_pub_bytes = eph_priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        shared = eph_priv.exchange(rec_pub)
        if shared == b"\x00" * 32:
            raise ValueError("invalid X25519 low-order point")
        wrap_key = _hkdf_sha256(shared, eph_pub_bytes + rec_pub_bytes, AGE_X25519_INFO, 32)
        wrapped = ChaCha20Poly1305(wrap_key).encrypt(b"\x00" * 12, file_key, b"")
        stanza = (
            f"-> X25519 {_b64_raw_encode(eph_pub_bytes)}\n"
            f"{_b64_raw_encode(wrapped)}\n"
        ).encode("ascii")
        stanzas.append(stanza)

    header_no_mac = AGE_HEADER_LINE + b"".join(stanzas) + b"---"
    mac_key = _hkdf_sha256(file_key, None, b"header", 32)
    header_mac = hmac.new(mac_key, header_no_mac, hashlib.sha256).digest()
    full_header = header_no_mac + b" " + _b64_raw_encode(header_mac).encode("ascii") + b"\n"

    payload_nonce = os.urandom(16)
    payload_key = _hkdf_sha256(file_key, payload_nonce, b"payload", 32)
    aead = ChaCha20Poly1305(payload_key)

    chunks_out = [full_header, payload_nonce]
    if len(plaintext) == 0:
        nonce = (0).to_bytes(11, "big") + b"\x01"
        chunks_out.append(aead.encrypt(nonce, b"", b""))
    else:
        total = len(plaintext)
        counter = 0
        offset = 0
        while offset < total:
            end = min(offset + STREAM_CHUNK_SIZE, total)
            is_final = end == total
            nonce = counter.to_bytes(11, "big") + (b"\x01" if is_final else b"\x00")
            chunks_out.append(aead.encrypt(nonce, plaintext[offset:end], b""))
            offset = end
            counter += 1

    return b"".join(chunks_out)


def age_decrypt(ciphertext: bytes, identity: str) -> bytes:
    """Decrypt C2SP age v1 ciphertext using an AGE-SECRET-KEY-1... identity."""
    hrp, raw_priv = bech32_decode(identity.strip())
    if hrp != "age-secret-key-" or len(raw_priv) != 32:
        raise ValueError("invalid AGE-SECRET-KEY identity")
    priv = x25519.X25519PrivateKey.from_private_bytes(raw_priv)
    my_pub_bytes = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )

    if not ciphertext.startswith(AGE_HEADER_LINE):
        raise ValueError("missing age-encryption.org/v1 header")

    marker = b"\n--- "
    pos = ciphertext.find(marker)
    if pos == -1:
        raise ValueError("malformed age header footer")
    line_end = ciphertext.find(b"\n", pos + 1)
    if line_end == -1:
        raise ValueError("missing newline after age header MAC")

    header_no_mac = ciphertext[: pos + 4]  # includes "\n---"
    mac_b64 = ciphertext[pos + 5 : line_end].decode("ascii")
    expected_mac = _b64_raw_decode(mac_b64)
    if len(expected_mac) != 32:
        raise ValueError("invalid header MAC length")

    header_lines = ciphertext[len(AGE_HEADER_LINE) : pos].decode("ascii").split("\n")
    stanzas: list[Tuple[list[str], bytes]] = []
    idx = 0
    while idx < len(header_lines):
        line = header_lines[idx]
        if not line.startswith("-> "):
            raise ValueError("expected age stanza '-> '")
        args = line[3:].split(" ")
        idx += 1
        body_parts: list[str] = []
        while idx < len(header_lines):
            bline = header_lines[idx]
            idx += 1
            body_parts.append(bline)
            if len(bline) < 64:
                break
        stanzas.append((args, _b64_raw_decode("".join(body_parts))))

    file_key: bytes | None = None
    for args, body in stanzas:
        if len(args) == 2 and args[0] == "X25519" and len(body) == 32:
            eph_pub_bytes = _b64_raw_decode(args[1])
            if len(eph_pub_bytes) != 32:
                continue
            shared = priv.exchange(x25519.X25519PublicKey.from_public_bytes(eph_pub_bytes))
            if shared == b"\x00" * 32:
                continue
            wrap_key = _hkdf_sha256(shared, eph_pub_bytes + my_pub_bytes, AGE_X25519_INFO, 32)
            try:
                candidate = ChaCha20Poly1305(wrap_key).decrypt(b"\x00" * 12, body, b"")
                if len(candidate) == 16:
                    file_key = candidate
                    break
            except Exception:
                continue

    if file_key is None:
        raise ValueError("no matching X25519 recipient for supplied identity")

    mac_key = _hkdf_sha256(file_key, None, b"header", 32)
    calc_mac = hmac.new(mac_key, header_no_mac, hashlib.sha256).digest()
    if not hmac.compare_digest(calc_mac, expected_mac):
        raise ValueError("age header MAC verification failed")

    payload = ciphertext[line_end + 1 :]
    if len(payload) < 16 + 16:
        raise ValueError("truncated age STREAM payload")
    payload_nonce = payload[:16]
    stream_bytes = payload[16:]
    payload_key = _hkdf_sha256(file_key, payload_nonce, b"payload", 32)
    aead = ChaCha20Poly1305(payload_key)

    enc_chunk_max = STREAM_CHUNK_SIZE + 16
    out_parts: list[bytes] = []
    offset = 0
    counter = 0
    saw_final = False
    while offset < len(stream_bytes):
        end = min(offset + enc_chunk_max, len(stream_bytes))
        chunk = stream_bytes[offset:end]
        is_last = end == len(stream_bytes)
        nonce = counter.to_bytes(11, "big") + (b"\x01" if is_last else b"\x00")
        pt = aead.decrypt(nonce, chunk, b"")
        if is_last:
            if counter > 0 and len(pt) == 0:
                raise ValueError("empty final chunk after non-empty chunks rejected")
            saw_final = True
        else:
            if len(pt) != STREAM_CHUNK_SIZE:
                raise ValueError("non-final STREAM chunk has unexpected size")
        out_parts.append(pt)
        offset = end
        counter += 1

    if not saw_final:
        raise ValueError("missing final STREAM chunk")
    return b"".join(out_parts)


# --- Ed25519 Device Receipt Signing (separated from age decryption key per V1.2 §10.3) ---

def generate_ed25519_keypair() -> Tuple[str, str]:
    """Return (pubkey_hex, privkey_hex)."""
    priv = ed25519.Ed25519PrivateKey.generate()
    priv_raw = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return pub_raw.hex(), priv_raw.hex()


def build_receipt_signing_message(
    device_id: str,
    artifact_id: str,
    revision: int,
    manifest_digest: str,
    cipher_sha256: str,
    size_bytes: int,
    challenge_nonce: str,
) -> bytes:
    canonical = (
        f"AI_STUDIO_V12_RECEIPT|{device_id}|{artifact_id}|{revision}|"
        f"{manifest_digest}|{cipher_sha256}|{size_bytes}|{challenge_nonce}"
    )
    return canonical.encode("utf-8")


def sign_ed25519_receipt(privkey_hex: str, message: bytes) -> str:
    priv = ed25519.Ed25519PrivateKey.from_private_bytes(bytes.fromhex(privkey_hex))
    return priv.sign(message).hex()


def verify_ed25519_receipt(pubkey_hex: str, message: bytes, signature_hex: str) -> bool:
    try:
        pub = ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubkey_hex))
        pub.verify(bytes.fromhex(signature_hex), message)
        return True
    except Exception:
        return False


# --- Single-account Password Hashing & RFC 6238 TOTP ---

def hash_password(password: str, salt_hex: str | None = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return dk.hex(), salt.hex()


def verify_password(password: str, expected_hash_hex: str, salt_hex: str) -> bool:
    actual, _ = hash_password(password, salt_hex)
    return hmac.compare_digest(actual, expected_hash_hex)


def generate_totp_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")


def compute_totp(secret_b32: str, for_time: int | None = None, step: int = 30) -> str:
    t = int(time.time() if for_time is None else for_time) // step
    padded = secret_b32.upper() + "=" * ((8 - len(secret_b32) % 8) % 8)
    key = base64.b32decode(padded, casefold=True)
    digest = hmac.new(key, struct.pack(">Q", t), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = (struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF) % 1_000_000
    return f"{code:06d}"


def verify_totp(secret_b32: str, token: str, now: int | None = None, window: int = 1) -> bool:
    clean = token.strip().replace(" ", "")
    if len(clean) != 6 or not clean.isdigit():
        return False
    ts = int(time.time() if now is None else now)
    return any(hmac.compare_digest(compute_totp(secret_b32, ts + d * 30), clean) for d in range(-window, window + 1))
