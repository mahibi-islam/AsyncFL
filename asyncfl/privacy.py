"""Real (not stubbed) implementations of the privacy/energy mechanisms named in the
report's constraints (§1.3):

  - Differential Privacy: clip the flattened update to a max L2 norm, then add
    calibrated Gaussian noise (standard local-DP-SGD style perturbation).
  - Quantization: cast the update to float16 before "transmission" to shrink
    Size(w_new_k), then restore float32 on arrival — a real, measurable compression.
  - Encryption of the (quantized, DP-noised) update before "transmission", with one
    of two schemes (selected by config.encryption_scheme, see make_crypto):
      * CKKS homomorphic encryption (TenSEAL) — used by the ablation's HE rows
        (C4, C5, S1, S5). Measures HE's real ciphertext expansion and crypto time.
      * AES-256-GCM — the lightweight transport-encryption alternative, as FLyer [12]
        uses for gradient exchange; used by the ablation's S2/S3 rows. Authenticated
        confidentiality in transit at negligible overhead, but the server decrypts,
        so it covers transport confidentiality, not the "curious aggregator" threat.
    In both cases aggregation runs on decrypted values; DP is what protects against
    inference from the update itself.
"""
import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

NDArrays = List[np.ndarray]


def clip_and_add_dp_noise(arrays: NDArrays, clip_norm: float = 1.0, noise_multiplier: float = 0.05) -> NDArrays:
    flat = np.concatenate([a.ravel() for a in arrays])
    norm = np.linalg.norm(flat) + 1e-12
    scale = min(1.0, clip_norm / norm)
    sigma = noise_multiplier * clip_norm
    out = []
    for a in arrays:
        clipped = a * scale
        noisy = clipped + np.random.normal(0.0, sigma, size=a.shape).astype(a.dtype)
        out.append(noisy)
    return out


def quantize(arrays: NDArrays) -> NDArrays:
    return [a.astype(np.float16) for a in arrays]


def dequantize(arrays: NDArrays) -> NDArrays:
    return [a.astype(np.float32) for a in arrays]


def payload_bytes(arrays: NDArrays) -> int:
    return int(sum(a.nbytes for a in arrays))


def serialize(arrays: NDArrays) -> bytes:
    """NDArrays -> bytes: a small JSON header (shapes/dtypes) + raw concatenated
    array bytes, so it can be encrypted as one opaque blob and reconstructed exactly."""
    meta = json.dumps({"shapes": [list(a.shape) for a in arrays], "dtypes": [str(a.dtype) for a in arrays]}).encode("utf-8")
    body = b"".join(a.tobytes() for a in arrays)
    return len(meta).to_bytes(4, "big") + meta + body


def deserialize(blob: bytes) -> NDArrays:
    meta_len = int.from_bytes(blob[:4], "big")
    meta = json.loads(blob[4:4 + meta_len].decode("utf-8"))
    body = blob[4 + meta_len:]
    arrays, offset = [], 0
    for shape, dtype in zip(meta["shapes"], meta["dtypes"]):
        dt = np.dtype(dtype)
        n_bytes = int(np.prod(shape)) * dt.itemsize
        arr = np.frombuffer(body[offset:offset + n_bytes], dtype=dt).reshape(shape).copy()
        arrays.append(arr)
        offset += n_bytes
    return arrays


@dataclass
class AESProfile:
    """A shared AES-256 key (in a real deployment, provisioned securely per-client at
    enrollment — out of scope for this simulation, which measures the crypto cost, not
    key management). AES-GCM gives authenticated encryption: tampering with the
    ciphertext in transit is detected on decrypt, not just confidentiality."""

    key: bytes = field(default_factory=lambda: AESGCM.generate_key(bit_length=256))

    def encrypt(self, arrays: NDArrays) -> Tuple[bytes, float]:
        payload = serialize(arrays)
        aesgcm = AESGCM(self.key)
        nonce = os.urandom(12)
        t0 = time.perf_counter()
        ciphertext = aesgcm.encrypt(nonce, payload, None)
        elapsed = time.perf_counter() - t0
        return nonce + ciphertext, elapsed

    def decrypt(self, blob: bytes) -> Tuple[NDArrays, float]:
        aesgcm = AESGCM(self.key)
        nonce, ciphertext = blob[:12], blob[12:]
        t0 = time.perf_counter()
        payload = aesgcm.decrypt(nonce, ciphertext, None)
        elapsed = time.perf_counter() - t0
        return deserialize(payload), elapsed

    def encrypt_decrypt_roundtrip(self, arrays: NDArrays) -> Tuple[NDArrays, int, float]:
        """Encrypts then immediately decrypts (simulating the edge->cloud transmission
        and the server unwrapping it), returning the recovered arrays, the ciphertext
        size in bytes, and the total measured encrypt+decrypt wall time in seconds."""
        blob, enc_s = self.encrypt(arrays)
        recovered, dec_s = self.decrypt(blob)
        return recovered, len(blob), enc_s + dec_s


@dataclass
class CKKSProfile:
    """Real CKKS homomorphic encryption (TenSEAL / Microsoft SEAL) of the flattened update.

    Parameters: poly_modulus_degree=8192 (4096 slots/ciphertext, ~128-bit security),
    coeff_mod_bit_sizes=[60, 40, 40, 60], scale=2^40. The update is flattened to one
    vector and packed into ceil(n / 4096) ciphertexts. Ciphertext size
    is governed by slot count, not input precision, so float16 quantization does NOT
    shrink a CKKS payload — it only adds rounding error before encryption.

    Scope: this measures HE's real client/server cost (encrypt, serialize for the wire,
    deserialize, decrypt) and its real CKKS approximation error on the weights. The
    staleness-weighted mix itself is applied after decryption, as in the AES path —
    homomorphic aggregation is not evaluated here.
    """

    poly_modulus_degree: int = 8192
    context: object = field(init=False, repr=False)

    def __post_init__(self):
        import tenseal as ts

        self._ts = ts
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS, poly_modulus_degree=self.poly_modulus_degree,
            coeff_mod_bit_sizes=[60, 40, 40, 60],
        )
        self.context.global_scale = 2 ** 40

    def encrypt_decrypt_roundtrip(self, arrays: NDArrays) -> Tuple[NDArrays, int, float]:
        ts = self._ts
        shapes = [a.shape for a in arrays]
        dtypes = [a.dtype for a in arrays]
        flat = np.concatenate([a.astype(np.float64).ravel() for a in arrays])
        slots = self.poly_modulus_degree // 2
        t0 = time.perf_counter()
        # One ciphertext per `slots` values (TenSEAL would otherwise split internally
        # and print a warning on every call).
        wire = [ts.ckks_vector(self.context, flat[i:i + slots].tolist()).serialize()
                for i in range(0, len(flat), slots)]
        decrypted = np.concatenate([ts.ckks_vector_from(self.context, c).decrypt() for c in wire])
        elapsed = time.perf_counter() - t0
        out, offset = [], 0
        for shape, dt in zip(shapes, dtypes):
            n = int(np.prod(shape))
            out.append(decrypted[offset:offset + n].reshape(shape).astype(dt))
            offset += n
        return out, sum(len(c) for c in wire), elapsed


def make_crypto(scheme: str):
    """scheme: 'none' | 'aes' | 'ckks'."""
    if scheme == "aes":
        return AESProfile()
    if scheme == "ckks":
        return CKKSProfile()
    if scheme == "none":
        return None
    raise ValueError(f"unknown encryption scheme: {scheme!r}")


def privatize_update(updated: NDArrays, base: NDArrays, config, crypto) -> Tuple[NDArrays, int, float]:
    """Client-side privacy/compression pipeline shared by both engines:
    DP (clip + noise the update delta) -> quantize -> encrypt/transmit/decrypt.
    Returns (weights as the server sees them, wire bytes, crypto wall seconds)."""
    if config.use_dp:
        # Clip & noise the *update delta* (trained weights minus the global weights the
        # client started from), not the absolute weight vector — report §1.4.
        delta = [u - g for u, g in zip(updated, base)]
        noised_delta = clip_and_add_dp_noise(
            delta, clip_norm=config.dp_clip_norm, noise_multiplier=config.dp_noise_multiplier
        )
        updated = [g + d for g, d in zip(base, noised_delta)]
    payload = quantize(updated) if config.use_quantization else updated
    if crypto is None:
        size_bytes, crypto_s = payload_bytes(payload), 0.0
    else:
        payload, size_bytes, crypto_s = crypto.encrypt_decrypt_roundtrip(payload)
    updated = dequantize(payload) if config.use_quantization else payload
    return updated, size_bytes, crypto_s


def transmission_seconds(size_bytes: int, uplink_mbps) -> float:
    """Simulated uplink time for a payload; 0 when no bandwidth model is configured."""
    return 0.0 if not uplink_mbps else size_bytes * 8 / (uplink_mbps * 1e6)
