import argparse
import getpass
import hashlib
import json
import os
import time
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np

from roi2 import (
    AESCTRKeyStream,
    MIN_ROI_RECURSION_DEPTH,
    ROI_RECURSION_THRESHOLD,
    ROI_RING_MAX_ROUNDS,
    aes_ctr_keystream,
    build_roi_ownership_map,
    fisher_yates_permutation,
    keyderiver,
    save_image,
)


def ring_feistel_like_unmix(
    block: np.ndarray,
    stream: AESCTRKeyStream,
    threshold: int = ROI_RECURSION_THRESHOLD,
    min_depth: int = MIN_ROI_RECURSION_DEPTH,
    max_rounds: int = ROI_RING_MAX_ROUNDS,
    depth: int = 0,
) -> np.ndarray:
    """Invert roi2.ring_feistel_like_mix with the same AES-CTR stream."""
    block = np.ascontiguousarray(block, dtype=np.uint8)
    n = int(block.size)

    if n == 0:
        return block.copy()

    if n <= 1 or (n <= threshold and depth >= min_depth):
        leaf_key = stream.read_array(n)
        return (
            (block.astype(np.int16) - leaf_key.astype(np.int16)) & 0xFF
        ).astype(np.uint8)

    split = n // 2
    p = split
    q = n - split

    if p == 0 or q == 0:
        leaf_key = stream.read_array(n)
        return (
            (block.astype(np.int16) - leaf_key.astype(np.int16)) & 0xFF
        ).astype(np.uint8)

    direction = stream.read_bit()
    step = 1 + (stream.read_u32() % (p - 1)) if p > 1 else 0
    rounds = 1 + (stream.read_u32() % max(1, int(max_rounds)))

    round_material = []
    for t in range(rounds):
        pos_mul = int(stream.read(1)[0]) | 1
        pos_add = int(stream.read(1)[0])
        g_key = stream.read_array(q).astype(np.uint16)
        rot_key = stream.read_array(q).astype(np.uint16) & np.uint16(7)
        round_material.append((t, pos_mul, pos_add, g_key, rot_key))

    A_key = stream.read_array(p)
    B_key = stream.read_array(q)

    # Encryption swaps B and A before recursively processing both branches.
    left_enc = np.ascontiguousarray(block[:q], dtype=np.uint8)
    right_enc = np.ascontiguousarray(block[q:], dtype=np.uint8)
    B = ring_feistel_like_unmix(
        left_enc,
        stream,
        threshold,
        min_depth,
        max_rounds,
        depth + 1,
    )
    A = ring_feistel_like_unmix(
        right_enc,
        stream,
        threshold,
        min_depth,
        max_rounds,
        depth + 1,
    )

    A = ((A.astype(np.int16) - A_key.astype(np.int16)) & 0xFF).astype(
        np.uint8
    )
    B = ((B.astype(np.int16) - B_key.astype(np.int16)) & 0xFF).astype(
        np.uint8
    )

    rotation_amount = (step * rounds) % p if p > 1 else 0
    if rotation_amount:
        if direction == 0:
            A = np.concatenate(
                (A[rotation_amount:], A[:rotation_amount])
            ).astype(np.uint8, copy=False)
        else:
            A = np.concatenate(
                (A[-rotation_amount:], A[:-rotation_amount])
            ).astype(np.uint8, copy=False)

    original_A = A
    b_positions = np.arange(q, dtype=np.uint16) & np.uint16(0xFF)
    for t, pos_mul, pos_add, g_key, rot_key in reversed(round_material):
        round_rotation = (step * (t + 1)) % p if p > 1 else 0
        if p > 1 and step != 0:
            if direction == 0:
                P_t = int(original_A[(p - 1 - round_rotation) % p])
            else:
                P_t = int(original_A[round_rotation % p])
        else:
            P_t = int(original_A[0])

        pos_term = (
            b_positions * np.uint16(pos_mul) + np.uint16(pos_add + t)
        ) & np.uint16(0xFF)
        G = (g_key + pos_term + np.uint16(P_t)) & np.uint16(0xFF)

        B_u16 = B.astype(np.uint16)
        B_unrotated = (
            (B_u16 >> rot_key)
            | (B_u16 << ((8 - rot_key) & np.uint16(7)))
        ) & np.uint16(0xFF)
        B = (
            (B_unrotated.astype(np.int16) - G.astype(np.int16)) & 0xFF
        ).astype(np.uint8)

    return np.concatenate((original_A, B)).astype(np.uint8, copy=False)


def roi_decryptor(
    image: np.ndarray,
    ownership_map: np.ndarray,
    roi_stream: AESCTRKeyStream,
    threshold: int = ROI_RECURSION_THRESHOLD,
    min_depth: int = MIN_ROI_RECURSION_DEPTH,
    max_rounds: int = ROI_RING_MAX_ROUNDS,
) -> np.ndarray:
    rows, cols = np.nonzero(ownership_map >= 0)
    if rows.size == 0:
        return image

    roi_vector = np.ascontiguousarray(image[rows, cols])
    roi_bytes = np.ascontiguousarray(roi_vector.reshape(-1), dtype=np.uint8)
    decrypted_bytes = ring_feistel_like_unmix(
        roi_bytes,
        roi_stream,
        threshold=threshold,
        min_depth=min_depth,
        max_rounds=max_rounds,
    )
    image[rows, cols] = decrypted_bytes.reshape(roi_vector.shape)
    return image


def inverse_diffusion(
    image: np.ndarray,
    keystream: bytes,
) -> np.ndarray:
    """AES-CTR XOR diffusion is its own inverse."""
    key_arr = np.frombuffer(keystream, dtype=np.uint8).reshape(image.shape)
    image[...] = np.bitwise_xor(image, key_arr)
    return image


def inverse_permutation(
    image: np.ndarray,
    col_keystream: bytes,
    row_keystream: bytes,
) -> np.ndarray:
    h, w = image.shape[:2]
    row_perm = fisher_yates_permutation(h, row_keystream)
    col_perm = fisher_yates_permutation(w, col_keystream)

    inverse_row = np.empty_like(row_perm)
    inverse_row[row_perm] = np.arange(h, dtype=row_perm.dtype)
    inverse_col = np.empty_like(col_perm)
    inverse_col[col_perm] = np.arange(w, dtype=col_perm.dtype)

    tmp = np.take(image, inverse_col, axis=1)
    image[...] = np.take(tmp, inverse_row, axis=0)
    return image


def decrypt_image(
    cipher_image: np.ndarray,
    masterkey: str,
    metadata: dict,
    verify_hash: bool = True,
) -> np.ndarray:
    """Run the complete inverse pipeline using roi2.py sidecar metadata."""
    format_version = int(metadata.get("format_version", 1))
    if format_version != 1:
        raise ValueError(f"Unsupported metadata format version: {format_version}")

    if cipher_image is None:
        raise ValueError("Cipher image is empty")
    if cipher_image.dtype != np.uint8:
        raise ValueError(
            f"Cipher image dtype must be uint8, got {cipher_image.dtype}"
        )

    shape_data = metadata.get("shape")
    if not isinstance(shape_data, list) or len(shape_data) not in (2, 3):
        raise ValueError("Metadata field 'shape' must contain 2 or 3 dimensions")
    expected_shape = tuple(int(value) for value in shape_data)
    if tuple(cipher_image.shape) != expected_shape:
        raise ValueError(
            f"Cipher image shape {tuple(cipher_image.shape)} "
            f"does not match metadata {expected_shape}"
        )

    cipher_hash = hashlib.sha256(
        np.ascontiguousarray(cipher_image).tobytes()
    ).hexdigest()
    expected_cipher_hash = metadata.get("cipher_image_sha256_hex")
    if expected_cipher_hash and cipher_hash != expected_cipher_hash:
        raise ValueError(
            "Cipher image hash mismatch. Use the lossless PNG produced by "
            "encryption; JPEG or a modified cipher image cannot be recovered exactly."
        )

    try:
        image_hash = bytes.fromhex(metadata["image_hash_hex"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Metadata contains an invalid 'image_hash_hex'"
        ) from exc
    if len(image_hash) != hashlib.sha256().digest_size:
        raise ValueError("Metadata 'image_hash_hex' must be a SHA-256 digest")

    h, w = expected_shape[:2]
    channels = 1 if len(expected_shape) == 2 else expected_shape[2]
    aes_key, branch_nonces = keyderiver(
        masterkey,
        w,
        h,
        channels,
        image_hash,
    )

    stored_nonces = metadata.get("branch_nonces_hex")
    if stored_nonces is not None:
        for name, nonce in branch_nonces.items():
            if stored_nonces.get(name) != nonce.hex():
                raise ValueError(
                    f"Metadata nonce mismatch for branch '{name}'"
                )

    threshold = int(
        metadata.get("roi_recursion_threshold", ROI_RECURSION_THRESHOLD)
    )
    min_depth = int(
        metadata.get("min_roi_recursion_depth", MIN_ROI_RECURSION_DEPTH)
    )
    max_rounds = int(
        metadata.get("roi_ring_max_rounds", ROI_RING_MAX_ROUNDS)
    )

    rois = []
    for roi in metadata.get("rois", []):
        if not isinstance(roi, (list, tuple)) or len(roi) != 4:
            raise ValueError(
                "Each metadata ROI must be [x1, y1, x2, y2]"
            )
        rois.append(tuple(int(value) for value in roi))

    image = np.ascontiguousarray(cipher_image.copy())

    # Reverse encryption stage 3: global XOR diffusion.
    global_diffusion_key = aes_ctr_keystream(
        aes_key,
        branch_nonces["global_diffusion"],
        image.size,
    )
    inverse_diffusion(image, global_diffusion_key)

    # Reverse encryption stage 2: row/column Fisher-Yates permutation.
    row_random = aes_ctr_keystream(
        aes_key,
        branch_nonces["global_row"],
        max(0, h - 1) * 4,
    )
    col_random = aes_ctr_keystream(
        aes_key,
        branch_nonces["global_col"],
        max(0, w - 1) * 4,
    )
    inverse_permutation(image, col_random, row_random)

    # Reverse encryption stage 1: recursive ROI Ring-Feistel-like transform.
    ownership_map = build_roi_ownership_map(image.shape, rois)
    if np.any(ownership_map >= 0):
        roi_stream = AESCTRKeyStream(aes_key, branch_nonces["roi"])
        roi_decryptor(
            image,
            ownership_map,
            roi_stream,
            threshold=threshold,
            min_depth=min_depth,
            max_rounds=max_rounds,
        )
        expected_stream_bytes = metadata.get("roi_keystream_bytes")
        if (
            expected_stream_bytes is not None
            and roi_stream.bytes_read != int(expected_stream_bytes)
        ):
            raise ValueError(
                "Decryption verification failed: wrong password or "
                "inconsistent ROI algorithm parameters"
            )

    if verify_hash:
        recovered_hash = hashlib.sha256(
            np.ascontiguousarray(image).tobytes()
        ).hexdigest()
        if recovered_hash != image_hash.hex():
            raise ValueError(
                "Decryption verification failed: wrong password, damaged "
                "cipher image, or incompatible metadata"
            )

    return image


def choose_file(title: str, filetypes: list[tuple[str, str]]) -> str:
    root = tk.Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(title=title, filetypes=filetypes)
    finally:
        root.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decrypt a lossless cipher image produced by roi2.py."
    )
    parser.add_argument("--cipher", help="Cipher PNG path")
    parser.add_argument("--metadata", help="cipher_meta.json path")
    parser.add_argument("--output", help="Recovered image path (PNG recommended)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cipher_path = args.cipher or choose_file(
        "选择由 roi2.py 生成的无损密文图",
        [("PNG/BMP", "*.png *.bmp"), ("所有文件", "*.*")],
    )
    if not cipher_path:
        raise SystemExit("未选择密文图。")

    metadata_path = args.metadata
    if not metadata_path:
        default_metadata = os.path.join(os.path.dirname(cipher_path), "cipher_meta.json")
        if os.path.exists(default_metadata):
            metadata_path = default_metadata
        else:
            metadata_path = choose_file(
                "选择对应的 cipher_meta.json",
                [("JSON", "*.json"), ("所有文件", "*.*")],
            )
    if not metadata_path:
        raise SystemExit("未选择 metadata。")

    output_path = args.output or os.path.join(
        os.path.dirname(cipher_path),
        "5_decrypted.png",
    )
    masterkey = getpass.getpass("Please input your password: ")

    cipher_image = cv2.imread(cipher_path, cv2.IMREAD_UNCHANGED)
    if cipher_image is None:
        raise SystemExit(f"无法读取密文图：{cipher_path}")

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    start = time.perf_counter()
    try:
        recovered = decrypt_image(cipher_image, masterkey, metadata, verify_hash=True)
    except ValueError as exc:
        raise SystemExit(f"解密失败：{exc}") from exc

    save_image(output_path, recovered)
    elapsed = time.perf_counter() - start
    print(f"解密及校验成功：{output_path}")
    print(f"解密耗时：{elapsed * 1000:.3f} ms")


if __name__ == "__main__":
    main()
