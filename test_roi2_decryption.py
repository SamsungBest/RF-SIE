import hashlib
import unittest

import numpy as np

from roi2 import (
    AESCTRKeyStream,
    aes_ctr_keystream,
    build_roi_ownership_map,
    diffusion,
    keyderiver,
    permutation,
    ring_feistel_like_mix,
    roi_encryptor,
)
from roi2_decrypt import decrypt_image, ring_feistel_like_unmix


TEST_PASSWORD = "roi-roundtrip-test"


def encrypt_for_test(
    original: np.ndarray,
    rois: list[tuple[int, int, int, int]],
    threshold: int = 32,
) -> tuple[np.ndarray, dict]:
    h, w = original.shape[:2]
    channels = 1 if original.ndim == 2 else original.shape[2]
    image_hash = hashlib.sha256(np.ascontiguousarray(original).tobytes()).digest()
    aes_key, nonces = keyderiver(TEST_PASSWORD, w, h, channels, image_hash)

    cipher = original.copy()
    ownership_map = build_roi_ownership_map(cipher.shape, rois)
    roi_stream = AESCTRKeyStream(aes_key, nonces["roi"])
    roi_encryptor(
        cipher,
        ownership_map,
        roi_stream,
        threshold=threshold,
        max_rounds=3,
    )

    row_random = aes_ctr_keystream(
        aes_key,
        nonces["global_row"],
        max(0, h - 1) * 4,
    )
    col_random = aes_ctr_keystream(
        aes_key,
        nonces["global_col"],
        max(0, w - 1) * 4,
    )
    permutation(cipher, col_random, row_random)
    diffusion(
        cipher,
        aes_ctr_keystream(aes_key, nonces["global_diffusion"], cipher.size),
        0,
        0,
        w,
        h,
    )

    metadata = {
        "format_version": 1,
        "shape": list(original.shape),
        "rois": rois,
        "image_hash_hex": image_hash.hex(),
        "cipher_image_sha256_hex": hashlib.sha256(
            np.ascontiguousarray(cipher).tobytes()
        ).hexdigest(),
        "branch_nonces_hex": {
            name: nonce.hex()
            for name, nonce in nonces.items()
        },
        "roi_recursion_threshold": threshold,
        "min_roi_recursion_depth": 0,
        "roi_ring_max_rounds": 3,
        "roi_keystream_bytes": roi_stream.bytes_read,
    }
    return cipher, metadata


class Roi2DecryptionTests(unittest.TestCase):
    def test_ring_core_roundtrip_for_odd_and_even_lengths(self) -> None:
        key = bytes(range(32))
        nonce = bytes(range(16))

        for length in (0, 1, 2, 3, 7, 16, 17, 31, 32, 33, 257, 1025):
            with self.subTest(length=length):
                source = np.arange(length, dtype=np.uint8) * 37 + 11
                encrypt_stream = AESCTRKeyStream(key, nonce, chunk_size=64)
                cipher = ring_feistel_like_mix(
                    source,
                    encrypt_stream,
                    threshold=16,
                    max_rounds=3,
                )
                decrypt_stream = AESCTRKeyStream(key, nonce, chunk_size=64)
                recovered = ring_feistel_like_unmix(
                    cipher,
                    decrypt_stream,
                    threshold=16,
                    max_rounds=3,
                )

                np.testing.assert_array_equal(recovered, source)
                self.assertEqual(decrypt_stream.bytes_read, encrypt_stream.bytes_read)

    def test_full_pipeline_roundtrip(self) -> None:
        cases = [
            ((17, 19), []),
            ((17, 19), [(2, 3, 12, 15)]),
            ((19, 23, 3), [(0, 0, 23, 19)]),
            ((21, 25, 3), [(1, 2, 18, 17), (10, 8, 24, 20)]),
            ((16, 20, 4), [(0, 0, 20, 16)]),
        ]

        for shape, rois in cases:
            with self.subTest(shape=shape, rois=rois):
                rng = np.random.default_rng(sum(shape) + len(rois))
                original = rng.integers(0, 256, size=shape, dtype=np.uint8)
                cipher, metadata = encrypt_for_test(original, rois)
                recovered = decrypt_image(cipher, TEST_PASSWORD, metadata)
                np.testing.assert_array_equal(recovered, original)

    def test_wrong_password_is_rejected(self) -> None:
        original = np.arange(13 * 17 * 3, dtype=np.uint8).reshape(13, 17, 3)
        cipher, metadata = encrypt_for_test(
            original,
            [(0, 0, 17, 13)],
        )

        with self.assertRaisesRegex(ValueError, "verification failed"):
            decrypt_image(cipher, "wrong-password", metadata)

    def test_modified_cipher_is_rejected_before_decryption(self) -> None:
        original = np.arange(11 * 15, dtype=np.uint8).reshape(11, 15)
        cipher, metadata = encrypt_for_test(original, [(1, 1, 14, 10)])
        cipher[0, 0] ^= np.uint8(1)

        with self.assertRaisesRegex(ValueError, "Cipher image hash mismatch"):
            decrypt_image(cipher, TEST_PASSWORD, metadata)


if __name__ == "__main__":
    unittest.main()
