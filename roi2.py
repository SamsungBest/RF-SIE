import os
import json
import cv2
import hashlib
import time
import numpy as np
import tkinter as tk
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from ultralytics import YOLO
from tkinter import filedialog


ROI_RECURSION_THRESHOLD = 1024
MIN_ROI_RECURSION_DEPTH = 0
ROI_RING_MAX_ROUNDS = 2


class AESCTRKeyStream:
    """AES-CTR keystream reader with an internal buffer.

    The original implementation called encryptor.update() for every tiny read
    (1 byte / 4 bytes / q bytes). Recursive Feistel-like mixing performs many
    such reads, so buffering avoids thousands of small cryptography calls.
    """

    def __init__(self, key: bytes, nonce: bytes, chunk_size: int = 1 << 20):
        if len(nonce) != 16:
            raise ValueError("AES-CTR nonce must be 16 bytes")
        self._encryptor = Cipher(algorithms.AES(key), modes.CTR(nonce)).encryptor()
        self._chunk_size = int(chunk_size)
        self._buffer = b""
        self._offset = 0
        self.bytes_read = 0

    def _ensure(self, length: int) -> None:
        available = len(self._buffer) - self._offset
        if available >= length:
            return

        remaining = self._buffer[self._offset :] if available > 0 else b""
        need = max(self._chunk_size, length - len(remaining))
        self._buffer = remaining + self._encryptor.update(b"\x00" * need)
        self._offset = 0

    def read(self, length: int) -> bytes:
        if length <= 0:
            return b""
        self._ensure(length)
        start = self._offset
        end = start + length
        self._offset = end
        self.bytes_read += length
        return self._buffer[start:end]

    def read_array(self, length: int) -> np.ndarray:
        return np.frombuffer(self.read(length), dtype=np.uint8)

    def read_u32(self) -> int:
        return int.from_bytes(self.read(4), "little")

    def read_bit(self) -> int:
        return self.read(1)[0] & 1

def build_roi_ownership_map(image_shape: tuple[int, ...], rois: list[tuple[int, int, int, int]]) -> np.ndarray:
    h, w = image_shape[:2]
    ownership = np.full((h, w), -1, dtype=np.int32)
    for roi_id, (x1, y1, x2, y2) in enumerate(rois):
        x1 = max(0, min(int(x1), w))
        x2 = max(0, min(int(x2), w))
        y1 = max(0, min(int(y1), h))
        y2 = max(0, min(int(y2), h))
        if x2 > x1 and y2 > y1:
            area = ownership[y1:y2, x1:x2]
            area[area < 0] = roi_id
    return ownership


def build_roi_mask(image_shape: tuple[int, ...], rois: list[tuple[int, int, int, int]]) -> np.ndarray:
    mask = build_roi_ownership_map(image_shape, rois) >= 0
    return mask


def aes_ctr_keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    return AESCTRKeyStream(key, nonce).read(length)


def fisher_yates_permutation(size: int, random_bytes: bytes) -> np.ndarray:
    perm = np.arange(size, dtype=np.int64)
    if size <= 1:
        return perm

    offset = 0
    for i in range(size - 1, 0, -1):
        rnd = int.from_bytes(random_bytes[offset : offset + 4], "little")
        j = rnd % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
        offset += 4
    return perm




def ring_feistel_like_mix(
    block: np.ndarray,
    stream: AESCTRKeyStream,
    threshold: int = ROI_RECURSION_THRESHOLD,
    min_depth: int = MIN_ROI_RECURSION_DEPTH,
    max_rounds: int = ROI_RING_MAX_ROUNDS,
    depth: int = 0,
) -> np.ndarray:
    """Recursive Ring-Feistel-like synchronous permutation-diffusion core.

    Optimized implementation notes:
    - A is still treated as a circular vector, but rotations are tracked lazily.
      The function only materializes A's final rotation once per recursion node.
    - B is updated round by round with position-dependent ARX diffusion.
    - A and B receive final independent modular-add diffusion, then swap.
    - The two swapped branches are recursively processed.
    """
    block = np.ascontiguousarray(block, dtype=np.uint8)
    n = int(block.size)

    if n == 0:
        return block.copy()

    if n <= 1 or (n <= threshold and depth >= min_depth):
        leaf_key = stream.read_array(n)
        return ((block.astype(np.uint16) + leaf_key.astype(np.uint16)) & 0xFF).astype(np.uint8)

    split = n // 2
    A = np.ascontiguousarray(block[:split], dtype=np.uint8)
    B = np.ascontiguousarray(block[split:], dtype=np.uint8)
    p = int(A.size)
    q = int(B.size)

    if p == 0 or q == 0:
        leaf_key = stream.read_array(n)
        return ((block.astype(np.uint16) + leaf_key.astype(np.uint16)) & 0xFF).astype(np.uint8)

    direction = stream.read_bit()
    step = 1 + (stream.read_u32() % (p - 1)) if p > 1 else 0
    rounds = 1 + (stream.read_u32() % max(1, int(max_rounds)))

    b_positions = np.arange(q, dtype=np.uint16) & np.uint16(0xFF)
    rotation_amount = 0

    for t in range(rounds):
        if p > 1 and step != 0:
            rotation_amount = (rotation_amount + step) % p
            if direction == 0:
                # Right rotation by rotation_amount:
                # rotated[j] = A[(j - rotation_amount) mod p]
                P_t = int(A[(p - 1 - rotation_amount) % p])
            else:
                # Left rotation by rotation_amount:
                # rotated[j] = A[(j + rotation_amount) mod p]
                P_t = int(A[rotation_amount % p])
        else:
            P_t = int(A[0])

        pos_mul = int(stream.read(1)[0]) | 1
        pos_add = int(stream.read(1)[0])
        g_key = stream.read_array(q).astype(np.uint16)
        rot_key = stream.read_array(q).astype(np.uint16) & np.uint16(7)

        pos_term = ((b_positions * np.uint16(pos_mul) + np.uint16(pos_add + t)) & np.uint16(0xFF))
        G = ((g_key + pos_term + np.uint16(P_t)) & np.uint16(0xFF))

        B_added = ((B.astype(np.uint16) + G) & np.uint16(0xFF))
        B = (((B_added << rot_key) | (B_added >> ((8 - rot_key) & 7))) & np.uint16(0xFF)).astype(np.uint8)

    # Materialize A's final vector-level circular shift only once.
    if p > 1 and rotation_amount != 0:
        if direction == 0:
            A = np.concatenate((A[-rotation_amount:], A[:-rotation_amount])).astype(np.uint8, copy=False)
        else:
            A = np.concatenate((A[rotation_amount:], A[:rotation_amount])).astype(np.uint8, copy=False)

    A_key = stream.read_array(p)
    B_key = stream.read_array(q)
    A = ((A.astype(np.uint16) + A_key.astype(np.uint16)) & 0xFF).astype(np.uint8)
    B = ((B.astype(np.uint16) + B_key.astype(np.uint16)) & 0xFF).astype(np.uint8)

    left_after_swap = B
    right_after_swap = A
    left_enc = ring_feistel_like_mix(left_after_swap, stream, threshold, min_depth, max_rounds, depth + 1)
    right_enc = ring_feistel_like_mix(right_after_swap, stream, threshold, min_depth, max_rounds, depth + 1)
    return np.concatenate((left_enc, right_enc)).astype(np.uint8, copy=False)


def roi_encryptor(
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
    if roi_bytes.size == 0:
        return image

    encrypted_bytes = ring_feistel_like_mix(
        roi_bytes,
        roi_stream,
        threshold=threshold,
        min_depth=min_depth,
        max_rounds=max_rounds,
    )
    image[rows, cols] = encrypted_bytes.reshape(roi_vector.shape)
    return image


def save_image(path: str, image: np.ndarray) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    if not cv2.imwrite(path, image):
        raise OSError(f"Failed to save image: {path}")


def derive_branch_nonce(label: bytes, shape_bytes: bytes, image_hash: bytes) -> bytes:
    return hashlib.sha256(b"roi-aes-ctr-nonce-v3|" + label + b"|" + shape_bytes + b"|" + image_hash).digest()[:16]


def keyderiver(
    masterkey: str,
    width: int,
    height: int,
    channels: int = 3,
    image_hash: bytes | None = None,
) -> tuple[bytes, dict[str, bytes]]:
    if image_hash is None:
        image_hash = hashlib.sha256(f"{width}x{height}x{channels}".encode("ascii")).digest()
    shape_bytes = f"{width}x{height}x{channels}".encode("ascii")
    key_salt = hashlib.sha256(b"roi-aes-key-salt-v3|" + shape_bytes + b"|" + image_hash).digest()[:16]
    deriviation = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=key_salt, iterations=240000)
    aes_key = deriviation.derive(masterkey.encode("utf-8"))
    nonces = {
        "roi": derive_branch_nonce(b"roi", shape_bytes, image_hash),
        "global_diffusion": derive_branch_nonce(b"global-diffusion", shape_bytes, image_hash),
        "global_row": derive_branch_nonce(b"global-row", shape_bytes, image_hash),
        "global_col": derive_branch_nonce(b"global-col", shape_bytes, image_hash),
    }
    return aes_key, nonces


def detector(model, image: np.ndarray, confidence: float, classes: set[int] | None = None) -> list[tuple[int, int, int, int]]:
    h, w = image.shape[:2]
    detector_image = image
    if image.ndim == 2:
        detector_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        detector_image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    result = model.predict(source=detector_image, conf=confidence, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    rois = []
    for box, score, clsid in sorted(zip(boxes, confs, cls_ids), key=lambda item: item[1], reverse=True):
        if classes is not None and clsid not in classes:
            continue
        x1, y1, x2, y2 = box.tolist()
        x1 = max(0, min(x1, w))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h))
        y2 = max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            continue
        rois.append((x1, y1, x2, y2))
    return rois

def diffusion(image: np.ndarray, keystream: bytes, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    roi = image[y1:y2, x1:x2]
    bytes_needed = roi.size
    if len(keystream) < bytes_needed or bytes_needed == 0:
        return image
    key_arr = np.frombuffer(keystream[:bytes_needed], dtype=np.uint8).reshape(roi.shape)
    image[y1:y2, x1:x2] = np.bitwise_xor(roi, key_arr)
    return image

def permutation(image: np.ndarray, col_keystream: bytes, row_keystream: bytes):
    h, w = image.shape[:2]
    row_perm = fisher_yates_permutation(h, row_keystream)
    col_perm = fisher_yates_permutation(w, col_keystream)

    tmp = np.empty_like(image)
    np.take(image, row_perm, axis=0, out=tmp)
    np.take(tmp, col_perm, axis=1, out=image)

    return image


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    print("Please choose an image......")
    image_path = filedialog.askopenfilename(
        title="Image Selector",
        filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp")]
    )    
    if not image_path:
        print("❌ 未选择图片，程序退出。")
        exit()        
    masterkey = input("Please input your password: ")
    total_start = time.perf_counter()
    timing = {}

    # ==========================================
    # 2. 数据初始化与模型加载
    # ==========================================
    stage_start = time.perf_counter()
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print("图片读取失败，请检查文件是否损坏。")
        exit()
    if img.dtype != np.uint8:
        print(f"当前仅支持 8-bit 图像，检测到 dtype={img.dtype}。")
        exit()
    timing["load_image"] = time.perf_counter() - stage_start
    original_img = img.copy()
    debug_dir = "debug_outputs"
    os.makedirs(debug_dir, exist_ok=True)
    save_image(os.path.join(debug_dir, "00_original.png"), original_img)
        
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    image_hash = hashlib.sha256(np.ascontiguousarray(img).tobytes()).digest()
    
    stage_start = time.perf_counter()
    aes_key, branch_nonces = keyderiver(masterkey, w, h, channels, image_hash)
    timing["key_derivation"] = time.perf_counter() - stage_start

    print("Initializing detector model...")
    model_path = os.path.join(os.path.dirname(__file__), "yolo11n.pt")
    stage_start = time.perf_counter()
    dtmodel = YOLO(model_path if os.path.exists(model_path) else "yolov8n.pt")
    timing["model_load"] = time.perf_counter() - stage_start

    # ==========================================
    # 3. AI 视觉检测 & 保存框选中间图
    # ==========================================
    stage_start = time.perf_counter()
    rois = detector(dtmodel, img, confidence=0.25, classes=None)
    timing["roi_detection"] = time.perf_counter() - stage_start
    print(f"✅ 共检测到 {len(rois)} 个目标边界框。")

    stage_start = time.perf_counter()
    img_boxed = img.copy() 
    box_color = 255 if img_boxed.ndim == 2 else (0, 255, 0)
    for (x1, y1, x2, y2) in rois:
        cv2.rectangle(img_boxed, (x1, y1), (x2, y2), box_color, 2)
    save_image("1_intermediate_boxed.jpg", img_boxed)
    save_image(os.path.join(debug_dir, "01_roi_boxes.png"), img_boxed)

    ownership_map = build_roi_ownership_map(img.shape, rois)
    roi_mask = np.where(ownership_map >= 0, 255, 0).astype(np.uint8)
    save_image(os.path.join(debug_dir, "02_roi_mask.png"), roi_mask)
    np.save(os.path.join(debug_dir, "02_roi_ownership_map.npy"), ownership_map)
    timing["roi_map_and_debug_save"] = time.perf_counter() - stage_start

    # ==========================================
    # 4. 加密流程一：ROI Feistel-Like 同步置乱扩散
    # ==========================================
    if len(rois) > 0:
        print("🔒 正在执行 ROI Feistel-Like 同步置乱扩散加密...")
        roi_stream = AESCTRKeyStream(aes_key, branch_nonces["roi"])
        stage_start = time.perf_counter()
        roi_encryptor(
            img,
            ownership_map,
            roi_stream,
            threshold=ROI_RECURSION_THRESHOLD,
            min_depth=MIN_ROI_RECURSION_DEPTH,
            max_rounds=ROI_RING_MAX_ROUNDS,
        )
        timing["roi_encrypt"] = time.perf_counter() - stage_start
        roi_keystream_bytes = roi_stream.bytes_read
        save_image("2_intermediate_roi_encrypted.png", img)
        save_image(os.path.join(debug_dir, "03_roi_only_encrypted.png"), img)
    else:
        print("⚠️ 未检测到目标，跳过 ROI 加密。")
        timing["roi_encrypt"] = 0.0
        roi_keystream_bytes = 0
        save_image(os.path.join(debug_dir, "03_roi_only_encrypted.png"), img)

    # ==========================================
    # 5. 加密流程二：全局行列交替置换 (Permutation)
    # ==========================================
    print("🌪️ 正在执行全局行列交替置换...")
    stage_start = time.perf_counter()
    row_random = aes_ctr_keystream(aes_key, branch_nonces["global_row"], max(0, h - 1) * 4)
    col_random = aes_ctr_keystream(aes_key, branch_nonces["global_col"], max(0, w - 1) * 4)
    permutation(img, col_random, row_random)
    timing["global_permutation"] = time.perf_counter() - stage_start
    save_image("3_intermediate_permuted.png", img)
    save_image(os.path.join(debug_dir, "04_global_permuted.png"), img)

    # ==========================================
    # 6. 加密流程三：全局像素异或扩散 (Diffusion)
    # ==========================================
    print("🎨 正在执行全局像素扩散...")
    # 传入全图的坐标 (0, 0, w, h)
    stage_start = time.perf_counter()
    global_diffusion_key = aes_ctr_keystream(aes_key, branch_nonces["global_diffusion"], img.size)
    diffusion(img, global_diffusion_key, 0, 0, w, h)
    timing["global_diffusion"] = time.perf_counter() - stage_start
    save_image(os.path.join(debug_dir, "05_global_diffused_final.png"), img)

    # ==========================================
    # 7. 保存最终密文图
    # ==========================================
    final_save_path = "4_final_encrypted.png"
    stage_start = time.perf_counter()
    save_image(final_save_path, img)
    save_image(os.path.join(debug_dir, "06_final_cipher.png"), img)
    timing["final_save"] = time.perf_counter() - stage_start
    timing["total"] = time.perf_counter() - total_start
    cipher_image_hash = hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()
    with open("cipher_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "format_version": 1,
                "shape": list(original_img.shape),
                "dtype": str(original_img.dtype),
                "color_order": "GRAY" if original_img.ndim == 2 else "BGR(A)",
                "rois": rois,
                "algorithm": "AES-CTR + ROI recursive Ring-Feistel-like boundary-driven ARX sync permutation-diffusion v4-fast",
                "roi_recursion_threshold": ROI_RECURSION_THRESHOLD,
                "min_roi_recursion_depth": MIN_ROI_RECURSION_DEPTH,
                "roi_ring_max_rounds": ROI_RING_MAX_ROUNDS,
                "roi_keystream_bytes": roi_keystream_bytes,
                "branch_nonces_hex": {name: nonce.hex() for name, nonce in branch_nonces.items()},
                "image_hash_hex": image_hash.hex(),
                "cipher_image_sha256_hex": cipher_image_hash,
                "cipher_image_path": final_save_path,
                "cipher_storage": "lossless PNG",
                "debug_dir": debug_dir,
                "timing_seconds": timing,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    timing_lines = [
        f"{name}: {elapsed * 1000:.3f} ms"
        for name, elapsed in timing.items()
    ]
    with open(os.path.join(debug_dir, "timing.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(timing_lines) + "\n")
    print("⏱️ 耗时统计:")
    for line in timing_lines:
        print(f"  {line}")
    print(f"🎉 全部加密流程结束！最终密文已保存至 {final_save_path}")
