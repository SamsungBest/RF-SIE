"""
Sensitivity-test adapter for the latest ROI Ring-Feistel implementation.

Default algorithm-source search order in the same directory / current directory:
    1. roi2_ring_feistel_fast.py
    2. roi2_ring_feistel.py
    3. roi2.py

Public interfaces kept for compatibility:
    from roi_sensitivity_adapter_ring import algorithm_class, encrypt

The adapter calls the real algorithm source instead of re-implementing the old
AES-CTR/Fisher-Yates ROI baseline. It is intended for NPCR/UACI, entropy,
correlation, chi-square, and timing tests.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

DEFAULT_KEY = "roi-test-key"
DEFAULT_ALGORITHM_CANDIDATES = (
    "roi2_ring_feistel_fast.py",
    "roi2_ring_feistel.py",
    "roi2.py",
)

_ALGORITHM_CACHE: dict[str, Any] = {}


def _normalize_key_text(key: str | bytes | bytearray | np.ndarray | None) -> str:
    if key is None:
        return DEFAULT_KEY
    if isinstance(key, str):
        return key
    if isinstance(key, (bytes, bytearray)):
        return bytes(key).hex()
    if isinstance(key, np.ndarray):
        return np.ascontiguousarray(key).tobytes().hex()
    return repr(key)


def _load_or_copy_image(original_image: str | os.PathLike | np.ndarray) -> np.ndarray:
    if isinstance(original_image, (str, os.PathLike)):
        img = cv2.imread(str(original_image), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Cannot read image: {original_image}")
    else:
        img = np.asarray(original_image)

    if img.ndim not in (2, 3):
        raise ValueError("original_image must be a 2-D grayscale or 3-D color image")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(img.copy())


def _install_ultralytics_stub() -> None:
    """Allow importing the algorithm source on machines without ultralytics.

    The real YOLO path still raises if use_yolo=True, but fixed/full ROI tests
    can run without installing the detector package.
    """

    if "ultralytics" in sys.modules:
        return

    stub = types.ModuleType("ultralytics")

    class _MissingYOLO:  # pragma: no cover - only used when dependency missing.
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "ultralytics is not installed. Install it or disable YOLO ROI detection."
            )

    stub.YOLO = _MissingYOLO
    sys.modules["ultralytics"] = stub


def _candidate_paths() -> list[Path]:
    roots = [Path(__file__).resolve().parent, Path.cwd()]
    paths: list[Path] = []
    for root in roots:
        for name in DEFAULT_ALGORITHM_CANDIDATES:
            p = root / name
            if p not in paths:
                paths.append(p)
    return paths


def _resolve_algorithm_source(source: str | os.PathLike | None = None) -> str:
    env_source = os.environ.get("ROI_ALGORITHM_SOURCE")
    if source is None and env_source:
        source = env_source

    if source is not None:
        return str(source)

    for path in _candidate_paths():
        if path.exists():
            return str(path)

    return "roi2"


def _load_module_from_path(path: Path):
    cache_key = str(path.resolve())
    if cache_key in _ALGORITHM_CACHE:
        return _ALGORITHM_CACHE[cache_key]

    module_name = f"_roi_algorithm_{abs(hash(cache_key))}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load algorithm source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == "ultralytics":
            _install_ultralytics_stub()
            spec = importlib.util.spec_from_file_location(module_name, str(path))
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load algorithm source: {path}") from exc
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        else:
            raise
    _ALGORITHM_CACHE[cache_key] = module
    return module


def load_algorithm_module(source: str | os.PathLike | None = None):
    resolved = _resolve_algorithm_source(source)
    maybe_path = Path(resolved)

    if maybe_path.exists() or resolved.endswith(".py"):
        return _load_module_from_path(maybe_path.resolve())

    cache_key = f"module:{resolved}"
    if cache_key in _ALGORITHM_CACHE:
        return _ALGORITHM_CACHE[cache_key]
    try:
        module = importlib.import_module(resolved)
    except ModuleNotFoundError as exc:
        if exc.name == "ultralytics":
            _install_ultralytics_stub()
            module = importlib.import_module(resolved)
        else:
            raise
    _ALGORITHM_CACHE[cache_key] = module
    return module


def _clamp_box(
    box: Iterable[int | float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def default_center_roi(image: np.ndarray, ratio: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Return one centered ROI whose area is approximately ratio of the image."""

    h, w = image.shape[:2]
    ratio = float(np.clip(ratio, 0.0, 1.0))
    if ratio <= 0.0:
        return []
    if ratio >= 1.0:
        return [(0, 0, w, h)]
    side = float(np.sqrt(ratio))
    roi_w = max(1, int(round(w * side)))
    roi_h = max(1, int(round(h * side)))
    x1 = max(0, (w - roi_w) // 2)
    y1 = max(0, (h - roi_h) // 2)
    return [(x1, y1, min(w, x1 + roi_w), min(h, y1 + roi_h))]


def full_image_roi(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    h, w = image.shape[:2]
    return [(0, 0, w, h)]


def roi_pixel_count(image_shape: tuple[int, ...], rois: Iterable[Iterable[int | float]]) -> int:
    h, w = image_shape[:2]
    ownership = np.full((h, w), -1, dtype=np.int32)
    for roi_id, box in enumerate(rois):
        clipped = _clamp_box(box, w, h)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        area = ownership[y1:y2, x1:x2]
        area[area < 0] = roi_id
    return int(np.count_nonzero(ownership >= 0))


def _call_roi_encryptor(alg: Any, image: np.ndarray, ownership_map: np.ndarray, roi_stream: Any) -> None:
    if not hasattr(alg, "roi_encryptor"):
        raise AttributeError("Algorithm source does not expose roi_encryptor().")

    fn = alg.roi_encryptor
    signature = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    if "threshold" in signature.parameters:
        kwargs["threshold"] = getattr(alg, "ROI_RECURSION_THRESHOLD", 1024)
    if "min_depth" in signature.parameters:
        kwargs["min_depth"] = getattr(alg, "MIN_ROI_RECURSION_DEPTH", 0)
    if "max_rounds" in signature.parameters:
        kwargs["max_rounds"] = getattr(alg, "ROI_RING_MAX_ROUNDS", 2)
    fn(image, ownership_map, roi_stream, **kwargs)


class algorithm_class:
    """Adapter class expected by sensitivity.py.

    Parameters are intentionally close to the earlier adapter, but the actual
    encryption now delegates to the latest ROI Ring-Feistel source module.
    """

    def __init__(
        self,
        key: str | bytes | bytearray | np.ndarray | None = None,
        *,
        algorithm_source: str | os.PathLike | None = None,
        use_image_hash: bool = True,
        use_yolo: bool = False,
        model_path: str | os.PathLike | None = None,
        confidence: float = 0.25,
        classes: set[int] | None = None,
        roi_boxes: Iterable[Iterable[int | float]] | None = None,
    ) -> None:
        self.key = key
        self.algorithm_source = algorithm_source
        self.use_image_hash = use_image_hash
        self.use_yolo = use_yolo
        self.model_path = str(model_path) if model_path is not None else None
        self.confidence = confidence
        self.classes = classes
        self.roi_boxes = [tuple(box) for box in roi_boxes] if roi_boxes is not None else None
        self._model = None
        self._alg = None

    @property
    def alg(self):
        if self._alg is None:
            self._alg = load_algorithm_module(self.algorithm_source)
        return self._alg

    def _default_model_path(self) -> str:
        local_model = Path(__file__).with_name("yolo11n.pt")
        return str(local_model) if local_model.exists() else "yolov8n.pt"

    def _detect_rois(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        alg = self.alg
        if not hasattr(alg, "YOLO") or not hasattr(alg, "detector"):
            raise RuntimeError("The algorithm source does not expose YOLO/detector.")
        if self._model is None:
            self._model = alg.YOLO(self.model_path or self._default_model_path())

        detect_image = image
        if detect_image.ndim == 2:
            detect_image = cv2.cvtColor(detect_image, cv2.COLOR_GRAY2BGR)
        return alg.detector(self._model, detect_image, self.confidence, self.classes)

    def _get_rois(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = image.shape[:2]
        if self.roi_boxes is not None:
            rois: list[tuple[int, int, int, int]] = []
            for box in self.roi_boxes:
                clipped = _clamp_box(box, w, h)
                if clipped is not None:
                    rois.append(clipped)
            return rois
        if self.use_yolo:
            return self._detect_rois(image)
        return []

    def encrypt(
        self,
        original_image: str | os.PathLike | np.ndarray,
        key: str | bytes | bytearray | np.ndarray | None = None,
    ) -> np.ndarray:
        cipher, _ = self.encrypt_timed(original_image, key=key)
        return cipher

    def encrypt_timed(
        self,
        original_image: str | os.PathLike | np.ndarray,
        key: str | bytes | bytearray | np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        timings: dict[str, float] = {}
        total_start = time.perf_counter()

        stage_start = time.perf_counter()
        image = _load_or_copy_image(original_image)
        timings["copy_image"] = time.perf_counter() - stage_start

        h, w = image.shape[:2]
        channels = 1 if image.ndim == 2 else image.shape[2]
        active_key = _normalize_key_text(self.key if key is None else key)
        image_hash = hashlib.sha256(image.tobytes()).digest() if self.use_image_hash else None

        alg = self.alg
        stage_start = time.perf_counter()
        aes_key, branch_nonces = alg.keyderiver(active_key, w, h, channels, image_hash)
        timings["key_derivation"] = time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        rois = self._get_rois(image)
        timings["roi_detection_or_selection"] = time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        ownership_map = alg.build_roi_ownership_map(image.shape, rois)
        timings["roi_ownership_map"] = time.perf_counter() - stage_start

        roi_keystream_bytes = 0
        stage_start = time.perf_counter()
        if np.any(ownership_map >= 0):
            roi_stream = alg.AESCTRKeyStream(aes_key, branch_nonces["roi"])
            _call_roi_encryptor(alg, image, ownership_map, roi_stream)
            roi_keystream_bytes = int(getattr(roi_stream, "bytes_read", 0))
        timings["roi_encrypt"] = time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        row_random = alg.aes_ctr_keystream(aes_key, branch_nonces["global_row"], max(0, h - 1) * 4)
        col_random = alg.aes_ctr_keystream(aes_key, branch_nonces["global_col"], max(0, w - 1) * 4)
        alg.permutation(image, col_random, row_random)
        timings["global_permutation"] = time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        global_diffusion_key = alg.aes_ctr_keystream(aes_key, branch_nonces["global_diffusion"], image.size)
        alg.diffusion(image, global_diffusion_key, 0, 0, w, h)
        timings["global_diffusion"] = time.perf_counter() - stage_start

        timings["core_encryption"] = (
            timings["roi_encrypt"] + timings["global_permutation"] + timings["global_diffusion"]
        )
        timings["total_encrypt_call"] = time.perf_counter() - total_start
        timings["roi_keystream_bytes"] = float(roi_keystream_bytes)
        return image, timings

    __call__ = encrypt


def encrypt(
    original_image: str | os.PathLike | np.ndarray,
    key: str | bytes | bytearray | np.ndarray | None = None,
    **kwargs: Any,
) -> np.ndarray:
    return algorithm_class(**kwargs).encrypt(original_image, key=key)


def draw_roi_boxes(
    original_image: str | os.PathLike | np.ndarray,
    *,
    algorithm_source: str | os.PathLike | None = None,
    model_path: str | os.PathLike | None = None,
    confidence: float = 0.25,
    classes: set[int] | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    img = _load_or_copy_image(original_image)
    detector = algorithm_class(
        algorithm_source=algorithm_source,
        use_yolo=True,
        model_path=model_path,
        confidence=confidence,
        classes=classes,
    )
    rois = detector._detect_rois(img)

    if img.ndim == 2:
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        vis = img.copy()

    for i, (x1, y1, x2, y2) in enumerate(rois):
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"roi {i}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return vis, rois