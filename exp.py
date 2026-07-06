from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable
try:
    from scipy.special import gammaincc
except Exception:
    gammaincc = None

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "roi-matplotlib-cache"),
)

import cv2
import numpy as np

import roi3
from sensitivity import (
    adjacent_correlation,
    channel_names,
    image_chi_square,
    image_entropy,
    npcr_uaci,
    safe_corrcoef,
    shannon_entropy,
    split_channels,
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional for headless setups.
    plt = None


DEFAULT_KEY = "roi-test-key"
DEFAULT_RATIOS = (0.05, 0.10, 0.25, 0.50, 0.75, 1.00)
DEFAULT_OVERLAPS = (0.0, 0.20, 0.40, 0.60, 0.80)
DEFAULT_VARIANTS = (
    "full",
    "no_roi_ownership",
    "xor_only",
    "mod_add_only",
    "no_ring_rotation",
    "no_edge_pixel",
    "no_branch_exchange",
    "no_final_roi_diffusion",
    "old_roi_fisher_yates",
    "no_global_diffusion",
    "full_image_pixel_fisher_yates",
)
DEFAULT_NIST_TEST_NAMES = (
    "frequency_monobit",
    "block_frequency",
    "runs",
    "longest_run_ones",
    "binary_matrix_rank",
    "dft_spectral",
    "serial_p1",
    "serial_p2",
    "approximate_entropy",
    "cumulative_sums_forward",
    "cumulative_sums_backward",
)
BATCH50_VARIANTS = (
    "full",
    "xor_only",
    "mod_add_only",
    "old_roi_fisher_yates",
    "fisher_yates_mod_add",
    "no_branch_exchange",
    "no_global_diffusion",
    "full_image_pixel_fisher_yates",
)

BATCH50_TABLE_COLUMNS = (
    "image",
    "variant_key",
    "roi_stage_npcr_percent",
    "roi_stage_uaci_percent",
    "roi_stage_entropy_mean",
    "roi_stage_chi_square_mean",
    "roi_stage_corr_h",
    "roi_stage_corr_v",
    "roi_stage_corr_d",
    "roi_stage_corr_mean_abs",
    "final_npcr_percent",
    "final_uaci_percent",
    "final_entropy_mean",
    "final_chi_square_mean",
    "final_corr_h",
    "final_corr_v",
    "final_corr_d",
    "final_corr_mean_abs",
    "plaintext_sensitivity_npcr_percent",
    "plaintext_sensitivity_uaci_percent",
    "key_sensitivity_npcr_percent",
    "key_sensitivity_uaci_percent",
    "roi_or_full_image_core_ms",
    "global_permutation_ms",
    "global_diffusion_ms",
    "algorithm_without_key_ms",
    "total_ms",
)


RoiBox = tuple[int, int, int, int]
JsonMap = dict[str, Any]
RoiCore = Callable[[np.ndarray, np.ndarray, roi3.AESCTRKeyStream], None]


@dataclass
class PipelineStages:
    original: np.ndarray
    rois: list[RoiBox]
    ownership_map: np.ndarray
    roi_mask: np.ndarray
    final_roi_mask: np.ndarray
    roi_stage: np.ndarray
    permuted_stage: np.ndarray
    final_cipher: np.ndarray
    row_perm: np.ndarray
    col_perm: np.ndarray
    timings: dict[str, float]
    roi_keystream_bytes: int
    skipped: str | None = None


@dataclass(frozen=True)
class VariantSpec:
    key: str
    label: str
    description: str
    core_name: str
    skip_global_permutation: bool = False
    skip_global_diffusion: bool = False


KEY_MATERIAL_CACHE: dict[tuple[str, int, int, int, bytes], tuple[bytes, dict[str, bytes]]] = {}


VARIANT_SPECS: dict[str, VariantSpec] = {
    "full": VariantSpec(
        "full",
        "Full proposed",
        "roi3 recursive ROI Ring-Feistel-like core + row/column permutation + global diffusion",
        "full",
    ),
    "no_roi_ownership": VariantSpec(
        "no_roi_ownership",
        "No ROI Ownership Map",
        (
            "Naive per-box ROI encryption using the full FB-RBE core directly on each "
            "detected ROI box; overlapping pixels may be encrypted repeatedly. "
            "The ROI Ownership Map is not used during encryption."
        ),
        "no_roi_ownership",
    ),
    "xor_only": VariantSpec(
        "xor_only",
        "ROI XOR-only",
        "ROI bytes are XORed with AES-CTR keystream only",
        "xor_only",
    ),
    "mod_add_only": VariantSpec(
        "mod_add_only",
        "ROI mod-add only",
        "ROI bytes use modular addition with AES-CTR keystream only",
        "mod_add_only",
    ),
    "no_ring_rotation": VariantSpec(
        "no_ring_rotation",
        "No ring rotation",
        "Feistel-like core with A-branch circular rotation disabled",
        "no_ring_rotation",
    ),
    "no_edge_pixel": VariantSpec(
        "no_edge_pixel",
        "No edge pixel / no P_t",
        "Feistel-like core keeps rotation but removes edge-pixel broadcast influence",
        "no_edge_pixel",
    ),
    "no_branch_exchange": VariantSpec(
        "no_branch_exchange",
        "No branch exchange",
        "Feistel-like core recurses without swapping A/B branches",
        "no_branch_exchange",
    ),
    "no_final_roi_diffusion": VariantSpec(
        "no_final_roi_diffusion",
        "No final ROI keystream diffusion",
        "Feistel-like core removes the branch-level final modular-add diffusion",
        "no_final_roi_diffusion",
    ),
    "old_roi_fisher_yates": VariantSpec(
        "old_roi_fisher_yates",
        "Old ROI Fisher-Yates baseline",
        "ROI byte vector Fisher-Yates permutation followed by XOR diffusion",
        "old_roi_fisher_yates",
    ),
    "fisher_yates_mod_add": VariantSpec(
        "fisher_yates_mod_add",
        "ROI Fisher-Yates + mod-add",
        "ROI byte vector Fisher-Yates permutation followed by modular-add diffusion",
        "fisher_yates_mod_add",
    ),
    "no_global_diffusion": VariantSpec(
        "no_global_diffusion",
        "No global diffusion",
        "Full ROI core and row/column permutation, but no final full-image diffusion",
        "full",
        skip_global_diffusion=True,
    ),
    "full_image_pixel_fisher_yates": VariantSpec(
        "full_image_pixel_fisher_yates",
        "Full-image pixel Fisher-Yates",
        "Full image byte-level Fisher-Yates permutation followed by XOR diffusion",
        "full_image_pixel_fisher_yates",
        skip_global_permutation=True,
        skip_global_diffusion=True,
    ),
    "full_image_feistel_core": VariantSpec(
        "full_image_feistel_core",
        "Full-image AES-CTR Ring-Feistel core only",
        (
            "Whole image byte vector encrypted by the AES-CTR-driven "
            "Ring-Feistel-like core only; no YOLO, no ROI ownership, "
            "no row/column permutation, and no global diffusion"
        ),
        "full_image_feistel_core",
        skip_global_permutation=True,
        skip_global_diffusion=True,
    )
}


def parse_box(text: str) -> RoiBox:
    values = [int(round(float(value.strip()))) for value in text.split(",")]
    if len(values) != 4:
        raise argparse.ArgumentTypeError("ROI box must be x1,y1,x2,y2")
    return values[0], values[1], values[2], values[3]


def parse_float_list(text: str) -> list[float]:
    return [float(value.strip()) for value in text.split(",") if value.strip()]

def parse_variant_keys(text: str) -> list[str]:
    keys = [key.strip() for key in text.split(",") if key.strip()]
    if not keys:
        raise ValueError("No variants were specified.")

    unknown = [key for key in keys if key not in VARIANT_SPECS]
    if unknown:
        raise ValueError(
            f"Unknown variant(s): {', '.join(unknown)}. "
            f"Available: {', '.join(VARIANT_SPECS)}"
        )
    return keys

def parse_classes(text: str | None) -> set[int] | None:
    if text is None or text.strip() == "":
        return None
    return {int(value.strip()) for value in text.split(",") if value.strip()}


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, bytes):
        return value.hex()
    return value

def append_average_rows_by_case(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = list(rows)
    cases = sorted({row.get("case") for row in rows if row.get("case") and row.get("image") != "AVERAGE"})

    non_numeric = {
        "image",
        "case",
        "roi_boxes",
        "assigned_pixels_by_owner",
        "expected_remaining_pixels_by_roi",
    }

    for case in cases:
        group = [row for row in rows if row.get("case") == case]
        avg_row: dict[str, Any] = {
            "image": "AVERAGE",
            "case": case,
        }

        keys: list[str] = []
        for row in group:
            for key in row:
                if key not in non_numeric and key not in keys:
                    keys.append(key)

        for key in keys:
            values: list[float] = []
            for row in group:
                try:
                    value = float(row.get(key))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values.append(value)
            avg_row[key] = float(np.mean(values)) if values else float("nan")

        out.append(avg_row)

    return out

def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: json_ready(row.get(key, "")) for key in fieldnames} for row in rows])


def save_image(path: Path, image: np.ndarray) -> None:
    roi3.save_image(path, image)


def load_and_resize(path: Path, max_side: int) -> np.ndarray:
    image = roi3.load_image(path)
    if max_side <= 0:
        return image
    h, w = image.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return image
    scale = max_side / float(side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def list_images(data_dir: Path, pattern: str) -> list[Path]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {data_dir}")
    images = sorted(path for path in data_dir.glob(pattern) if path.is_file())
    if not images:
        raise FileNotFoundError(f"No images matched {pattern!r} in {data_dir}")
    return images


def choose_images(args: argparse.Namespace) -> list[Path]:
    if args.image:
        return [Path(args.image)]
    images = list_images(Path(args.data_dir), args.image_glob)
    rng = np.random.default_rng(args.seed)
    count = min(max(1, args.sample_count), len(images))
    if args.random_sample:
        indexes = rng.choice(len(images), size=count, replace=False)
        return [images[int(index)] for index in indexes]
    return images[:count]


def derive_image_hash(image: np.ndarray, use_image_hash: bool) -> bytes:
    h, w = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]
    if use_image_hash:
        return hashlib.sha256(np.ascontiguousarray(image).tobytes()).digest()
    return hashlib.sha256(f"{w}x{h}x{channels}".encode("ascii")).digest()


def key_material(
    key: str,
    width: int,
    height: int,
    channels: int,
    image_hash: bytes,
) -> tuple[bytes, dict[str, bytes], float, bool]:
    cache_key = (key, width, height, channels, image_hash)
    if cache_key in KEY_MATERIAL_CACHE:
        aes_key, nonces = KEY_MATERIAL_CACHE[cache_key]
        return aes_key, dict(nonces), 0.0, True

    start = time.perf_counter()
    aes_key, nonces = roi3.keyderiver(key, width, height, channels, image_hash)
    elapsed = time.perf_counter() - start
    KEY_MATERIAL_CACHE[cache_key] = (aes_key, dict(nonces))
    return aes_key, dict(nonces), elapsed, False


def center_roi_for_ratio(image_shape: tuple[int, ...], ratio: float) -> list[RoiBox]:
    h, w = image_shape[:2]
    ratio = float(np.clip(ratio, 0.0, 1.0))
    if ratio <= 0.0:
        return []
    if ratio >= 1.0:
        return [(0, 0, w, h)]
    side = math.sqrt(ratio)
    box_w = max(1, int(round(w * side)))
    box_h = max(1, int(round(h * side)))
    x1 = max(0, (w - box_w) // 2)
    y1 = max(0, (h - box_h) // 2)
    return [(x1, y1, min(w, x1 + box_w), min(h, y1 + box_h))]


def clamp_boxes(boxes: Iterable[Iterable[int | float]], image_shape: tuple[int, ...]) -> list[RoiBox]:
    h, w = image_shape[:2]
    rois: list[RoiBox] = []
    for box in boxes:
        clipped = roi3.clamp_roi_box(box, w, h)
        if clipped is not None:
            rois.append(clipped)
    return rois


def draw_boxes(image: np.ndarray, rois: Iterable[RoiBox]) -> np.ndarray:
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()
    for idx, (x1, y1, x2, y2) in enumerate(rois):
        color = (0, 255, 0) if idx % 2 == 0 else (0, 180, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"ROI {idx}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    gray = (mask.astype(np.uint8) * 255)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def ownership_to_color(ownership: np.ndarray) -> np.ndarray:
    h, w = ownership.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[ownership < 0] = (32, 32, 32)
    ids = np.unique(ownership[ownership >= 0])
    for roi_id in ids:
        value = int(roi_id)
        color = (
            (37 * value + 80) % 256,
            (97 * value + 140) % 256,
            (151 * value + 220) % 256,
        )
        canvas[ownership == value] = color
    return canvas


def propagate_mask(mask: np.ndarray, row_perm: np.ndarray, col_perm: np.ndarray) -> np.ndarray:
    tmp = np.empty_like(mask)
    out = np.empty_like(mask)
    np.take(mask, row_perm, axis=0, out=tmp)
    np.take(tmp, col_perm, axis=1, out=out)
    return out


def sample_vectors(
    x: np.ndarray,
    y: np.ndarray,
    sample_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    x = x.reshape(-1)
    y = y.reshape(-1)
    if sample_count > 0 and x.size > sample_count:
        indexes = rng.choice(x.size, size=sample_count, replace=False)
        return x[indexes], y[indexes]
    return x, y


def masked_channel_values(image: np.ndarray, mask: np.ndarray) -> list[tuple[str, np.ndarray]]:
    if image.ndim == 2:
        return [("gray", image[mask])]
    names = channel_names(image)
    return [(name, image[:, :, index][mask]) for index, name in enumerate(names)]


def masked_entropy(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    values = {
        name: shannon_entropy(channel)
        for name, channel in masked_channel_values(image, mask)
        if channel.size > 0
    }
    values["mean"] = float(np.mean(list(values.values()))) if values else float("nan")
    return values


def masked_chi_square(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    values: dict[str, float] = {}
    for name, channel in masked_channel_values(image, mask):
        if channel.size == 0:
            continue
        counts = np.bincount(channel.reshape(-1), minlength=256).astype(np.float64)
        expected = channel.size / 256.0
        values[name] = float(np.sum((counts - expected) ** 2 / expected)) if expected > 0 else float("nan")
    values["mean"] = float(np.mean(list(values.values()))) if values else float("nan")
    return values


def masked_adjacent_correlation(
    image: np.ndarray,
    mask: np.ndarray,
    sample_count: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {"horizontal": {}, "vertical": {}, "diagonal": {}}
    channels = split_channels(image)
    names = channel_names(image)
    valid_masks = {
        "horizontal": mask[:, :-1] & mask[:, 1:],
        "vertical": mask[:-1, :] & mask[1:, :],
        "diagonal": mask[:-1, :-1] & mask[1:, 1:],
    }

    for name, channel in zip(names, channels):
        pairs = {
            "horizontal": (channel[:, :-1], channel[:, 1:]),
            "vertical": (channel[:-1, :], channel[1:, :]),
            "diagonal": (channel[:-1, :-1], channel[1:, 1:]),
        }
        for direction, (left, right) in pairs.items():
            valid = valid_masks[direction]
            if not np.any(valid):
                result[direction][name] = float("nan")
                continue
            x, y = sample_vectors(left[valid], right[valid], sample_count, rng)
            result[direction][name] = safe_corrcoef(x, y)

    for values in result.values():
        finite = [abs(value) for value in values.values() if math.isfinite(value)]
        values["mean_abs"] = float(np.mean(finite)) if finite else float("nan")
    return result


def masked_npcr_uaci(image_a: np.ndarray, image_b: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    if image_a.shape != image_b.shape:
        raise ValueError("images must have the same shape")
    if not np.any(mask):
        return float("nan"), float("nan")
    a = image_a[mask]
    b = image_b[mask]
    diff = a != b
    npcr = float(np.mean(diff) * 100.0)
    uaci = float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64)) / 255.0) * 100.0)
    return npcr, uaci


def finite_mean_abs_from_corr(values: dict[str, dict[str, float]]) -> float:
    collected: list[float] = []
    for direction_values in values.values():
        for key, value in direction_values.items():
            if key != "mean_abs" and math.isfinite(value):
                collected.append(abs(value))
    return float(np.mean(collected)) if collected else float("nan")

def corr_direction_mean(
    corr: dict[str, dict[str, float]],
    direction: str,
) -> float:
    values = corr.get(direction, {})
    collected: list[float] = []

    for key, value in values.items():
        if key == "mean_abs":
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            collected.append(number)

    return float(np.mean(collected)) if collected else float("nan")


def corr_hvd_fields(prefix: str, metrics: dict[str, Any]) -> dict[str, float]:
    corr = metrics.get("correlation", {})
    return {
        f"{prefix}_corr_h": corr_direction_mean(corr, "horizontal"),
        f"{prefix}_corr_v": corr_direction_mean(corr, "vertical"),
        f"{prefix}_corr_d": corr_direction_mean(corr, "diagonal"),
        f"{prefix}_corr_mean_abs": metrics.get("correlation_mean_abs", float("nan")),
    }

def flatten_metric(prefix: str, value: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            out.update(flatten_metric(f"{prefix}_{key}", item))
    else:
        out[prefix] = value
    return out


def plot_region_histograms(
    regions: list[tuple[str, np.ndarray, np.ndarray | None]],
    out_path: Path,
) -> str | None:
    if plt is None:
        return None

    valid_regions = [
        (title, image, mask)
        for title, image, mask in regions
        if mask is None or np.any(mask)
    ]
    if not valid_regions:
        return None

    figure, axes = plt.subplots(len(valid_regions), 1, figsize=(10, 3 * len(valid_regions)), sharex=True)
    if len(valid_regions) == 1:
        axes = [axes]
    colors = ["black"] if valid_regions[0][1].ndim == 2 else ["blue", "green", "red"]

    for axis, (title, image, mask) in zip(axes, valid_regions):
        if mask is None:
            channel_values = [(name, channel.reshape(-1)) for name, channel in zip(channel_names(image), split_channels(image))]
        else:
            channel_values = masked_channel_values(image, mask)
        for (name, values), color in zip(channel_values, colors):
            if values.size == 0:
                continue
            counts = np.bincount(values.reshape(-1), minlength=256)
            axis.plot(np.arange(256), counts, color=color, linewidth=1.0, label=name)
        axis.set_title(title)
        axis.set_ylabel("Frequency")
        axis.grid(alpha=0.2)
        axis.legend()
    axes[-1].set_xlabel("Pixel value")
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=180)
    plt.close(figure)
    return str(out_path.resolve())


def yolo_detection_stats(
    model: Any,
    image: np.ndarray,
    confidence: float,
    classes: set[int] | None,
) -> tuple[list[RoiBox], dict[str, Any]]:
    detector_image = image
    if image.ndim == 2:
        detector_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result = model.predict(source=detector_image, conf=confidence, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return [], {"count": 0, "mean_confidence": None, "max_confidence": None, "classes": []}

    h, w = image.shape[:2]
    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)

    rows = sorted(zip(boxes, confs, cls_ids), key=lambda item: item[1], reverse=True)
    rois: list[RoiBox] = []
    kept_confs: list[float] = []
    kept_classes: list[int] = []
    for box, score, clsid in rows:
        if classes is not None and int(clsid) not in classes:
            continue
        clipped = roi3.clamp_roi_box(box.tolist(), w, h)
        if clipped is not None:
            rois.append(clipped)
            kept_confs.append(float(score))
            kept_classes.append(int(clsid))

    return rois, {
        "count": len(rois),
        "mean_confidence": float(np.mean(kept_confs)) if kept_confs else None,
        "max_confidence": float(np.max(kept_confs)) if kept_confs else None,
        "classes": kept_classes,
    }


def load_yolo_if_needed(args: argparse.Namespace) -> tuple[Any | None, str | None]:
    if args.roi_source != "yolo" and args.skip_yolo_check:
        return None, None
    try:
        return roi3.load_yolo_model(args.model), None
    except Exception as exc:
        return None, f"YOLO unavailable, falling back to synthetic ROI where needed: {exc}"


def resolve_rois(
    image: np.ndarray,
    args: argparse.Namespace,
    model: Any | None,
) -> tuple[list[RoiBox], str, dict[str, Any]]:
    if args.roi_source == "custom":
        rois = clamp_boxes(args.roi_box or [], image.shape)
        return rois, "custom", {"source": "custom", "count": len(rois)}
    if args.roi_source == "none":
        return [], "none", {"source": "none", "count": 0}
    if args.roi_source == "full":
        rois = [(0, 0, image.shape[1], image.shape[0])]
        return rois, "full", {"source": "full", "count": 1}
    if args.roi_source == "synthetic" or model is None:
        rois = center_roi_for_ratio(image.shape, args.fallback_roi_ratio)
        return rois, "synthetic", {"source": "synthetic", "count": len(rois)}

    rois, stats = yolo_detection_stats(model, image, args.confidence, args.classes)
    if rois:
        stats["source"] = "yolo"
        return rois, "yolo", stats

    rois = center_roi_for_ratio(image.shape, args.fallback_roi_ratio)
    stats["source"] = "yolo_fallback_synthetic"
    stats["fallback_roi_ratio"] = args.fallback_roi_ratio
    stats["fallback_count"] = len(rois)
    return rois, "yolo_fallback_synthetic", stats


def get_roi_byte_view(image: np.ndarray, ownership_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = np.nonzero(ownership_map >= 0)
    if rows.size == 0:
        return rows, cols, np.empty(0, dtype=np.uint8)
    vector = np.ascontiguousarray(image[rows, cols])
    return rows, cols, np.ascontiguousarray(vector.reshape(-1), dtype=np.uint8)


def apply_roi_bytes(
    image: np.ndarray,
    ownership_map: np.ndarray,
    encrypted_bytes: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> None:
    if rows.size == 0:
        return
    roi_vector = np.ascontiguousarray(image[rows, cols])
    image[rows, cols] = encrypted_bytes.reshape(roi_vector.shape)


def roi_core_full(image: np.ndarray, ownership_map: np.ndarray, stream: roi3.AESCTRKeyStream) -> None:
    roi3.roi_encryptor(image, ownership_map, stream)


def roi_core_no_ownership_direct(
    image: np.ndarray,
    rois: list[RoiBox],
    stream: roi3.AESCTRKeyStream,
) -> None:
    h, w = image.shape[:2]
    for box in rois:
        clipped = roi3.clamp_roi_box(box, w, h)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        roi_block = np.ascontiguousarray(image[y1:y2, x1:x2])
        roi_bytes = np.ascontiguousarray(roi_block.reshape(-1), dtype=np.uint8)
        if roi_bytes.size == 0:
            continue
        encrypted_bytes = roi3.ring_feistel_like_mix(roi_bytes, stream)
        image[y1:y2, x1:x2] = encrypted_bytes.reshape(roi_block.shape)


def roi_core_xor_only(image: np.ndarray, ownership_map: np.ndarray, stream: roi3.AESCTRKeyStream) -> None:
    rows, cols, roi_bytes = get_roi_byte_view(image, ownership_map)
    if roi_bytes.size == 0:
        return
    key = stream.read_array(int(roi_bytes.size))
    encrypted = np.bitwise_xor(roi_bytes, key).astype(np.uint8, copy=False)
    apply_roi_bytes(image, ownership_map, encrypted, rows, cols)


def roi_core_mod_add_only(image: np.ndarray, ownership_map: np.ndarray, stream: roi3.AESCTRKeyStream) -> None:
    rows, cols, roi_bytes = get_roi_byte_view(image, ownership_map)
    if roi_bytes.size == 0:
        return
    key = stream.read_array(int(roi_bytes.size))
    encrypted = ((roi_bytes.astype(np.uint16) + key.astype(np.uint16)) & 0xFF).astype(np.uint8)
    apply_roi_bytes(image, ownership_map, encrypted, rows, cols)


def roi_core_old_fisher_yates(image: np.ndarray, ownership_map: np.ndarray, stream: roi3.AESCTRKeyStream) -> None:
    rows, cols, roi_bytes = get_roi_byte_view(image, ownership_map)
    n = int(roi_bytes.size)
    if n == 0:
        return
    perm_bytes = stream.read(max(0, n - 1) * 4)
    perm = roi3.fisher_yates_permutation(n, perm_bytes)
    shuffled = np.ascontiguousarray(roi_bytes[perm], dtype=np.uint8)
    key = stream.read_array(n)
    encrypted = np.bitwise_xor(shuffled, key).astype(np.uint8, copy=False)
    apply_roi_bytes(image, ownership_map, encrypted, rows, cols)

def roi_core_fisher_yates_mod_add(
    image: np.ndarray,
    ownership_map: np.ndarray,
    stream: roi3.AESCTRKeyStream,
) -> None:
    rows, cols, roi_bytes = get_roi_byte_view(image, ownership_map)
    n = int(roi_bytes.size)
    if n == 0:
        return

    perm_bytes = stream.read(max(0, n - 1) * 4)
    perm = roi3.fisher_yates_permutation(n, perm_bytes)
    shuffled = np.ascontiguousarray(roi_bytes[perm], dtype=np.uint8)

    key = stream.read_array(n)
    encrypted = ((shuffled.astype(np.uint16) + key.astype(np.uint16)) & 0xFF).astype(np.uint8)

    apply_roi_bytes(image, ownership_map, encrypted, rows, cols)

def full_image_pixel_fisher_yates(
    image: np.ndarray,
    stream: roi3.AESCTRKeyStream,
    max_bytes: int,
) -> str | None:
    flat = image.reshape(-1)
    n = int(flat.size)
    if n > max_bytes:
        return f"skipped full-image Fisher-Yates because {n} bytes > --max-full-fy-bytes={max_bytes}"
    perm = roi3.fisher_yates_permutation(n, stream.read(max(0, n - 1) * 4))
    shuffled = np.ascontiguousarray(flat[perm], dtype=np.uint8)
    key = stream.read_array(n)
    flat[:] = np.bitwise_xor(shuffled, key)
    return None

def full_image_feistel_core_only(
    image: np.ndarray,
    stream: roi3.AESCTRKeyStream,
) -> str | None:
    flat = image.reshape(-1)
    n = int(flat.size)
    if n == 0:
        return None

    source = np.ascontiguousarray(flat, dtype=np.uint8)
    encrypted = roi3.ring_feistel_like_mix(source, stream)
    flat[:] = encrypted.reshape(-1)
    return None

def ring_feistel_ablation_mix(
    block: np.ndarray,
    stream: roi3.AESCTRKeyStream,
    *,
    use_rotation: bool,
    use_edge_pixel: bool,
    use_branch_exchange: bool,
    use_final_diffusion: bool,
    threshold: int = roi3.ROI_RECURSION_THRESHOLD,
    min_depth: int = roi3.MIN_ROI_RECURSION_DEPTH,
    max_rounds: int = roi3.ROI_RING_MAX_ROUNDS,
    depth: int = 0,
) -> np.ndarray:
    block = np.ascontiguousarray(block, dtype=np.uint8)
    n = int(block.size)
    if n == 0:
        return block.copy()
    if n <= 1 or (n <= threshold and depth >= min_depth):
        leaf_key = stream.read_array(n)
        return ((block.astype(np.uint16) + leaf_key.astype(np.uint16)) & 0xFF).astype(np.uint8)

    split = n // 2
    a_branch = np.ascontiguousarray(block[:split], dtype=np.uint8)
    b_branch = np.ascontiguousarray(block[split:], dtype=np.uint8)
    p = int(a_branch.size)
    q = int(b_branch.size)
    if p == 0 or q == 0:
        leaf_key = stream.read_array(n)
        return ((block.astype(np.uint16) + leaf_key.astype(np.uint16)) & 0xFF).astype(np.uint8)

    direction = stream.read_bit()
    step = 1 + (stream.read_u32() % (p - 1)) if p > 1 else 0
    rounds = 1 + (stream.read_u32() % max(1, int(max_rounds)))

    b_positions = np.arange(q, dtype=np.uint16) & np.uint16(0xFF)
    rotation_amount = 0
    for round_index in range(rounds):
        if use_rotation and p > 1 and step != 0:
            rotation_amount = (rotation_amount + step) % p
        if not use_edge_pixel:
            p_t = 0
        elif p > 1 and rotation_amount != 0:
            if direction == 0:
                p_t = int(a_branch[(p - 1 - rotation_amount) % p])
            else:
                p_t = int(a_branch[rotation_amount % p])
        else:
            p_t = int(a_branch[0])

        pos_mul = int(stream.read(1)[0]) | 1
        pos_add = int(stream.read(1)[0])
        g_key = stream.read_array(q).astype(np.uint16)
        rot_key = stream.read_array(q).astype(np.uint16) & np.uint16(7)
        pos_term = (b_positions * np.uint16(pos_mul) + np.uint16(pos_add + round_index)) & np.uint16(0xFF)
        g_value = (g_key + pos_term + np.uint16(p_t)) & np.uint16(0xFF)
        b_added = (b_branch.astype(np.uint16) + g_value) & np.uint16(0xFF)
        b_branch = (((b_added << rot_key) | (b_added >> ((8 - rot_key) & 7))) & np.uint16(0xFF)).astype(np.uint8)

    if use_rotation and p > 1 and rotation_amount != 0:
        if direction == 0:
            a_branch = np.concatenate((a_branch[-rotation_amount:], a_branch[:-rotation_amount])).astype(np.uint8, copy=False)
        else:
            a_branch = np.concatenate((a_branch[rotation_amount:], a_branch[:rotation_amount])).astype(np.uint8, copy=False)

    if use_final_diffusion:
        a_key = stream.read_array(p)
        b_key = stream.read_array(q)
        a_branch = ((a_branch.astype(np.uint16) + a_key.astype(np.uint16)) & 0xFF).astype(np.uint8)
        b_branch = ((b_branch.astype(np.uint16) + b_key.astype(np.uint16)) & 0xFF).astype(np.uint8)

    if use_branch_exchange:
        left_input, right_input = b_branch, a_branch
    else:
        left_input, right_input = a_branch, b_branch

    left_enc = ring_feistel_ablation_mix(
        left_input,
        stream,
        use_rotation=use_rotation,
        use_edge_pixel=use_edge_pixel,
        use_branch_exchange=use_branch_exchange,
        use_final_diffusion=use_final_diffusion,
        threshold=threshold,
        min_depth=min_depth,
        max_rounds=max_rounds,
        depth=depth + 1,
    )
    right_enc = ring_feistel_ablation_mix(
        right_input,
        stream,
        use_rotation=use_rotation,
        use_edge_pixel=use_edge_pixel,
        use_branch_exchange=use_branch_exchange,
        use_final_diffusion=use_final_diffusion,
        threshold=threshold,
        min_depth=min_depth,
        max_rounds=max_rounds,
        depth=depth + 1,
    )
    return np.concatenate((left_enc, right_enc)).astype(np.uint8, copy=False)


def roi_core_feistel_ablation(
    image: np.ndarray,
    ownership_map: np.ndarray,
    stream: roi3.AESCTRKeyStream,
    *,
    use_rotation: bool,
    use_edge_pixel: bool,
    use_branch_exchange: bool,
    use_final_diffusion: bool,
) -> None:
    rows, cols, roi_bytes = get_roi_byte_view(image, ownership_map)
    if roi_bytes.size == 0:
        return
    encrypted = ring_feistel_ablation_mix(
        roi_bytes,
        stream,
        use_rotation=use_rotation,
        use_edge_pixel=use_edge_pixel,
        use_branch_exchange=use_branch_exchange,
        use_final_diffusion=use_final_diffusion,
    )
    apply_roi_bytes(image, ownership_map, encrypted, rows, cols)


def apply_roi_core(
    image: np.ndarray,
    ownership_map: np.ndarray,
    stream: roi3.AESCTRKeyStream,
    core_name: str,
    max_full_fy_bytes: int,
    rois: list[RoiBox] | None = None,
) -> str | None:
    if core_name == "full":
        roi_core_full(image, ownership_map, stream)
    elif core_name == "no_roi_ownership":
        if rois is None:
            raise ValueError("no_roi_ownership requires the original ROI boxes")
        roi_core_no_ownership_direct(image, rois, stream)
    elif core_name == "xor_only":
        roi_core_xor_only(image, ownership_map, stream)
    elif core_name == "mod_add_only":
        roi_core_mod_add_only(image, ownership_map, stream)
    elif core_name == "old_roi_fisher_yates":
        roi_core_old_fisher_yates(image, ownership_map, stream)
    elif core_name == "fisher_yates_mod_add":
        roi_core_fisher_yates_mod_add(image, ownership_map, stream)
    elif core_name == "full_image_feistel_core":
        return full_image_feistel_core_only(image, stream)
    elif core_name == "no_ring_rotation":
        roi_core_feistel_ablation(
            image,
            ownership_map,
            stream,
            use_rotation=False,
            use_edge_pixel=True,
            use_branch_exchange=True,
            use_final_diffusion=True,
        )
    elif core_name == "no_edge_pixel":
        roi_core_feistel_ablation(
            image,
            ownership_map,
            stream,
            use_rotation=True,
            use_edge_pixel=False,
            use_branch_exchange=True,
            use_final_diffusion=True,
        )
    elif core_name == "no_branch_exchange":
        roi_core_feistel_ablation(
            image,
            ownership_map,
            stream,
            use_rotation=True,
            use_edge_pixel=True,
            use_branch_exchange=False,
            use_final_diffusion=True,
        )
    elif core_name == "no_final_roi_diffusion":
        roi_core_feistel_ablation(
            image,
            ownership_map,
            stream,
            use_rotation=True,
            use_edge_pixel=True,
            use_branch_exchange=True,
            use_final_diffusion=False,
        )
    elif core_name == "full_image_pixel_fisher_yates":
        return full_image_pixel_fisher_yates(image, stream, max_full_fy_bytes)
    else:
        raise ValueError(f"Unsupported variant core: {core_name}")
    return None


def run_pipeline_stages(
    image: np.ndarray,
    key: str,
    rois: list[RoiBox],
    *,
    variant: VariantSpec,
    use_image_hash: bool,
    max_full_fy_bytes: int,
) -> PipelineStages:
    timings: dict[str, float] = {}
    total_start = time.perf_counter()
    original = roi3.normalize_image(image)
    work = original.copy()
    h, w = work.shape[:2]
    channels = 1 if work.ndim == 2 else work.shape[2]
    image_hash = derive_image_hash(work, use_image_hash)

    aes_key, branch_nonces, key_time, key_cached = key_material(key, w, h, channels, image_hash)
    timings["key_derivation"] = key_time
    timings["key_material_cached"] = float(key_cached)

    start = time.perf_counter()
    ownership_map = roi3.build_roi_ownership_map(work.shape, rois)
    roi_mask = ownership_map >= 0
    ownership_eval_time = time.perf_counter() - start
    if variant.core_name == "no_roi_ownership":
        # For this baseline, the map is created only to keep ROI/final metrics comparable.
        # It is not used by the encryption path and is not counted as algorithm time.
        timings["ownership_map"] = 0.0
        timings["roi_mask_for_metrics"] = ownership_eval_time
    else:
        timings["ownership_map"] = ownership_eval_time
        timings["roi_mask_for_metrics"] = 0.0

    start = time.perf_counter()
    skipped = None
    roi_stream = roi3.AESCTRKeyStream(aes_key, branch_nonces["roi"])
    if variant.core_name in {
        "full_image_pixel_fisher_yates",
        "full_image_feistel_core",
    } or np.any(roi_mask):
        skipped = apply_roi_core(
            work,
            ownership_map,
            roi_stream,
            variant.core_name,
            max_full_fy_bytes,
            rois=rois,
        )
    timings["roi_or_full_image_core"] = time.perf_counter() - start
    roi_keystream_bytes = int(roi_stream.bytes_read)
    roi_stage = work.copy()

    row_perm = np.arange(h, dtype=np.int64)
    col_perm = np.arange(w, dtype=np.int64)
    if not variant.skip_global_permutation:
        start = time.perf_counter()
        row_random = roi3.aes_ctr_keystream(aes_key, branch_nonces["global_row"], max(0, h - 1) * 4)
        col_random = roi3.aes_ctr_keystream(aes_key, branch_nonces["global_col"], max(0, w - 1) * 4)
        row_perm = roi3.fisher_yates_permutation(h, row_random)
        col_perm = roi3.fisher_yates_permutation(w, col_random)
        roi3.permutation(work, col_random, row_random)
        timings["global_row_col_permutation"] = time.perf_counter() - start
    else:
        timings["global_row_col_permutation"] = 0.0
    permuted_stage = work.copy()
    final_roi_mask = propagate_mask(roi_mask, row_perm, col_perm)

    if not variant.skip_global_diffusion:
        start = time.perf_counter()
        global_diffusion_key = roi3.aes_ctr_keystream(aes_key, branch_nonces["global_diffusion"], work.size)
        roi3.diffusion(work, global_diffusion_key, 0, 0, w, h)
        timings["global_diffusion"] = time.perf_counter() - start
    else:
        timings["global_diffusion"] = 0.0

    timings["algorithm_without_key_derivation"] = (
        timings["ownership_map"]
        + timings["roi_or_full_image_core"]
        + timings["global_row_col_permutation"]
        + timings["global_diffusion"]
    )
    timings["total"] = time.perf_counter() - total_start - timings.get("roi_mask_for_metrics", 0.0)
    return PipelineStages(
        original=original,
        rois=rois,
        ownership_map=ownership_map,
        roi_mask=roi_mask,
        final_roi_mask=final_roi_mask,
        roi_stage=roi_stage,
        permuted_stage=permuted_stage,
        final_cipher=work.copy(),
        row_perm=row_perm,
        col_perm=col_perm,
        timings=timings,
        roi_keystream_bytes=roi_keystream_bytes,
        skipped=skipped,
    )

def require_nist_deps() -> None:
    if gammaincc is None:
        raise RuntimeError(
            "NIST randomness tests require scipy. "
            "Please install it first, for example: conda install scipy"
        )


def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def chi_square_p_value(df: float, chi_square: float) -> float:
    require_nist_deps()
    return float(gammaincc(df / 2.0, chi_square / 2.0))


def ciphertext_to_bits(image: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(image).reshape(-1)
    return np.unpackbits(data).astype(np.uint8, copy=False)


def nist_frequency_monobit(bits: np.ndarray) -> float:
    n = int(bits.size)
    x = bits.astype(np.int16) * 2 - 1
    s_obs = abs(int(np.sum(x))) / math.sqrt(n)
    return float(math.erfc(s_obs / math.sqrt(2.0)))


def nist_block_frequency(bits: np.ndarray, block_size: int = 128) -> float | None:
    n = int(bits.size)
    block_count = n // block_size
    if block_count <= 0:
        return None
    used = bits[: block_count * block_size].reshape(block_count, block_size)
    proportions = np.mean(used, axis=1)
    chi_square = float(4.0 * block_size * np.sum((proportions - 0.5) ** 2))
    return chi_square_p_value(block_count, chi_square)


def nist_runs(bits: np.ndarray) -> float:
    n = int(bits.size)
    pi = float(np.mean(bits))
    tau = 2.0 / math.sqrt(n)
    if abs(pi - 0.5) >= tau:
        return 0.0
    v_n = 1 + int(np.sum(bits[1:] != bits[:-1]))
    numerator = abs(v_n - 2.0 * n * pi * (1.0 - pi))
    denominator = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    return float(math.erfc(numerator / denominator))


def longest_one_run(block: np.ndarray) -> int:
    best = 0
    current = 0
    for bit in block:
        if int(bit) == 1:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def nist_longest_run_ones(bits: np.ndarray) -> float | None:
    n = int(bits.size)
    if n < 128:
        return None

    if n < 6272:
        block_size = 8
        k = 3
        pi = np.array([0.2148, 0.3672, 0.2305, 0.1875], dtype=np.float64)

        def category(v: int) -> int:
            if v <= 1:
                return 0
            if v == 2:
                return 1
            if v == 3:
                return 2
            return 3

    elif n < 750000:
        block_size = 128
        k = 5
        pi = np.array([0.117403, 0.242955, 0.249363, 0.175177, 0.102701, 0.112400], dtype=np.float64)

        def category(v: int) -> int:
            if v <= 4:
                return 0
            if v == 5:
                return 1
            if v == 6:
                return 2
            if v == 7:
                return 3
            if v == 8:
                return 4
            return 5

    else:
        block_size = 10000
        k = 6
        pi = np.array([0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727], dtype=np.float64)

        def category(v: int) -> int:
            if v <= 10:
                return 0
            if v == 11:
                return 1
            if v == 12:
                return 2
            if v == 13:
                return 3
            if v == 14:
                return 4
            if v == 15:
                return 5
            return 6

    block_count = n // block_size
    if block_count <= 0:
        return None

    counts = np.zeros(len(pi), dtype=np.float64)
    blocks = bits[: block_count * block_size].reshape(block_count, block_size)
    for block in blocks:
        counts[category(longest_one_run(block))] += 1.0

    expected = block_count * pi
    chi_square = float(np.sum((counts - expected) ** 2 / expected))
    return chi_square_p_value(k, chi_square)


def gf2_rank_32(matrix: np.ndarray) -> int:
    mat = matrix.astype(np.uint8, copy=True)
    rows, cols = mat.shape
    rank = 0

    for col in range(cols):
        pivot = None
        for row in range(rank, rows):
            if mat[row, col]:
                pivot = row
                break

        if pivot is None:
            continue

        if pivot != rank:
            mat[[rank, pivot]] = mat[[pivot, rank]]

        for row in range(rows):
            if row != rank and mat[row, col]:
                mat[row] ^= mat[rank]

        rank += 1
        if rank == rows:
            break

    return rank


def nist_binary_matrix_rank(bits: np.ndarray, max_matrices: int = 128) -> float | None:
    matrix_size = 32
    bits_per_matrix = matrix_size * matrix_size
    matrix_count = int(bits.size) // bits_per_matrix
    matrix_count = min(matrix_count, max_matrices)

    if matrix_count <= 0:
        return None

    used = bits[: matrix_count * bits_per_matrix].reshape(matrix_count, matrix_size, matrix_size)
    ranks = [gf2_rank_32(matrix) for matrix in used]

    full_rank = sum(1 for rank in ranks if rank == 32)
    rank_31 = sum(1 for rank in ranks if rank == 31)
    rank_other = matrix_count - full_rank - rank_31

    probabilities = np.array([0.2887880950866024, 0.5775761901732048, 0.1336357147401927], dtype=np.float64)
    observed = np.array([full_rank, rank_31, rank_other], dtype=np.float64)
    expected = matrix_count * probabilities
    chi_square = float(np.sum((observed - expected) ** 2 / expected))
    return chi_square_p_value(2, chi_square)


def nist_dft_spectral(bits: np.ndarray) -> float:
    n = int(bits.size)
    x = bits.astype(np.int16) * 2 - 1
    spectrum = np.fft.fft(x)
    magnitudes = np.abs(spectrum[: n // 2])
    threshold = math.sqrt(math.log(1.0 / 0.05) * n)
    expected_count = 0.95 * n / 2.0
    observed_count = float(np.sum(magnitudes < threshold))
    d = (observed_count - expected_count) / math.sqrt(n * 0.95 * 0.05 / 4.0)
    return float(math.erfc(abs(d) / math.sqrt(2.0)))


def pattern_counts(bits: np.ndarray, m: int) -> np.ndarray:
    n = int(bits.size)
    if m <= 0:
        return np.array([n], dtype=np.float64)

    bits64 = bits.astype(np.int64, copy=False)
    indexes = np.zeros(n, dtype=np.int64)
    for shift in range(m):
        indexes = (indexes << 1) | np.roll(bits64, -shift)

    return np.bincount(indexes, minlength=1 << m).astype(np.float64)


def psi_square(bits: np.ndarray, m: int) -> float:
    if m <= 0:
        return 0.0
    n = float(bits.size)
    counts = pattern_counts(bits, m)
    return float((np.sum(counts * counts) * (2 ** m) / n) - n)


def nist_serial(bits: np.ndarray, m: int = 3) -> tuple[float, float]:
    if m < 3:
        raise ValueError("serial test requires m >= 3")

    psi_m = psi_square(bits, m)
    psi_m1 = psi_square(bits, m - 1)
    psi_m2 = psi_square(bits, m - 2)

    delta1 = psi_m - psi_m1
    delta2 = psi_m - 2.0 * psi_m1 + psi_m2

    p1 = chi_square_p_value(2 ** (m - 2), delta1)
    p2 = chi_square_p_value(2 ** (m - 3), delta2)
    return p1, p2


def approximate_entropy_phi(bits: np.ndarray, m: int) -> float:
    counts = pattern_counts(bits, m)
    probs = counts[counts > 0] / float(bits.size)
    return float(np.sum(probs * np.log(probs)))


def nist_approximate_entropy(bits: np.ndarray, m: int = 2) -> float:
    n = int(bits.size)
    ap_en = approximate_entropy_phi(bits, m) - approximate_entropy_phi(bits, m + 1)
    chi_square = 2.0 * n * (math.log(2.0) - ap_en)
    return chi_square_p_value(2 ** (m - 1), chi_square)


def nist_cumulative_sums(bits: np.ndarray, reverse: bool = False) -> float:
    n = int(bits.size)
    x = bits.astype(np.int16) * 2 - 1
    if reverse:
        x = x[::-1]

    cumulative = np.cumsum(x)
    z = int(np.max(np.abs(cumulative)))
    if z == 0:
        return 1.0

    sqrt_n = math.sqrt(n)

    sum1 = 0.0
    start = int(math.floor((-n / z + 1.0) / 4.0))
    end = int(math.floor((n / z - 1.0) / 4.0))
    for k in range(start, end + 1):
        sum1 += normal_cdf((4 * k + 1) * z / sqrt_n) - normal_cdf((4 * k - 1) * z / sqrt_n)

    sum2 = 0.0
    start = int(math.floor((-n / z - 3.0) / 4.0))
    end = int(math.floor((n / z - 1.0) / 4.0))
    for k in range(start, end + 1):
        sum2 += normal_cdf((4 * k + 3) * z / sqrt_n) - normal_cdf((4 * k + 1) * z / sqrt_n)

    p_value = 1.0 - sum1 + sum2
    return float(min(1.0, max(0.0, p_value)))


def run_nist_subset(
    bits: np.ndarray,
    *,
    alpha: float,
    block_size: int,
    rank_max_matrices: int,
) -> dict[str, dict[str, Any]]:
    require_nist_deps()

    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    results: dict[str, dict[str, Any]] = {}

    tests: list[tuple[str, Callable[[], float | None]]] = [
        ("frequency_monobit", lambda: nist_frequency_monobit(bits)),
        ("block_frequency", lambda: nist_block_frequency(bits, block_size)),
        ("runs", lambda: nist_runs(bits)),
        ("longest_run_ones", lambda: nist_longest_run_ones(bits)),
        ("binary_matrix_rank", lambda: nist_binary_matrix_rank(bits, rank_max_matrices)),
        ("dft_spectral", lambda: nist_dft_spectral(bits)),
        ("approximate_entropy", lambda: nist_approximate_entropy(bits, m=2)),
        ("cumulative_sums_forward", lambda: nist_cumulative_sums(bits, reverse=False)),
        ("cumulative_sums_backward", lambda: nist_cumulative_sums(bits, reverse=True)),
    ]

    for name, fn in tests:
        try:
            p_value = fn()
        except Exception as exc:
            results[name] = {
                "p_value": float("nan"),
                "passed": False,
                "skipped": True,
                "reason": str(exc),
            }
            continue

        if p_value is None or not math.isfinite(float(p_value)):
            results[name] = {
                "p_value": float("nan"),
                "passed": False,
                "skipped": True,
                "reason": "insufficient bit length",
            }
            continue

        p_value = float(p_value)
        results[name] = {
            "p_value": p_value,
            "passed": bool(p_value >= alpha),
            "skipped": False,
            "reason": "",
        }

    try:
        serial_p1, serial_p2 = nist_serial(bits, m=3)
        results["serial_p1"] = {
            "p_value": float(serial_p1),
            "passed": bool(serial_p1 >= alpha),
            "skipped": False,
            "reason": "",
        }
        results["serial_p2"] = {
            "p_value": float(serial_p2),
            "passed": bool(serial_p2 >= alpha),
            "skipped": False,
            "reason": "",
        }
    except Exception as exc:
        results["serial_p1"] = {
            "p_value": float("nan"),
            "passed": False,
            "skipped": True,
            "reason": str(exc),
        }
        results["serial_p2"] = {
            "p_value": float("nan"),
            "passed": False,
            "skipped": True,
            "reason": str(exc),
        }

    return results


def flatten_nist_results(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    row: dict[str, Any] = {}

    p_values: list[float] = []
    pass_count = 0
    test_count = 0

    for name in DEFAULT_NIST_TEST_NAMES:
        item = results.get(name, {})
        p_value = item.get("p_value", float("nan"))
        skipped = bool(item.get("skipped", True))
        passed = bool(item.get("passed", False))

        row[f"{name}_p_value"] = p_value
        row[f"{name}_pass"] = int(passed and not skipped)
        row[f"{name}_skipped"] = int(skipped)

        if not skipped and isinstance(p_value, (int, float)) and math.isfinite(float(p_value)):
            p_values.append(float(p_value))
            test_count += 1
            pass_count += int(passed)

    row["test_count"] = test_count
    row["pass_count"] = pass_count
    row["pass_rate"] = float(pass_count / test_count) if test_count else float("nan")
    row["mean_p_value"] = float(np.mean(p_values)) if p_values else float("nan")
    row["min_p_value"] = float(np.min(p_values)) if p_values else float("nan")
    row["all_pass"] = int(test_count > 0 and pass_count == test_count)

    return row


def append_nist_average_rows(rows: list[dict[str, Any]], variant_keys: list[str]) -> list[dict[str, Any]]:
    out = list(rows)
    non_numeric = {"image", "variant_key", "source_path", "roi_source", "skipped_reason"}

    for variant_key in variant_keys:
        group = [
            row for row in rows
            if row.get("variant_key") == variant_key and row.get("image") != "AVERAGE"
        ]

        avg_row: dict[str, Any] = {
            "image": "AVERAGE",
            "variant_key": variant_key,
            "source_path": "",
            "roi_source": "",
            "skipped_reason": "",
        }

        keys: list[str] = []
        for row in group:
            for key in row:
                if key not in keys and key not in non_numeric:
                    keys.append(key)

        for key in keys:
            values: list[float] = []
            for row in group:
                value = row.get(key)
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number):
                    values.append(number)
            avg_row[key] = float(np.mean(values)) if values else float("nan")

        out.append(avg_row)

    return out


def run_nist_randomness_batch(args: argparse.Namespace) -> dict[str, Any]:
    require_nist_deps()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    args.classes = parse_classes(args.classes)
    args.sample_count = int(args.nist_sample_count)
    args.random_sample = True

    variant_keys = parse_variant_keys(args.nist_variants)
    images = choose_images(args)

    model = None
    yolo_warning = None
    if args.roi_source == "yolo":
        model, yolo_warning = load_yolo_if_needed(args)
        if yolo_warning:
            print(yolo_warning)

    rows: list[dict[str, Any]] = []

    for image_index, image_path in enumerate(images, start=1):
        print(f"[{image_index}/{len(images)}] NIST randomness test on {image_path.name}")

        image = load_and_resize(image_path, args.max_side)
        rois, roi_source, yolo_stats = resolve_rois(image, args, model)

        if not rois and args.roi_source != "none":
            rois = center_roi_for_ratio(image.shape, args.fallback_roi_ratio)
            roi_source = "synthetic_empty_roi_fallback"

        for variant_key in variant_keys:
            variant = VARIANT_SPECS[variant_key]

            stages = run_pipeline_stages(
                image,
                args.key,
                rois,
                variant=variant,
                use_image_hash=not args.no_image_hash,
                max_full_fy_bytes=args.max_full_fy_bytes,
            )

            bits = ciphertext_to_bits(stages.final_cipher)
            original_bit_length = int(bits.size)

            if args.nist_max_bits > 0 and bits.size > args.nist_max_bits:
                bits = bits[: args.nist_max_bits]

            used_bit_length = int(bits.size)

            row: dict[str, Any] = {
                "image": image_path.name,
                "variant_key": variant_key,
                "source_path": str(image_path.resolve()),
                "roi_source": roi_source,
                "original_bit_length": original_bit_length,
                "used_bit_length": used_bit_length,
                "alpha": args.nist_alpha,
                "skipped_reason": "",
            }

            if stages.skipped:
                row["skipped_reason"] = stages.skipped

            if used_bit_length < args.nist_min_bits:
                row["skipped_reason"] = (
                    f"bitstream too short: {used_bit_length} < {args.nist_min_bits}"
                )
                for name in DEFAULT_NIST_TEST_NAMES:
                    row[f"{name}_p_value"] = float("nan")
                    row[f"{name}_pass"] = 0
                    row[f"{name}_skipped"] = 1
                row["test_count"] = 0
                row["pass_count"] = 0
                row["pass_rate"] = float("nan")
                row["mean_p_value"] = float("nan")
                row["min_p_value"] = float("nan")
                row["all_pass"] = 0
            else:
                results = run_nist_subset(
                    bits,
                    alpha=args.nist_alpha,
                    block_size=args.nist_block_size,
                    rank_max_matrices=args.nist_rank_max_matrices,
                )
                row.update(flatten_nist_results(results))

            rows.append(row)

    rows = append_nist_average_rows(rows, variant_keys)

    csv_path = out_dir / "nist_randomness_100_table.csv"
    write_csv(csv_path, rows)

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "nist_randomness_batch",
        "sample_count": len(images),
        "variants": variant_keys,
        "alpha": args.nist_alpha,
        "min_bits": args.nist_min_bits,
        "max_bits": args.nist_max_bits,
        "tests": DEFAULT_NIST_TEST_NAMES,
        "outputs": {
            "nist_randomness_csv": str(csv_path.resolve()),
        },
    }

    write_json(out_dir / "nist_randomness_summary.json", summary)
    return summary

def one_bit_key_variant(key: str) -> str:
    encoded = bytearray(key.encode("utf-8"))
    for byte_index in range(len(encoded)):
        for bit_index in range(8):
            candidate = encoded.copy()
            candidate[byte_index] ^= 1 << bit_index
            try:
                text = bytes(candidate).decode("utf-8")
            except UnicodeDecodeError:
                continue
            if text != key and text.encode("utf-8") == bytes(candidate) and all(ch.isprintable() for ch in text):
                return text
    return key + "+"


def change_one_roi_pixel(image: np.ndarray, rois: list[RoiBox]) -> np.ndarray:
    changed = image.copy()
    ownership = roi3.build_roi_ownership_map(changed.shape, rois)
    rows, cols = np.nonzero(ownership >= 0)
    if rows.size == 0:
        row = changed.shape[0] // 2
        col = changed.shape[1] // 2
    else:
        row = int(rows[0])
        col = int(cols[0])
    if changed.ndim == 2:
        changed[row, col] = (int(changed[row, col]) + 1) % 256
    else:
        changed[row, col, 0] = (int(changed[row, col, 0]) + 1) % 256
    return changed


def summarize_image_metrics(image: np.ndarray, sample_count: int, rng: np.random.Generator) -> dict[str, Any]:
    corr = adjacent_correlation(image, sample_count, rng)
    return {
        "entropy": image_entropy(image),
        "chi_square": image_chi_square(image),
        "correlation": corr,
        "correlation_mean_abs": finite_mean_abs_from_corr(corr),
    }


def summarize_masked_metrics(
    image: np.ndarray,
    mask: np.ndarray,
    sample_count: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    corr = masked_adjacent_correlation(image, mask, sample_count, rng)
    return {
        "pixel_count": int(np.count_nonzero(mask)),
        "entropy": masked_entropy(image, mask),
        "chi_square": masked_chi_square(image, mask),
        "correlation": corr,
        "correlation_mean_abs": finite_mean_abs_from_corr(corr),
    }


def experiment3_roi_specific(
    image_name: str,
    image: np.ndarray,
    rois: list[RoiBox],
    yolo_before_stats: dict[str, Any],
    model: Any | None,
    args: argparse.Namespace,
    out_dir: Path,
    variant_key: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if variant_key not in VARIANT_SPECS:
        raise ValueError(f"Unknown variant {variant_key!r}. Available: {', '.join(VARIANT_SPECS)}")

    variant = VARIANT_SPECS[variant_key]

    # 每个 variant 单独一个子目录，避免互相覆盖
    exp_dir = out_dir / "experiment3_roi_specific" / Path(image_name).stem / variant_key

    stages = run_pipeline_stages(
        image,
        args.key,
        rois,
        variant=variant,
        use_image_hash=not args.no_image_hash,
        max_full_fy_bytes=args.max_full_fy_bytes,
    )

    # 如果 full_image_pixel_fisher_yates 因图像太大被跳过，这里记录后直接返回
    if stages.skipped is not None:
        metrics = {
            "image": image_name,
            "variant_key": variant.key,
            "variant": variant.label,
            "description": variant.description,
            "status": "skipped",
            "reason": stages.skipped,
            "shape": stages.original.shape,
            "roi_count": len(stages.rois),
            "rois": stages.rois,
        }
        write_json(exp_dir / "metrics.json", metrics)
        rows = [
            {
                "image": image_name,
                "variant_key": variant.key,
                "variant": variant.label,
                "status": "skipped",
                "reason": stages.skipped,
            }
        ]
        return metrics, rows

    # 保存该 variant 的全过程图片
    save_image(exp_dir / "00_original.png", stages.original)
    save_image(exp_dir / "01_roi_boxes.png", draw_boxes(stages.original, stages.rois))
    save_image(exp_dir / "02_roi_mask.png", mask_to_bgr(stages.roi_mask))
    save_image(exp_dir / "03_roi_only_encrypted.png", stages.roi_stage)
    save_image(exp_dir / "04_row_col_permuted.png", stages.permuted_stage)
    save_image(exp_dir / "05_final_cipher.png", stages.final_cipher)
    save_image(exp_dir / "06_final_roi_mask_after_permutation.png", mask_to_bgr(stages.final_roi_mask))

    # 额外保存 ownership map，可帮助检查重叠 ROI 和归属关系
    save_image(exp_dir / "02b_ownership_map.png", ownership_to_color(stages.ownership_map))
    np.save(exp_dir / "02b_ownership_map.npy", stages.ownership_map)

    metric_rng = np.random.default_rng(args.seed + 301)
    roi_npcr, roi_uaci = masked_npcr_uaci(stages.original, stages.roi_stage, stages.roi_mask)
    final_npcr, final_uaci = npcr_uaci(stages.original, stages.final_cipher)

    roi_metrics = summarize_masked_metrics(
        stages.roi_stage,
        stages.roi_mask,
        args.correlation_samples,
        metric_rng,
    )

    final_roi_metrics = summarize_masked_metrics(
        stages.final_cipher,
        stages.final_roi_mask,
        args.correlation_samples,
        metric_rng,
    )

    non_roi_mask = ~stages.final_roi_mask
    final_non_roi_metrics = summarize_masked_metrics(
        stages.final_cipher,
        non_roi_mask,
        args.correlation_samples,
        metric_rng,
    )

    final_whole_metrics = summarize_image_metrics(
        stages.final_cipher,
        args.correlation_samples,
        metric_rng,
    )

    _, yolo_after_stats = (
        [],
        {"count": None, "mean_confidence": None, "max_confidence": None, "classes": []},
    )
    if model is not None and not args.skip_yolo_check:
        _, yolo_after_stats = yolo_detection_stats(
            model,
            stages.final_cipher,
            args.confidence,
            args.classes,
        )

    plot_path = plot_region_histograms(
        [
            (f"{variant_key}: Original ROI", stages.original, stages.roi_mask),
            (f"{variant_key}: ROI stage encrypted ROI", stages.roi_stage, stages.roi_mask),
            (f"{variant_key}: Final cipher ROI-origin pixels", stages.final_cipher, stages.final_roi_mask),
            (f"{variant_key}: Final cipher non-ROI-origin pixels", stages.final_cipher, non_roi_mask),
        ],
        exp_dir / "histogram_roi_regions.png",
    )

    total_pixels = stages.original.shape[0] * stages.original.shape[1]
    roi_pixels = int(np.count_nonzero(stages.roi_mask))

    metrics = {
        "image": image_name,
        "variant_key": variant.key,
        "variant": variant.label,
        "description": variant.description,
        "status": "ok",
        "shape": stages.original.shape,
        "roi_count": len(stages.rois),
        "rois": stages.rois,
        "roi_pixels": roi_pixels,
        "roi_ratio": roi_pixels / float(total_pixels) if total_pixels else float("nan"),
        "roi_stage_npcr_percent": roi_npcr,
        "roi_stage_uaci_percent": roi_uaci,
        "final_npcr_percent": final_npcr,
        "final_uaci_percent": final_uaci,
        "roi_stage_metrics": roi_metrics,
        "final_roi_origin_metrics": final_roi_metrics,
        "final_non_roi_origin_metrics": final_non_roi_metrics,
        "final_whole_metrics": final_whole_metrics,
        "timings": stages.timings,
        "roi_keystream_bytes": stages.roi_keystream_bytes,
        "yolo_before": yolo_before_stats,
        "yolo_after_final_cipher": yolo_after_stats,
        "histogram_plot": plot_path,
        "output_dir": str(exp_dir.resolve()),
    }
    write_json(exp_dir / "metrics.json", metrics)

    rows = [
        {
            "image": image_name,
            "variant_key": variant.key,
            "variant": variant.label,
            "description": variant.description,
            "status": "ok",
            "roi_count": len(stages.rois),
            "roi_pixels": roi_pixels,
            "roi_ratio": metrics["roi_ratio"],
            "roi_stage_npcr_percent": roi_npcr,
            "roi_stage_uaci_percent": roi_uaci,
            "roi_stage_entropy_mean": roi_metrics["entropy"]["mean"],
            "roi_stage_chi_square_mean": roi_metrics["chi_square"]["mean"],
            **corr_hvd_fields("roi_stage", roi_metrics),
            "final_roi_entropy_mean": final_roi_metrics["entropy"]["mean"],
            "final_roi_chi_square_mean": final_roi_metrics["chi_square"]["mean"],
            **corr_hvd_fields("final_roi", final_roi_metrics),
            "final_non_roi_entropy_mean": final_non_roi_metrics["entropy"]["mean"],
            "final_non_roi_chi_square_mean": final_non_roi_metrics["chi_square"]["mean"],
            **corr_hvd_fields("final_non_roi", final_non_roi_metrics),
            "final_entropy_mean": final_whole_metrics["entropy"]["mean"],
            "final_chi_square_mean": final_whole_metrics["chi_square"]["mean"],
            **corr_hvd_fields("final", final_whole_metrics),
            "final_npcr_percent": final_npcr,
            "final_uaci_percent": final_uaci,
            "roi_core_ms": stages.timings["roi_or_full_image_core"] * 1000.0,
            "global_permutation_ms": stages.timings["global_row_col_permutation"] * 1000.0,
            "global_diffusion_ms": stages.timings["global_diffusion"] * 1000.0,
            "algorithm_without_key_ms": stages.timings["algorithm_without_key_derivation"] * 1000.0,
            "total_ms": stages.timings["total"] * 1000.0,
            "roi_keystream_bytes": stages.roi_keystream_bytes,
            "yolo_before_count": yolo_before_stats.get("count"),
            "yolo_after_count": yolo_after_stats.get("count"),
            "yolo_before_max_conf": yolo_before_stats.get("max_confidence"),
            "yolo_after_max_conf": yolo_after_stats.get("max_confidence"),
            "output_dir": str(exp_dir.resolve()),
        }
    ]
    return metrics, rows


def experiment3_roi_ratio_sweep(
    image_name: str,
    image: np.ndarray,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    metric_rng = np.random.default_rng(args.seed + 333)
    for ratio in args.ratios:
        rois = center_roi_for_ratio(image.shape, ratio)
        stages = run_pipeline_stages(
            image,
            args.key,
            rois,
            variant=VARIANT_SPECS["full"],
            use_image_hash=not args.no_image_hash,
            max_full_fy_bytes=args.max_full_fy_bytes,
        )
        roi_npcr, roi_uaci = masked_npcr_uaci(stages.original, stages.roi_stage, stages.roi_mask)
        final_npcr, final_uaci = npcr_uaci(stages.original, stages.final_cipher)
        roi_metrics = summarize_masked_metrics(stages.roi_stage, stages.roi_mask, args.correlation_samples, metric_rng)
        final_metrics = summarize_image_metrics(stages.final_cipher, args.correlation_samples, metric_rng)
        rows.append(
            {
                "image": image_name,
                "target_roi_ratio": ratio,
                "actual_roi_ratio": float(np.count_nonzero(stages.roi_mask) / stages.roi_mask.size),
                "roi_count": len(stages.rois),
                "roi_stage_npcr_percent": roi_npcr,
                "roi_stage_uaci_percent": roi_uaci,
                "roi_stage_entropy_mean": roi_metrics["entropy"]["mean"],
                "roi_stage_chi_square_mean": roi_metrics["chi_square"]["mean"],
                **corr_hvd_fields("roi_stage", roi_metrics),
                "final_npcr_percent": final_npcr,
                "final_uaci_percent": final_uaci,
                "final_entropy_mean": final_metrics["entropy"]["mean"],
                "final_chi_square_mean": final_metrics["chi_square"]["mean"],
                **corr_hvd_fields("final", final_metrics),
                "key_derivation_ms": stages.timings["key_derivation"] * 1000.0,
                "ownership_map_ms": stages.timings["ownership_map"] * 1000.0,
                "roi_core_ms": stages.timings["roi_or_full_image_core"] * 1000.0,
                "global_permutation_ms": stages.timings["global_row_col_permutation"] * 1000.0,
                "global_diffusion_ms": stages.timings["global_diffusion"] * 1000.0,
                "algorithm_without_key_ms": stages.timings["algorithm_without_key_derivation"] * 1000.0,
                "total_ms": stages.timings["total"] * 1000.0,
            }
        )
    return rows


def overlap_boxes(image_shape: tuple[int, ...], overlap: float, count: int = 5) -> list[RoiBox]:
    h, w = image_shape[:2]
    count = max(2, count)
    box_w = max(2, int(round(w * 0.18)))
    box_h = max(2, int(round(h * 0.35)))
    step = max(1, int(round(box_w * (1.0 - float(np.clip(overlap, 0.0, 0.95))))))
    total_width = box_w + step * (count - 1)
    x0 = max(0, min(w - box_w, (w - total_width) // 2))
    y1 = max(0, (h - box_h) // 2)
    boxes: list[RoiBox] = []
    for idx in range(count):
        x1 = min(max(0, x0 + idx * step), max(0, w - box_w))
        boxes.append((x1, y1, min(w, x1 + box_w), min(h, y1 + box_h)))
    return boxes


def coverage_count_map(image_shape: tuple[int, ...], rois: Iterable[RoiBox]) -> np.ndarray:
    h, w = image_shape[:2]
    counts = np.zeros((h, w), dtype=np.int16)
    for box in rois:
        clipped = roi3.clamp_roi_box(box, w, h)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        counts[y1:y2, x1:x2] += 1
    return counts

def box_mask(image_shape: tuple[int, ...], box: RoiBox) -> np.ndarray:
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    clipped = roi3.clamp_roi_box(box, w, h)
    if clipped is None:
        return mask
    x1, y1, x2, y2 = clipped
    mask[y1:y2, x1:x2] = True
    return mask


def box_area(box: RoiBox) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_contains(outer: RoiBox, inner: RoiBox) -> bool:
    ox1, oy1, ox2, oy2 = outer
    ix1, iy1, ix2, iy2 = inner
    return ox1 <= ix1 and oy1 <= iy1 and ox2 >= ix2 and oy2 >= iy2


def containment_test_boxes(image_shape: tuple[int, ...], *, inner_first: bool) -> list[RoiBox]:
    h, w = image_shape[:2]
    outer = (
        int(w * 0.20),
        int(h * 0.20),
        int(w * 0.80),
        int(h * 0.80),
    )
    inner = (
        int(w * 0.35),
        int(h * 0.35),
        int(w * 0.65),
        int(h * 0.65),
    )
    return [inner, outer] if inner_first else [outer, inner]


def priority_expected_ownership(
    image_shape: tuple[int, ...],
    rois: list[RoiBox],
) -> np.ndarray:
    h, w = image_shape[:2]
    expected = np.full((h, w), -1, dtype=np.int32)

    for roi_id, box in enumerate(rois):
        clipped = roi3.clamp_roi_box(box, w, h)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        area = expected[y1:y2, x1:x2]
        area[area < 0] = roi_id

    return expected


def expected_remaining_pixels_by_roi(
    image_shape: tuple[int, ...],
    rois: list[RoiBox],
) -> list[int]:
    h, w = image_shape[:2]
    claimed = np.zeros((h, w), dtype=bool)
    remaining_counts: list[int] = []

    for box in rois:
        mask = box_mask(image_shape, box)
        remaining = mask & ~claimed
        remaining_counts.append(int(np.count_nonzero(remaining)))
        claimed |= mask

    return remaining_counts


def omega_reconstruction_error(ownership: np.ndarray) -> int:
    rows, cols = np.nonzero(ownership >= 0)
    reconstructed = np.zeros_like(ownership, dtype=bool)
    reconstructed[rows, cols] = True
    return int(np.count_nonzero(reconstructed != (ownership >= 0)))


def ownership_map_metrics_for_rois(
    *,
    image_name: str,
    image_shape: tuple[int, ...],
    rois: list[RoiBox],
    case_name: str,
    target_overlap_percent: float | None,
    exp_dir: Path,
) -> dict[str, Any]:
    h, w = image_shape[:2]
    channels = 1 if len(image_shape) == 2 else image_shape[2]

    start = time.perf_counter()
    ownership = roi3.build_roi_ownership_map(image_shape, rois)
    map_ms = (time.perf_counter() - start) * 1000.0

    coverage = coverage_count_map(image_shape, rois)
    union_mask = coverage > 0
    ownership_mask = ownership >= 0

    union_pixels = int(np.count_nonzero(union_mask))
    ownership_pixels = int(np.count_nonzero(ownership_mask))
    naive_pixel_writes = int(np.sum(coverage))
    duplicate_processing_pixels = int(max(0, naive_pixel_writes - union_pixels))
    conflict_pixels_without_ownership = int(np.count_nonzero(coverage > 1))
    max_parallel_writers_without_ownership = int(np.max(coverage)) if coverage.size else 0

    intersection = int(np.count_nonzero(union_mask & ownership_mask))
    mask_union = int(np.count_nonzero(union_mask | ownership_mask))
    mask_iou = float(intersection / mask_union) if mask_union else 1.0

    expected = priority_expected_ownership(image_shape, rois)
    priority_violation_pixels = int(np.count_nonzero(expected != ownership))

    expected_remaining = expected_remaining_pixels_by_roi(image_shape, rois)
    assigned_by_owner = [
        int(np.count_nonzero(ownership == roi_id))
        for roi_id in range(len(rois))
    ]
    fragment_error_pixels = int(
        sum(abs(a - e) for a, e in zip(assigned_by_owner, expected_remaining))
    )
    fragment_preservation_ratio = (
        100.0 * (1.0 - fragment_error_pixels / union_pixels)
        if union_pixels
        else 100.0
    )

    contained_pair_count = 0
    for i, a in enumerate(rois):
        for j, b in enumerate(rois):
            if i != j and box_contains(a, b):
                contained_pair_count += 1

    fully_swallowed_roi_count = int(
        sum(
            1
            for roi_id, expected_count in enumerate(expected_remaining)
            if expected_count == 0 and box_area(rois[roi_id]) > 0
        )
    )

    exp_dir.mkdir(parents=True, exist_ok=True)
    safe_case = case_name.replace("/", "_").replace(" ", "_")
    save_image(exp_dir / f"{safe_case}_union_mask.png", mask_to_bgr(union_mask))
    save_image(exp_dir / f"{safe_case}_ownership_map.png", ownership_to_color(ownership))

    coverage_vis = np.clip(coverage.astype(np.int32) * 80, 0, 255).astype(np.uint8)
    save_image(exp_dir / f"{safe_case}_coverage_count.png", cv2.cvtColor(coverage_vis, cv2.COLOR_GRAY2BGR))

    return {
        "image": image_name,
        "case": case_name,
        "target_overlap_percent": target_overlap_percent if target_overlap_percent is not None else "",
        "box_count": len(rois),
        "image_width": w,
        "image_height": h,
        "channels": channels,

        # ROI mask / scope consistency
        "union_roi_pixels": union_pixels,
        "ownership_pixels": ownership_pixels,
        "coverage_ratio_percent": (ownership_pixels / union_pixels * 100.0) if union_pixels else 100.0,
        "mask_iou_ownership_vs_union": mask_iou,

        # ordinary mask limitation
        "union_mask_preserves_owner_id": False,
        "ownership_map_preserves_owner_id": True,

        # duplicate processing / write conflict
        "naive_pixel_writes": naive_pixel_writes,
        "ownership_pixel_writes": ownership_pixels,
        "duplicate_processing_pixels": duplicate_processing_pixels,
        "duplicate_processing_percent_of_naive": (
            duplicate_processing_pixels / naive_pixel_writes * 100.0
        ) if naive_pixel_writes else 0.0,
        "conflict_pixels_without_ownership": conflict_pixels_without_ownership,
        "conflict_pixel_percent_of_union": (
            conflict_pixels_without_ownership / union_pixels * 100.0
        ) if union_pixels else 0.0,
        "max_parallel_writers_without_ownership": max_parallel_writers_without_ownership,
        "conflict_pixels_with_ownership_map": 0,

        # byte-level rough workload saving
        "naive_roi_bytes": naive_pixel_writes * channels,
        "ownership_roi_bytes": ownership_pixels * channels,
        "duplicate_roi_bytes_avoided": duplicate_processing_pixels * channels,

        # deterministic priority and extraction consistency
        "priority_violation_pixels": priority_violation_pixels,
        "fragment_error_pixels": fragment_error_pixels,
        "fragment_preservation_ratio_percent": fragment_preservation_ratio,
        "omega_reconstruction_error_pixels": omega_reconstruction_error(ownership),

        # containment sanity
        "contained_pair_count": contained_pair_count,
        "fully_swallowed_roi_count": fully_swallowed_roi_count,

        # overhead
        "map_construction_ms": map_ms,

        # debug
        "assigned_pixels_by_owner": assigned_by_owner,
        "expected_remaining_pixels_by_roi": expected_remaining,
        "roi_boxes": rois,
    }


def experiment4_ownership_map(
    image_name: str,
    image: np.ndarray,
    args: argparse.Namespace,
    out_dir: Path,
    real_rois: list[RoiBox] | None = None,
) -> list[dict[str, Any]]:
    exp_dir = out_dir / "experiment4_ownership_map" / Path(image_name).stem
    rows: list[dict[str, Any]] = []

    # Case 0: 真实检测框，验证真实 YOLO ROI 下普通 mask 和 Ownership Map 的差异
    if real_rois:
        rows.append(
            ownership_map_metrics_for_rois(
                image_name=image_name,
                image_shape=image.shape,
                rois=real_rois,
                case_name="real_detected_rois",
                target_overlap_percent=None,
                exp_dir=exp_dir,
            )
        )

    # Case 1: 完全包含，外框优先
    rows.append(
        ownership_map_metrics_for_rois(
            image_name=image_name,
            image_shape=image.shape,
            rois=containment_test_boxes(image.shape, inner_first=False),
            case_name="containment_outer_first",
            target_overlap_percent=None,
            exp_dir=exp_dir,
        )
    )

    # Case 2: 完全包含，内框优先
    rows.append(
        ownership_map_metrics_for_rois(
            image_name=image_name,
            image_shape=image.shape,
            rois=containment_test_boxes(image.shape, inner_first=True),
            case_name="containment_inner_first",
            target_overlap_percent=None,
            exp_dir=exp_dir,
        )
    )

    # Case 3: 0%、20%、40%、60%、80% 重叠压力测试
    for overlap in args.overlaps:
        rois = overlap_boxes(image.shape, overlap, args.overlap_box_count)
        rows.append(
            ownership_map_metrics_for_rois(
                image_name=image_name,
                image_shape=image.shape,
                rois=rois,
                case_name=f"synthetic_overlap_{int(round(overlap * 100)):02d}",
                target_overlap_percent=overlap * 100.0,
                exp_dir=exp_dir,
            )
        )

    return rows


def experiment5_algorithm_ablation(
    image_name: str,
    image: np.ndarray,
    rois: list[RoiBox],
    args: argparse.Namespace,
    out_dir: Path,
) -> list[dict[str, Any]]:
    exp_dir = out_dir / "experiment5_algorithm_ablation" / Path(image_name).stem
    rows: list[dict[str, Any]] = []
    metric_rng = np.random.default_rng(args.seed + 501)
    key2 = one_bit_key_variant(args.key)
    changed = change_one_roi_pixel(image, rois)
    variant_keys = getattr(args, "variant_keys", parse_variant_keys(args.variants))

    for variant_key in variant_keys:
        if variant_key not in VARIANT_SPECS:
            raise ValueError(f"Unknown variant {variant_key!r}. Available: {', '.join(VARIANT_SPECS)}")
        spec = VARIANT_SPECS[variant_key]
        stages = run_pipeline_stages(
            image,
            args.key,
            rois,
            variant=spec,
            use_image_hash=args.ablation_use_image_hash,
            max_full_fy_bytes=args.max_full_fy_bytes,
        )
        if stages.skipped is not None:
            rows.append(
                {
                    "image": image_name,
                    "variant": spec.label,
                    "status": "skipped",
                    "reason": stages.skipped,
                }
            )
            continue

        changed_stages = run_pipeline_stages(
            changed,
            args.key,
            rois,
            variant=spec,
            use_image_hash=args.ablation_use_image_hash,
            max_full_fy_bytes=args.max_full_fy_bytes,
        )
        key_stages = run_pipeline_stages(
            image,
            key2,
            rois,
            variant=spec,
            use_image_hash=args.ablation_use_image_hash,
            max_full_fy_bytes=args.max_full_fy_bytes,
        )

        roi_stage_npcr, roi_stage_uaci = masked_npcr_uaci(stages.original, stages.roi_stage, stages.roi_mask)
        final_npcr, final_uaci = npcr_uaci(stages.original, stages.final_cipher)
        plain_npcr, plain_uaci = npcr_uaci(stages.final_cipher, changed_stages.final_cipher)
        key_npcr, key_uaci = npcr_uaci(stages.final_cipher, key_stages.final_cipher)
        final_metrics = summarize_image_metrics(stages.final_cipher, args.correlation_samples, metric_rng)
        roi_metrics = summarize_masked_metrics(stages.roi_stage, stages.roi_mask, args.correlation_samples, metric_rng)

        if args.save_ablation_images:
            save_image(exp_dir / f"{variant_key}.png", stages.final_cipher)

        row = {
            "image": image_name,
            "variant_key": spec.key,
            "variant": spec.label,
            "description": spec.description,
            "status": "ok",
            "ablation_image_hash_enabled": args.ablation_use_image_hash,
            "roi_ownership_enabled": spec.core_name != "no_roi_ownership",
            "roi_count": len(rois),
            "roi_ratio": float(np.count_nonzero(stages.roi_mask) / stages.roi_mask.size),
            "roi_stage_npcr_percent": roi_stage_npcr,
            "roi_stage_uaci_percent": roi_stage_uaci,
            "roi_stage_entropy_mean": roi_metrics["entropy"]["mean"],
            "roi_stage_chi_square_mean": roi_metrics["chi_square"]["mean"],
            **corr_hvd_fields("roi_stage", roi_metrics),
            "final_npcr_percent": final_npcr,
            "final_uaci_percent": final_uaci,
            "final_entropy_mean": final_metrics["entropy"]["mean"],
            "final_chi_square_mean": final_metrics["chi_square"]["mean"],
            **corr_hvd_fields("final", final_metrics),
            "plaintext_sensitivity_npcr_percent": plain_npcr,
            "plaintext_sensitivity_uaci_percent": plain_uaci,
            "key_sensitivity_npcr_percent": key_npcr,
            "key_sensitivity_uaci_percent": key_uaci,
            "key_variant": key2,
            "key_derivation_ms": stages.timings["key_derivation"] * 1000.0,
            "ownership_map_ms": stages.timings["ownership_map"] * 1000.0,
            "roi_or_full_image_core_ms": stages.timings["roi_or_full_image_core"] * 1000.0,
            "global_permutation_ms": stages.timings["global_row_col_permutation"] * 1000.0,
            "global_diffusion_ms": stages.timings["global_diffusion"] * 1000.0,
            "algorithm_without_key_ms": stages.timings["algorithm_without_key_derivation"] * 1000.0,
            "total_ms": stages.timings["total"] * 1000.0,
            "roi_keystream_bytes": stages.roi_keystream_bytes,
        }
        rows.append(row)
    return rows

def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def append_average_rows_by_variant(
    rows: list[dict[str, Any]],
    variant_keys: list[str],
) -> list[dict[str, Any]]:
    out = list(rows)
    metric_columns = BATCH50_TABLE_COLUMNS[2:]

    for variant_key in variant_keys:
        variant_rows = [
            row for row in rows
            if row.get("variant_key") == variant_key and row.get("image") != "AVERAGE"
        ]

        avg_row: dict[str, Any] = {
            "image": "AVERAGE",
            "variant_key": variant_key,
        }

        for col in metric_columns:
            values = [
                number for number in (_finite_float(row.get(col)) for row in variant_rows)
                if number is not None
            ]
            avg_row[col] = float(np.mean(values)) if values else float("nan")

        out.append(avg_row)

    return out


def run_batch50_variant_table_only(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    args.classes = parse_classes(args.classes)
    args.variant_keys = list(BATCH50_VARIANTS)
    args.variants = ",".join(args.variant_keys)

    # 这个模式固定为：随机抽 50 张 train2017 图片
    args.sample_count = 50
    args.random_sample = True

    # 防止误保存中间图，只输出一张 CSV 表
    args.save_ablation_images = False

    images = choose_images(args)

    model = None
    yolo_warning = None
    if args.roi_source == "yolo":
        model, yolo_warning = load_yolo_if_needed(args)
        if yolo_warning:
            print(yolo_warning)

    table_rows: list[dict[str, Any]] = []

    for index, image_path in enumerate(images, start=1):
        print(f"[{index}/{len(images)}] Running batch table on {image_path.name}")

        image = load_and_resize(image_path, args.max_side)
        rois, roi_source, yolo_stats = resolve_rois(image, args, model)

        if not rois and args.roi_source != "none":
            rois = center_roi_for_ratio(image.shape, args.fallback_roi_ratio)
            roi_source = "synthetic_empty_roi_fallback"

        for variant_key in args.variant_keys:
            sub_args = argparse.Namespace(**vars(args))
            sub_args.variant_keys = [variant_key]
            sub_args.variants = variant_key

            ablation_rows = experiment5_algorithm_ablation(
                image_path.name,
                image,
                rois,
                sub_args,
                out_dir,
            )

            for row in ablation_rows:
                one = {col: row.get(col, "") for col in BATCH50_TABLE_COLUMNS}
                one["image"] = image_path.name
                one["variant_key"] = variant_key
                table_rows.append(one)

    table_rows = append_average_rows_by_variant(table_rows, args.variant_keys)

    csv_path = out_dir / "batch50_variant_metrics_table.csv"
    write_csv(csv_path, table_rows)

    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "batch50_variant_table_only",
        "sample_count": len(images),
        "variants": args.variant_keys,
        "outputs": {
            "batch50_variant_metrics_table_csv": str(csv_path.resolve()),
        },
    }

def run_all_bundle_variants_by_image(args: argparse.Namespace) -> dict[str, Any]:
    base_out_dir = Path(args.out_dir)
    base_out_dir.mkdir(parents=True, exist_ok=True)

    # 注意：这里和原 run_all 一样，会预处理命令行参数
    args.classes = parse_classes(args.classes)
    args.ratios = parse_float_list(args.ratios) if isinstance(args.ratios, str) else args.ratios
    args.overlaps = parse_float_list(args.overlaps) if isinstance(args.overlaps, str) else args.overlaps
    variant_keys = parse_variant_keys(args.variants)

    images = choose_images(args)
    model, yolo_warning = load_yolo_if_needed(args)
    if yolo_warning:
        print(yolo_warning)

    bundle_images: list[dict[str, Any]] = []

    for image_path in images:
        print(f"Running bundled experiments on {image_path}")

        image = load_and_resize(image_path, args.max_side)
        rois, roi_source, yolo_stats = resolve_rois(image, args, model)
        if not rois and args.roi_source != "none":
            rois = center_roi_for_ratio(image.shape, args.fallback_roi_ratio)
            roi_source = "synthetic_empty_roi_fallback"

        image_name = image_path.name
        image_stem = image_path.stem
        image_bundle_dir = base_out_dir / f"result-{image_stem}"
        image_bundle_dir.mkdir(parents=True, exist_ok=True)

        image_runs: list[dict[str, Any]] = []

        for variant_key in variant_keys:
            print(f"  -> variant: {variant_key}")

            variant_out_dir = image_bundle_dir / variant_key
            variant_out_dir.mkdir(parents=True, exist_ok=True)

            # 给 experiment5 用：让它这一轮只跑当前这个 variant
            sub_args = argparse.Namespace(**vars(args))
            sub_args.variants = variant_key
            sub_args.variant_keys = [variant_key]

            exp3_metrics, exp3_rows = experiment3_roi_specific(
                image_name,
                image,
                rois,
                yolo_stats,
                model,
                sub_args,
                variant_out_dir,
                variant_key,
            )

            # 这两个实验本身不依赖 variant，但为了保持你的目标目录结构，
            # 每个 variant 文件夹里都保存一份。
            ratio_rows = experiment3_roi_ratio_sweep(image_name, image, sub_args)
            ownership_rows = experiment4_ownership_map(image_name, image, sub_args, variant_out_dir)

            # 当前 variant 的消融表，只包含这一种 variant
            ablation_rows = experiment5_algorithm_ablation(
                image_name,
                image,
                rois,
                sub_args,
                variant_out_dir,
            )

            write_csv(variant_out_dir / "experiment3_roi_specific.csv", exp3_rows)
            write_csv(variant_out_dir / "experiment3_roi_ratio_sweep.csv", ratio_rows)
            write_csv(variant_out_dir / "experiment4_ownership_map.csv", ownership_rows)
            write_csv(variant_out_dir / "experiment5_algorithm_ablation.csv", ablation_rows)

            variant_summary = {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "script": str(Path(__file__).resolve()),
                "mode": "bundle_variants_by_image",
                "image": image_name,
                "image_stem": image_stem,
                "source_path": str(image_path.resolve()),
                "shape_used": image.shape,
                "roi_source": roi_source,
                "roi_count": len(rois),
                "roi_boxes": rois,
                "variant_key": variant_key,
                "experiment3": exp3_metrics,
                "outputs": {
                    "experiment3_roi_specific_csv": str((variant_out_dir / "experiment3_roi_specific.csv").resolve()),
                    "experiment3_roi_ratio_sweep_csv": str((variant_out_dir / "experiment3_roi_ratio_sweep.csv").resolve()),
                    "experiment4_ownership_map_csv": str((variant_out_dir / "experiment4_ownership_map.csv").resolve()),
                    "experiment5_algorithm_ablation_csv": str((variant_out_dir / "experiment5_algorithm_ablation.csv").resolve()),
                },
                "notes": {
                    "experiment5_image_hash": (
                        "enabled" if sub_args.ablation_use_image_hash
                        else "disabled to avoid hash-derived avalanche hiding core differences"
                    ),
                    "key_material_cache": (
                        "PBKDF2 key material is cached inside this script so ablation timing focuses on algorithm stages."
                    ),
                },
            }

            write_json(variant_out_dir / "summary.json", variant_summary)

            image_runs.append(
                {
                    "variant_key": variant_key,
                    "out_dir": str(variant_out_dir.resolve()),
                    "summary_json": str((variant_out_dir / "summary.json").resolve()),
                    "experiment3_roi_specific_csv": str((variant_out_dir / "experiment3_roi_specific.csv").resolve()),
                    "experiment5_algorithm_ablation_csv": str((variant_out_dir / "experiment5_algorithm_ablation.csv").resolve()),
                }
            )

        image_bundle_summary = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script": str(Path(__file__).resolve()),
            "mode": "bundle_variants_by_image",
            "image": image_name,
            "image_stem": image_stem,
            "source_path": str(image_path.resolve()),
            "bundle_dir": str(image_bundle_dir.resolve()),
            "variants": variant_keys,
            "runs": image_runs,
        }
        write_json(image_bundle_dir / "variant_bundle_summary.json", image_bundle_summary)

        bundle_images.append(image_bundle_summary)

    bundle_summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": str(Path(__file__).resolve()),
        "mode": "bundle_variants_by_image",
        "base_out_dir": str(base_out_dir.resolve()),
        "variants": variant_keys,
        "images": bundle_images,
        "outputs": {
            "bundle_summary_json": str((base_out_dir / "bundle_summary.json").resolve()),
        },
    }

    write_json(base_out_dir / "bundle_summary.json", bundle_summary)
    return bundle_summary

def run_all(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "batch50_table_only", False):
        return run_batch50_variant_table_only(args)

    if getattr(args, "bundle_variants_by_image", False):
        return run_all_bundle_variants_by_image(args)
    
    if getattr(args, "nist_randomness", False):
        return run_nist_randomness_batch(args)

    if getattr(args, "bundle_variants_by_image", False):
        return run_all_bundle_variants_by_image(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.classes = parse_classes(args.classes)
    args.ratios = parse_float_list(args.ratios) if isinstance(args.ratios, str) else args.ratios
    args.overlaps = parse_float_list(args.overlaps) if isinstance(args.overlaps, str) else args.overlaps
    args.variant_keys = parse_variant_keys(args.variants)

    images = choose_images(args)
    model, yolo_warning = load_yolo_if_needed(args)
    if yolo_warning:
        print(yolo_warning)

    exp3_rows: list[dict[str, Any]] = []
    ratio_rows: list[dict[str, Any]] = []
    ownership_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for image_path in images:
        print(f"Running experiments on {image_path}")
        image = load_and_resize(image_path, args.max_side)
        rois, roi_source, yolo_stats = resolve_rois(image, args, model)
        if not rois and args.roi_source != "none":
            rois = center_roi_for_ratio(image.shape, args.fallback_roi_ratio)
            roi_source = "synthetic_empty_roi_fallback"
        image_name = image_path.name

        exp3_metrics_by_variant: dict[str, Any] = {}

        for variant_key in args.variant_keys:
            exp3_metrics, rows = experiment3_roi_specific(
                image_name,
                image,
                rois,
                yolo_stats,
                model,
                args,
                out_dir,
                variant_key,
            )
            exp3_metrics_by_variant[variant_key] = exp3_metrics
            exp3_rows.extend(rows)

        ratio_rows.extend(experiment3_roi_ratio_sweep(image_name, image, args))
        ownership_rows.extend(
            experiment4_ownership_map(
                image_name,
                image,
                args,
                out_dir,
                real_rois=rois,
            )
        )
        ablation_rows.extend(experiment5_algorithm_ablation(image_name, image, rois, args, out_dir))

        summaries.append(
            {
                "image": image_name,
                "source_path": str(image_path.resolve()),
                "shape_used": image.shape,
                "roi_source": roi_source,
                "roi_count": len(rois),
                "roi_boxes": rois,
                "experiment3_by_variant": exp3_metrics_by_variant,
            }
        )
    
    ownership_rows = append_average_rows_by_case(ownership_rows)
    write_csv(out_dir / "experiment3_roi_specific.csv", exp3_rows)
    write_csv(out_dir / "experiment3_roi_ratio_sweep.csv", ratio_rows)
    write_csv(out_dir / "experiment4_ownership_map.csv", ownership_rows)
    write_csv(out_dir / "experiment5_algorithm_ablation.csv", ablation_rows)

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": str(Path(__file__).resolve()),
        "images": summaries,
        "outputs": {
            "experiment3_roi_specific_csv": str((out_dir / "experiment3_roi_specific.csv").resolve()),
            "experiment3_roi_ratio_sweep_csv": str((out_dir / "experiment3_roi_ratio_sweep.csv").resolve()),
            "experiment4_ownership_map_csv": str((out_dir / "experiment4_ownership_map.csv").resolve()),
            "experiment5_algorithm_ablation_csv": str((out_dir / "experiment5_algorithm_ablation.csv").resolve()),
        },
        "notes": {
            "experiment5_image_hash": (
                "enabled" if args.ablation_use_image_hash else "disabled to avoid hash-derived avalanche hiding core differences"
            ),
            "key_material_cache": "PBKDF2 key material is cached inside this script so ablation timing focuses on algorithm stages.",
        },
    }
    write_json(out_dir / "summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run experiments 3-5 for the ROI encryption pipeline implemented in roi3.py.",
    )
    parser.add_argument("--image", help="Run on one image path. If omitted, images are selected from --data-dir.")
    parser.add_argument("--data-dir", default=str(script_dir / "train2017"), help="COCO train2017 image directory.")
    parser.add_argument("--image-glob", default="*.jpg", help="Glob used under --data-dir.")
    parser.add_argument("--sample-count", type=int, default=1, help="Number of images to process when --image is omitted.")
    parser.add_argument("--random-sample", action="store_true", help="Randomly sample COCO images instead of taking the first N.")
    parser.add_argument("--seed", type=int, default=20260617, help="Random seed.")
    parser.add_argument("--max-side", type=int, default=0, help="Resize long side for quick tests. 0 keeps original size.")
    parser.add_argument("--out-dir", default=str(script_dir / "experiment_3_to_5_outputs"), help="Output directory.")
    parser.add_argument("--key", default=DEFAULT_KEY, help="Encryption key.")
    parser.add_argument("--no-image-hash", action="store_true", help="Disable image hash binding for experiment 3 and ROI-ratio sweep.")
    parser.add_argument(
        "--roi-source",
        choices=("yolo", "synthetic", "custom", "none", "full"),
        default="yolo",
        help="ROI source for experiment 3 and experiment 5.",
    )
    parser.add_argument("--roi-box", action="append", type=parse_box, help="Custom ROI box x1,y1,x2,y2. Repeat for multiple boxes.")
    parser.add_argument("--fallback-roi-ratio", type=float, default=0.25, help="Synthetic ROI ratio used for fallback/controlled tests.")
    parser.add_argument("--model", default=None, help="YOLO model path. Defaults to ROI/yolo11n.pt when present.")
    parser.add_argument("--confidence", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--classes", default=None, help="Optional YOLO class IDs, comma separated, for example 0,2,3.")
    parser.add_argument("--skip-yolo-check", action="store_true", help="Skip YOLO before/after detection comparison on final cipher.")
    parser.add_argument("--correlation-samples", type=int, default=10000, help="Adjacent-pair samples per region/channel. 0 uses all pairs.")
    parser.add_argument("--ratios", default=",".join(str(v) for v in DEFAULT_RATIOS), help="ROI ratio sweep values, comma separated.")
    parser.add_argument("--overlaps", default=",".join(str(v) for v in DEFAULT_OVERLAPS), help="Ownership overlap values, comma separated.")
    parser.add_argument("--overlap-box-count", type=int, default=5, help="Number of synthetic boxes in overlap stress test.")
    parser.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help=f"Experiment 5 variants, comma separated. Available: {', '.join(VARIANT_SPECS)}",
    )
    parser.add_argument(
        "--bundle-variants-by-image",
        action="store_true",
        help=(
            "Run each variant listed in --variants for each image and save outputs under "
            "OUT_DIR/result-<image_stem>/<variant_key>/."
        ),
    )
    parser.add_argument(
        "--ablation-use-image-hash",
        action="store_true",
        help="Enable image hash binding in experiment 5. Default is off so plaintext sensitivity measures the core variants.",
    )
    parser.add_argument(
        "--save-ablation-images",
        action="store_true",
        help="Save final cipher image for each experiment 5 variant. Full process images are saved by experiment 3 for each --variants item.",
    )
    parser.add_argument(
        "--max-full-fy-bytes",
        type=int,
        default=8_000_000,
        help="Skip full-image byte Fisher-Yates baseline when image bytes exceed this value.",
    )
    parser.add_argument(
    "--batch50-table-only",
    action="store_true",
    help=(
        "Randomly sample 50 images from train2017, run selected variants, "
        "and output only one CSV table with per-image metrics and per-variant averages."
    ),
    )
    parser.add_argument(
    "--nist-randomness",
    action="store_true",
    help="Run NIST-style randomness tests on final ciphertext bitstreams.",
    )
    parser.add_argument(
        "--nist-sample-count",
        type=int,
        default=100,
        help="Number of randomly selected images for NIST randomness testing.",
    )
    parser.add_argument(
        "--nist-variants",
        default="full",
        help=(
            "Variants used for NIST randomness testing. "
            "Default is full. Example: full,xor_only,no_global_diffusion"
        ),
    )
    parser.add_argument(
        "--nist-alpha",
        type=float,
        default=0.01,
        help="Significance level for NIST pass/fail judgment.",
    )
    parser.add_argument(
        "--nist-min-bits",
        type=int,
        default=1_000_000,
        help="Minimum bitstream length required for each NIST test sample.",
    )
    parser.add_argument(
        "--nist-max-bits",
        type=int,
        default=1_048_576,
        help=(
            "Maximum bits used from each ciphertext. "
            "0 means use the whole ciphertext bitstream."
        ),
    )
    parser.add_argument(
        "--nist-block-size",
        type=int,
        default=128,
        help="Block size for the NIST block frequency test.",
    )
    parser.add_argument(
        "--nist-rank-max-matrices",
        type=int,
        default=128,
        help="Maximum 32x32 binary matrices used in the binary matrix rank test.",
    )
    return parser

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    summary = run_all(args)
    print("Finished experiments 3-5.")
    print(f"Summary JSON: {summary['outputs']}")
    print(f"Output directory: {Path(args.out_dir).resolve()}")


if __name__ == "__main__":
    main()