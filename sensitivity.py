from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from roi_sensitivity_adapter import (
    algorithm_class,
    default_center_roi,
    draw_roi_boxes,
    full_image_roi,
    roi_pixel_count,
)

DEFAULT_KEY = "roi-test-key"


def load_image(path: str | None) -> np.ndarray:
    if path is None:
        rng = np.random.default_rng(20260429)
        return rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)

    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(image)


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise ValueError(f"Failed to save image: {path}")


def parse_box(text: str) -> tuple[int, int, int, int]:
    parts = [int(round(float(v.strip()))) for v in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI box must be x1,y1,x2,y2")
    return tuple(parts)  # type: ignore[return-value]


def npcr_uaci(cipher_a: np.ndarray, cipher_b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(cipher_a)
    b = np.asarray(cipher_b)
    if a.shape != b.shape:
        raise ValueError("cipher images must have the same shape")
    diff = a != b
    npcr = float(np.mean(diff) * 100.0)
    uaci = float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64)) / 255.0) * 100.0)
    return npcr, uaci


def channel_names(image: np.ndarray) -> list[str]:
    if image.ndim == 2:
        return ["gray"]
    if image.shape[2] == 3:
        return ["B", "G", "R"]
    return [f"C{i}" for i in range(image.shape[2])]


def split_channels(image: np.ndarray) -> list[np.ndarray]:
    if image.ndim == 2:
        return [image]
    return [image[:, :, i] for i in range(image.shape[2])]


def shannon_entropy(channel: np.ndarray) -> float:
    counts = np.bincount(channel.reshape(-1), minlength=256).astype(np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def image_entropy(image: np.ndarray) -> dict[str, float]:
    values = {
        name: shannon_entropy(channel)
        for name, channel in zip(channel_names(image), split_channels(image))
    }
    values["mean"] = float(np.mean(list(values.values())))
    return values


def chi_square_channel(channel: np.ndarray) -> float:
    counts = np.bincount(channel.reshape(-1), minlength=256).astype(np.float64)
    expected = channel.size / 256.0
    if expected == 0:
        return float("nan")
    return float(np.sum((counts - expected) ** 2 / expected))


def image_chi_square(image: np.ndarray) -> dict[str, float]:
    values = {
        name: chi_square_channel(channel)
        for name, channel in zip(channel_names(image), split_channels(image))
    }
    values["mean"] = float(np.mean(list(values.values())))
    return values


def safe_corrcoef(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(np.float64, copy=False).reshape(-1)
    y = y.astype(np.float64, copy=False).reshape(-1)
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def sample_pairs(
    x: np.ndarray,
    y: np.ndarray,
    sample_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    x = x.reshape(-1)
    y = y.reshape(-1)
    if sample_count > 0 and x.size > sample_count:
        idx = rng.choice(x.size, size=sample_count, replace=False)
        return x[idx], y[idx]
    return x, y


def adjacent_correlation(
    image: np.ndarray,
    sample_count: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {"horizontal": {}, "vertical": {}, "diagonal": {}}

    for name, channel in zip(channel_names(image), split_channels(image)):
        pairs = {
            "horizontal": (channel[:, :-1], channel[:, 1:]),
            "vertical": (channel[:-1, :], channel[1:, :]),
            "diagonal": (channel[:-1, :-1], channel[1:, 1:]),
        }
        for direction, (x, y) in pairs.items():
            sx, sy = sample_pairs(x, y, sample_count, rng)
            result[direction][name] = safe_corrcoef(sx, sy)

    for direction, values in result.items():
        finite_values = [v for v in values.values() if not np.isnan(v)]
        values["mean"] = float(np.mean(finite_values)) if finite_values else float("nan")
    return result


def format_metric_map(values: dict[str, float]) -> str:
    return ", ".join(f"{key}={value:.4f}" for key, value in values.items())


def format_correlation(values: dict[str, dict[str, float]]) -> list[str]:
    labels = {"horizontal": "Horizontal", "vertical": "Vertical", "diagonal": "Diagonal"}
    return [
        f"{labels[direction]}: {format_metric_map(direction_values)}"
        for direction, direction_values in values.items()
    ]


def change_one_pixel(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    changed = image.copy()
    row = int(rng.integers(0, image.shape[0]))
    col = int(rng.integers(0, image.shape[1]))

    if changed.ndim == 2:
        changed[row, col] = (int(changed[row, col]) + 1) % 256
    else:
        channel = int(rng.integers(0, changed.shape[2]))
        changed[row, col, channel] = (int(changed[row, col, channel]) + 1) % 256
    return changed


def build_rois_from_args(args: argparse.Namespace, image: np.ndarray) -> tuple[list[tuple[int, int, int, int]] | None, str]:
    # Backward-compatible flags from the older script.
    if getattr(args, "use_yolo", False):
        args.roi_mode = "yolo"
    if getattr(args, "no_default_roi", False) and args.roi_mode == "center":
        args.roi_mode = "none"

    if args.roi_mode == "custom":
        boxes = list(args.roi_box or [])
        return boxes, "custom ROI"
    if args.roi_mode == "full":
        return full_image_roi(image), "full-image ROI"
    if args.roi_mode == "center":
        return default_center_roi(image, args.roi_ratio), f"fixed center ROI, target area ratio={args.roi_ratio:.3f}"
    if args.roi_mode == "none":
        return [], "disabled"
    if args.roi_mode == "yolo":
        return None, "YOLO detection"
    raise ValueError(f"Unsupported ROI mode: {args.roi_mode}")


def measure_encrypt_time(
    encryptor: algorithm_class,
    image: np.ndarray,
    key: str,
    runs: int,
    warmups: int,
) -> dict[str, float]:
    for _ in range(max(0, warmups)):
        encryptor.encrypt(image, key=key)

    stage_values: dict[str, list[float]] = {}
    elapsed: list[float] = []
    for _ in range(max(1, runs)):
        start = time.perf_counter()
        _, timings = encryptor.encrypt_timed(image, key=key)
        elapsed_total = time.perf_counter() - start
        elapsed.append(elapsed_total)
        for name, value in timings.items():
            if name.endswith("bytes"):
                continue
            stage_values.setdefault(name, []).append(float(value))

    values = np.array(elapsed, dtype=np.float64)
    mean_s = float(values.mean())
    result = {
        "runs": float(len(elapsed)),
        "warmups": float(max(0, warmups)),
        "mean_s": mean_s,
        "std_s": float(values.std()),
        "min_s": float(values.min()),
        "max_s": float(values.max()),
        "mpix_s": float((image.shape[0] * image.shape[1] / 1_000_000) / mean_s),
        "mib_s": float((image.nbytes / (1024 * 1024)) / mean_s),
    }
    for name, samples in stage_values.items():
        result[f"stage_{name}_mean_s"] = float(np.mean(samples))
    return result


def write_metrics_csv(path: Path, rows: list[dict[str, str | float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sensitivity test for the latest ROI Ring-Feistel encryption source.")
    parser.add_argument("--image", help="Original image path. If omitted, use a random RGB test image.")
    parser.add_argument("--key", default=DEFAULT_KEY, help="Base key.")
    parser.add_argument("--key2", default=f"{DEFAULT_KEY}+", help="Second key for key-sensitivity test.")
    parser.add_argument("--iterations", type=int, default=10, help="Plaintext-sensitivity iterations.")
    parser.add_argument("--out-dir", default="sensitivity_outputs", help="Directory for result images and metrics.")
    parser.add_argument(
        "--algorithm-source",
        default=None,
        help="Algorithm source .py file or module name. Defaults to roi2_ring_feistel_fast.py, then roi2_ring_feistel.py, then roi2.py.",
    )
    parser.add_argument(
        "--roi-mode",
        choices=["center", "full", "none", "yolo", "custom"],
        default="center",
        help="ROI source for tests. Use full for fair full-image comparisons.",
    )
    parser.add_argument("--roi-ratio", type=float, default=0.25, help="Approximate center ROI area ratio when --roi-mode center.")
    parser.add_argument("--roi-box", action="append", type=parse_box, help="Custom ROI box x1,y1,x2,y2. Repeatable; use --roi-mode custom.")
    parser.add_argument("--use-yolo", action="store_true", help="Backward-compatible alias for --roi-mode yolo.")
    parser.add_argument("--model", default=None, help="YOLO model path.")
    parser.add_argument("--confidence", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--no-default-roi", action="store_true", help="Backward-compatible: disables center ROI if YOLO is off.")
    parser.add_argument("--no-image-hash", action="store_true", help="Disable plaintext hash in key derivation; useful for fixed-keystream stress tests.")
    parser.add_argument("--correlation-samples", type=int, default=10000, help="Adjacent-pair samples per direction/channel. Use 0 for all pairs.")
    parser.add_argument("--timing-runs", type=int, default=20, help="Encryption timing runs.")
    parser.add_argument("--timing-warmups", type=int, default=3, help="Warmup runs before timing.")
    parser.add_argument("--save-changed-cipher", action="store_true", help="Save one changed-plaintext cipher image for inspection.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    original = load_image(args.image)
    fixed_rois, roi_source_label = build_rois_from_args(args, original)
    use_yolo = args.roi_mode == "yolo" or args.use_yolo

    encryptor = algorithm_class(
        algorithm_source=args.algorithm_source,
        use_image_hash=not args.no_image_hash,
        use_yolo=use_yolo,
        model_path=args.model,
        confidence=args.confidence,
        roi_boxes=fixed_rois,
    )

    cipher, first_timings = encryptor.encrypt_timed(original, key=args.key)
    save_image(out_dir / "cipher_key1.png", cipher)

    rng = np.random.default_rng(20260429)
    iterations = max(1, args.iterations)
    npcr_values: list[float] = []
    uaci_values: list[float] = []
    first_changed_cipher: np.ndarray | None = None

    for i in range(iterations):
        changed_plain = change_one_pixel(original, rng)
        changed_cipher = encryptor.encrypt(changed_plain, key=args.key)
        if i == 0:
            first_changed_cipher = changed_cipher
        npcr, uaci = npcr_uaci(cipher, changed_cipher)
        npcr_values.append(npcr)
        uaci_values.append(uaci)

    if args.save_changed_cipher and first_changed_cipher is not None:
        save_image(out_dir / "cipher_one_pixel_changed.png", first_changed_cipher)

    cipher_key2 = encryptor.encrypt(original, key=args.key2)
    save_image(out_dir / "cipher_key2.png", cipher_key2)
    key_npcr, key_uaci = npcr_uaci(cipher, cipher_key2)

    metric_rng = np.random.default_rng(20260430)
    original_entropy = image_entropy(original)
    cipher_entropy = image_entropy(cipher)
    original_chi = image_chi_square(original)
    cipher_chi = image_chi_square(cipher)
    original_corr = adjacent_correlation(original, args.correlation_samples, metric_rng)
    cipher_corr = adjacent_correlation(cipher, args.correlation_samples, metric_rng)
    timing = measure_encrypt_time(encryptor, original, args.key, args.timing_runs, args.timing_warmups)

    if fixed_rois is not None:
        roi_pixels = roi_pixel_count(original.shape, fixed_rois)
        displayed_rois: str | list[tuple[int, int, int, int]] = fixed_rois
    else:
        roi_pixels = -1
        displayed_rois = "dynamic YOLO boxes"

    total_pixels = int(original.shape[0] * original.shape[1])
    channels = 1 if original.ndim == 2 else original.shape[2]
    roi_ratio = float(roi_pixels / total_pixels) if roi_pixels >= 0 and total_pixels > 0 else float("nan")
    roi_bytes = int(roi_pixels * channels) if roi_pixels >= 0 else -1

    lines = [
        f"Image shape: {original.shape}",
        f"Algorithm source: {args.algorithm_source or 'auto'}",
        f"ROI source: {roi_source_label}",
        f"ROI boxes: {displayed_rois}",
        f"ROI pixels: {roi_pixels if roi_pixels >= 0 else 'dynamic'}, ROI ratio: {roi_ratio:.4f}, ROI bytes: {roi_bytes if roi_bytes >= 0 else 'dynamic'}",
        "Algorithm: AES-CTR + recursive ROI Ring-Feistel-like synchronous permutation-diffusion + row/column permutation + global diffusion",
        f"Image hash in key derivation: {'enabled' if not args.no_image_hash else 'disabled'}",
        f"Plaintext sensitivity iterations: {iterations}",
        f"Average NPCR: {np.mean(npcr_values):.4f}%",
        f"NPCR min/std/max: {np.min(npcr_values):.4f}/{np.std(npcr_values):.4f}/{np.max(npcr_values):.4f}%",
        f"Average UACI: {np.mean(uaci_values):.4f}%",
        f"UACI min/std/max: {np.min(uaci_values):.4f}/{np.std(uaci_values):.4f}/{np.max(uaci_values):.4f}%",
        f"Key sensitivity NPCR: {key_npcr:.4f}%",
        f"Key sensitivity UACI: {key_uaci:.4f}%",
        f"Encryption timing runs: {int(timing['runs'])}, warmups: {int(timing['warmups'])}",
        f"Average encryption call time: {timing['mean_s'] * 1000:.3f} ms",
        f"Encryption call min/std/max: {timing['min_s'] * 1000:.3f}/{timing['std_s'] * 1000:.3f}/{timing['max_s'] * 1000:.3f} ms",
        f"Throughput: {timing['mpix_s']:.3f} MPix/s, {timing['mib_s']:.3f} MiB/s",
        "Average stage timing:",
        *[
            f"  {key.removeprefix('stage_').removesuffix('_mean_s')}: {value * 1000:.3f} ms"
            for key, value in timing.items()
            if key.startswith("stage_")
        ],
        "First-run stage timing:",
        *[
            f"  {key}: {value * 1000:.3f} ms" if not key.endswith("bytes") else f"  {key}: {int(value)}"
            for key, value in first_timings.items()
        ],
        "Information entropy, ideal cipher is close to 8:",
        f"Original entropy: {format_metric_map(original_entropy)}",
        f"Cipher entropy: {format_metric_map(cipher_entropy)}",
        "Chi-square, lower than 293.2478 is usually used as the 0.05 critical threshold for 8-bit grayscale/channel uniformity:",
        f"Original chi-square: {format_metric_map(original_chi)}",
        f"Cipher chi-square: {format_metric_map(cipher_chi)}",
        "Adjacent pixel correlation, ideal cipher is close to 0:",
        "Original correlation:",
        *format_correlation(original_corr),
        "Cipher correlation:",
        *format_correlation(cipher_corr),
        f"Saved cipher_key1.png and cipher_key2.png to: {out_dir.resolve()}",
    ]

    metrics_path = out_dir / "metrics.txt"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary_rows: list[dict[str, str | float]] = [
        {"metric": "avg_npcr_percent", "value": float(np.mean(npcr_values))},
        {"metric": "avg_uaci_percent", "value": float(np.mean(uaci_values))},
        {"metric": "key_npcr_percent", "value": key_npcr},
        {"metric": "key_uaci_percent", "value": key_uaci},
        {"metric": "cipher_entropy_mean", "value": cipher_entropy["mean"]},
        {"metric": "cipher_chi_square_mean", "value": cipher_chi["mean"]},
        {"metric": "cipher_corr_horizontal_mean", "value": cipher_corr["horizontal"]["mean"]},
        {"metric": "cipher_corr_vertical_mean", "value": cipher_corr["vertical"]["mean"]},
        {"metric": "cipher_corr_diagonal_mean", "value": cipher_corr["diagonal"]["mean"]},
        {"metric": "avg_encrypt_call_ms", "value": timing["mean_s"] * 1000.0},
        {"metric": "roi_ratio", "value": roi_ratio},
    ]
    for key, value in timing.items():
        if key.startswith("stage_"):
            summary_rows.append({"metric": f"avg_{key.removeprefix('stage_').removesuffix('_mean_s')}_ms", "value": value * 1000.0})
    write_metrics_csv(out_dir / "metrics_summary.csv", summary_rows)

    print("\n".join(lines))
    print(f"Saved metrics to: {metrics_path.resolve()}")
    print(f"Saved CSV summary to: {(out_dir / 'metrics_summary.csv').resolve()}")

    if use_yolo:
        boxed, rois = draw_roi_boxes(
            original,
            algorithm_source=args.algorithm_source,
            model_path=args.model,
            confidence=args.confidence,
        )
        save_image(out_dir / "roi_boxes.png", boxed)
        print(f"YOLO ROI count: {len(rois)}")
        print(f"Saved ROI detection image to: {(out_dir / 'roi_boxes.png').resolve()}")


if __name__ == "__main__":
    main()