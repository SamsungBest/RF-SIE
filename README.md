# RF-SIE

RF-SIE lets you encrypt an image and apply an additional reversible transform to regions of interest (ROIs). You can detect regions automatically with YOLO or supply your own bounding boxes. Overlapping boxes are combined so that the recursive RF-RBE transform processes each selected pixel once. A row and column permutation followed by stream XOR encrypts the entire image.

[Quick start](#quick-start) · [Use your own ROI boxes](#use-your-own-roi-boxes) · [Run the ChaCha20 prototype](#run-the-chacha20-prototype) · [Paper and citation](#paper-and-citation)

## Quick start

Use the public AES-CTR demo to detect objects with YOLO11n, encrypt the image, and check that the decrypted pixels match. The commands below use Bash and Python 3.12. Run them in a desktop session with Tkinter available for the file picker.

### 1. Install

```bash
git clone https://github.com/SamsungBest/RF-SIE.git
cd RF-SIE
python -m venv .venv
source .venv/bin/activate
python -m pip install ultralytics 'cryptography==48.0.0'
```

### 2. Encrypt an image

Download the [Ultralytics sample image](https://ultralytics.com/images/bus.jpg) to see the region transform on detected objects.

```bash
curl -fL https://ultralytics.com/images/bus.jpg -o bus.jpg
python roi2.py
```

Select `bus.jpg` in the file picker and enter a demo password in the terminal. The script loads the bundled `yolo11n.pt` weights and saves the following files in your working directory.

| Output | What it contains |
| --- | --- |
| `4_final_encrypted.png` | Lossless cipher image |
| `cipher_meta.json` | Metadata needed to decrypt that image |
| `debug_outputs/` | Original image and intermediate stages. Open `01_roi_boxes.png` for detections and `03_roi_only_encrypted.png` for the ROI transform. |

Keep the cipher PNG and its matching JSON together. Re-encoding the cipher as JPEG changes the pixel values needed for decryption. To try your own image, select an 8-bit JPEG or PNG. If YOLO finds zero boxes, the demo still encrypts the whole image. Use a separate working directory for each run to preserve earlier outputs.

### 3. Decrypt and verify

```bash
python roi2_decrypt.py \
  --cipher 4_final_encrypted.png \
  --metadata cipher_meta.json \
  --output 5_decrypted.png
```

Enter the same password. The script verifies the recovered pixel hash and writes `5_decrypted.png`. To compare the decoded images directly, run the following from the repository root. Expect `Exact pixel match`.

```bash
python - <<'PY'
import cv2
import numpy as np

original = cv2.imread("bus.jpg", cv2.IMREAD_UNCHANGED)
recovered = cv2.imread("5_decrypted.png", cv2.IMREAD_UNCHANGED)
assert original is not None and recovered is not None, "Could not load both images"
np.testing.assert_array_equal(recovered, original)
print("Exact pixel match")
PY
```

## Use your own ROI boxes

Use [`roi3.py`](roi3.py) to try the public AES-CTR encryption API with fixed coordinates. Each box is `(x1, y1, x2, y2)` in image pixels, measured from the top-left corner, with the right and bottom edges excluded. The example applies two overlapping boxes to the included [`natural.jpg`](natural.jpg) and writes `example_cipher.png`.

Run this from the repository root. Reuse the Quick start environment, or install `numpy`, `opencv-python-headless`, and `cryptography==48.0.0` in a fresh environment to run the example without a display or YOLO.

```bash
python - <<'PY'
from roi3 import encrypt_image, load_image, save_image

image = load_image("natural.jpg")
boxes = [(100, 100, 450, 450), (300, 200, 650, 550)]
result = encrypt_image(image, "example-only-key", rois=boxes)
save_image("example_cipher.png", result.cipher_image)
PY
```

The `roi3.py` example exports a cipher image for inspection. Use the matching `roi2.py` and `roi2_decrypt.py` scripts in the Quick start for a complete public round trip.

## Run the ChaCha20 prototype

The camera-ready paper evaluates the ChaCha20 version. This walkthrough requires the separate camera-ready supplementary source containing `experiment_latest.py` and `requirements-targeted.txt`. From the public repository root, set `supplement` to that folder's path and run `natural.jpg` with fixed boxes in a separate Python 3.12 environment.

```bash
supplement=/path/to/camera-ready-supplement
python -m venv .venv-paper
source .venv-paper/bin/activate
python -m pip install -r "$supplement/requirements-targeted.txt"
python "$supplement/experiment_latest.py" \
  --image natural.jpg \
  --roi-source custom \
  --roi-box 100,100,450,450 \
  --roi-box 300,200,650,550 \
  --skip-yolo-check --variants full \
  --key local-demo-key --out-dir paper-demo
```

Open `paper-demo/per_image/natural/full/` to find the cipher PNG in `encryption_images/`, the recovered image in `decryption_images/`, and `correctness_metrics.csv`, which should report `success=1` and `mismatch_pixels=0`. Use a demo key because the experiment writes it to `config.json`.

## Paper and citation

**Recursive Feistel-Based Selective Image Encryption Pipeline** · Zhixiang Zeng, Ziheng Liu, Jiaqi Yao, and Linqing Huang · Guangdong University of Technology. [Camera-ready paper (PDF)](RFSIE_CameraReady_Final.pdf) · [IEEE EdgeCom 2026 program](https://www.cloud-conf.net/cscloud/2026/ssc/program.html)

- **Exact recovery in 19 checks** covering four saved COCO images, 14 recursive byte vectors, and a synthetic PNG round trip (Table I).
- **6.8–46.7% fewer ROI pixel visits** by processing overlapping boxes as a union across the four COCO images (Table III).
- **17.3–35.4% lower median encryption time** than the evaluated ROI Fisher–Yates implementation on those four images, using prederived keys and saved boxes on an Intel Core i5-1035G1 Linux host. Direct full-image ChaCha20 XOR had the lowest runtime (Table IV).

Section III specifies the transform and decryption metadata. Section IV-C documents the fixed-keystream tests and the 16-bit aggregation limit. The research prototype leaves ciphertext authentication, confidential and authenticated metadata packaging, and per-message randomization to future work.

```bibtex
@misc{zeng2026rfsie,
  author = {Zeng, Zhixiang and Liu, Ziheng and Yao, Jiaqi and Huang, Linqing},
  title  = {Recursive {Feistel}-Based Selective Image Encryption Pipeline},
  year   = {2026},
  note   = {Camera-ready manuscript, IEEE EdgeCom 2026},
  url    = {https://github.com/SamsungBest/RF-SIE/blob/main/RFSIE_CameraReady_Final.pdf}
}
```
