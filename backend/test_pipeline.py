"""
test_pipeline.py
----------------
Tests for preprocess_inference.py and inference.py.

Two test layers
---------------
1. Preprocess tests (no ML deps needed)
   - Verify correct output size, mode, dtype for JPG, PNG, and DICOM inputs
   - Verify normalisation range
   - Verify that different input sizes all produce 1024x1024 output

2. Inference tests (requires torch, ultralytics, transformers)
   - Mocks YOLO and SAM so the tests pass without model weights
   - Verifies get_best_boxes deduplication logic
   - Verifies run_sam produces correctly shaped binary masks
   - Runs the full predict() call end-to-end and saves a visualisation

Run from the project root (where the app/ package lives):

    # Full test suite (needs all dependencies):
    python test_pipeline.py

    # Preprocess tests only (PIL + numpy sufficient):
    python test_pipeline.py --preprocess-only

    # Save the mock visualisation to a custom path:
    python test_pipeline.py --vis-out my_test_vis.png
"""

import argparse
import os
import sys
import tempfile
import traceback

import numpy as np
from PIL import Image

# ── helpers ───────────────────────────────────────────────────────────────────

PASS = "\033[92m  PASS\033[0m"
FAIL = "\033[91m  FAIL\033[0m"
SKIP = "\033[93m  SKIP\033[0m"
HEAD = "\033[1m{}\033[0m"

def section(title):
    print(f"\n{HEAD.format(title)}")

def result(name, ok, detail=""):
    tag  = PASS if ok else FAIL
    tail = f"  ({detail})" if detail else ""
    print(f"{tag}  {name}{tail}")
    return ok

def make_synthetic_xray(width=2048, height=1800, noise_seed=42) -> np.ndarray:
    """
    Return a uint16 greyscale array that loosely resembles an X-ray —
    a bright ellipse on a dark background with Gaussian noise.
    Used as a stand-in for a real pelvic radiograph in all tests.
    """
    rng = np.random.default_rng(noise_seed)
    img = rng.integers(100, 800, (height, width), dtype=np.uint16)

    # Bright elliptical region (mimics bone)
    cy, cx = height // 2, width // 2
    ry, rx = height // 3, width // 3
    Y, X   = np.ogrid[:height, :width]
    mask   = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1
    img[mask] += rng.integers(2000, 4000, mask.sum(), dtype=np.uint16)

    return img


# ── SECTION 1: preprocess_inference ──────────────────────────────────────────

def run_preprocess_tests(vis_out: str = None) -> bool:
    section("1. preprocess_inference.py")

    # Add app/ to path so we can import without installing the package
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from app.preprocess_inference import preprocess_image, PIPELINE_SIZE, save_preprocessed
    except ImportError as e:
        print(f"{FAIL}  Could not import preprocess_inference: {e}")
        return False

    all_ok = True
    W, H   = PIPELINE_SIZE   # (1024, 1024)

    # ── 1a. PNG input ──────────────────────────────────────────────────────────
    synthetic = make_synthetic_xray()
    # Scale uint16 → uint8 for PNG save
    png_arr   = (synthetic / synthetic.max() * 255).astype(np.uint8)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        Image.fromarray(png_arr).save(f.name)
        png_path = f.name

    try:
        img = preprocess_image(png_path)
        ok  = (
            img.size  == (W, H)
            and img.mode == "RGB"
            and np.array(img).dtype == np.uint8
        )
        all_ok &= result("PNG → 1024×1024 RGB uint8", ok,
                         f"got size={img.size} mode={img.mode}")

        arr = np.array(img)
        ok  = 0 <= arr.min() and arr.max() <= 255
        all_ok &= result("PNG pixel range in [0, 255]", ok,
                         f"min={arr.min()} max={arr.max()}")
    finally:
        os.unlink(png_path)

    # ── 1b. JPEG input ────────────────────────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        Image.fromarray(png_arr).save(f.name, format="JPEG", quality=95)
        jpg_path = f.name

    try:
        img = preprocess_image(jpg_path)
        ok  = img.size == (W, H) and img.mode == "RGB"
        all_ok &= result("JPG → 1024×1024 RGB", ok, f"size={img.size}")
    finally:
        os.unlink(jpg_path)

    # ── 1c. Non-square input resizes correctly ────────────────────────────────
    wide_arr = (np.random.randint(0, 255, (512, 2000), dtype=np.uint8))
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        Image.fromarray(wide_arr).save(f.name)
        wide_path = f.name

    try:
        img     = preprocess_image(wide_path)
        ok      = img.size == (W, H)
        all_ok &= result("Non-square 512×2000 PNG → 1024×1024", ok, f"size={img.size}")
    finally:
        os.unlink(wide_path)

    # ── 1d. Unsupported extension raises ValueError ───────────────────────────
    raised = False
    try:
        preprocess_image("scan.tiff")
    except ValueError:
        raised = True
    all_ok &= result("Unsupported extension raises ValueError", raised)

    # ── 1e. Normalisation uses per-image maximum ──────────────────────────────
    # Build an image whose max value is known; verify output max ≈ 255
    flat_arr = np.full((100, 100), 128, dtype=np.uint8)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        Image.fromarray(flat_arr).save(f.name)
        flat_path = f.name
    try:
        img     = preprocess_image(flat_path)
        arr     = np.array(img)
        ok      = arr.max() == 255
        all_ok &= result("Flat image normalises to max=255", ok, f"max={arr.max()}")
    finally:
        os.unlink(flat_path)

    # ── 1f. DICOM — skip gracefully if pydicom not available ──────────────────
    try:
        import pydicom  # noqa: F401
        # If pydicom is installed, test DICOM loading with a minimal synthetic file
        try:
            import pydicom.data
            dcm_path = pydicom.data.get_testfiles_name("CT_small.dcm")
            img      = preprocess_image(dcm_path)
            ok       = img.size == (W, H) and img.mode == "RGB"
            all_ok  &= result("DICOM (CT_small) → 1024×1024 RGB", ok, f"size={img.size}")
        except Exception as e:
            print(f"{SKIP}  DICOM test (pydicom test file unavailable: {e})")
    except ImportError:
        print(f"{SKIP}  DICOM test (pydicom not installed)")

    # ── 1g. Save a preprocessed image for visual inspection ───────────────────
    if vis_out:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            Image.fromarray(png_arr).save(f.name)
            tmp_path = f.name
        try:
            img = preprocess_image(tmp_path)
            save_preprocessed(img, os.path.dirname(vis_out) or ".",
                               os.path.splitext(os.path.basename(vis_out))[0] + "_preproc")
            all_ok &= result(f"Preprocessed image saved", True,
                             f"see {vis_out.replace('.png','')}_preproc.jpg")
        finally:
            os.unlink(tmp_path)

    return all_ok


# ── SECTION 2: inference pipeline (mocked) ────────────────────────────────────

def run_inference_tests(vis_out: str = "test_vis.png") -> bool:
    section("2. inference.py  (mocked YOLO + SAM)")

    # ── Import guard ──────────────────────────────────────────────────────────
    try:
        import torch
        from unittest.mock import MagicMock, patch
    except ImportError as e:
        print(f"{SKIP}  All inference tests skipped (missing: {e})")
        return True   # not a failure — dependency not installed

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from app.inference import (
            get_best_boxes, load_label_map, run_sam, visualise, predict
        )
        from app.preprocess_inference import preprocess_image, PIPELINE_SIZE
    except ImportError as e:
        print(f"{FAIL}  Could not import inference: {e}")
        return False

    W, H   = PIPELINE_SIZE
    all_ok = True

    # ── Build a synthetic preprocessed image ──────────────────────────────────
    synthetic = make_synthetic_xray(width=W, height=H)
    arr_u8    = (synthetic / synthetic.max() * 255).astype(np.uint8)
    test_img  = Image.fromarray(arr_u8).convert("RGB")

    # ── 2a. get_best_boxes — deduplication ────────────────────────────────────
    #  Simulate YOLO returning two boxes for class 0 and one for class 1;
    #  we expect only the first box per class to be kept.
    mock_result = MagicMock()
    boxes_xyxy  = torch.tensor([
        [100., 200., 300., 400.],   # class 0, conf 0.9  <- should keep
        [110., 210., 310., 410.],   # class 0, conf 0.8  <- duplicate, drop
        [500., 100., 700., 350.],   # class 1, conf 0.7  <- should keep
    ])
    mock_result.boxes.xyxy = boxes_xyxy
    mock_result.boxes.cls  = torch.tensor([0, 0, 1])
    mock_result.boxes.conf = torch.tensor([0.9, 0.8, 0.7])

    label_map = {0: "Pfannendach_l", 1: "ilium_l"}
    boxes     = get_best_boxes(mock_result, label_map)

    ok = (
        len(boxes) == 2
        and "Pfannendach_l" in boxes
        and "ilium_l" in boxes
        and boxes["Pfannendach_l"] == [[100., 200., 300., 400.]]
    )
    all_ok &= result("get_best_boxes deduplicates classes", ok,
                     f"got {len(boxes)} unique boxes")

    # ── 2b. run_sam — output shape and dtype ─────────────────────────────────
    #  Mock SamModel and SamProcessor to return a plausible logit tensor.
    device     = torch.device("cpu")
    mock_sam   = MagicMock()
    mock_proc  = MagicMock()

    # SAM outputs pred_masks of shape (batch, num_masks, H/4, W/4) roughly;
    # after interpolation in run_sam() we expect (1024, 1024).
    # Simulate a logit mask above threshold for most pixels (value = 1.0)
    logit_mask = torch.ones(1, 1, 256, 256) * 5.0   # well above SAM_THRESHOLD=0.1

    mock_output            = MagicMock()
    mock_output.pred_masks = logit_mask
    mock_sam.return_value  = mock_output

    mock_proc.return_value = {
        "pixel_values": torch.zeros(1, 3, 1024, 1024),
    }
    # Make the processor output behave like a dict that can be .to(device)
    proc_inputs = MagicMock()
    proc_inputs.__iter__ = lambda s: iter({})
    proc_inputs.to       = lambda d: proc_inputs
    # run_sam unpacks with **inputs so we need items()
    proc_inputs.items    = lambda: {}.items()
    mock_proc.return_value = proc_inputs

    test_boxes = {"Pfannendach_l": [[100., 200., 300., 400.]]}

    with patch("app.inference.nn.functional.interpolate",
               return_value=torch.ones(1, 1, H, W) * 5.0):
        preds = run_sam(test_img, test_boxes, mock_sam, mock_proc, device)

    ok = (
        "Pfannendach_l" in preds
        and preds["Pfannendach_l"].shape == (H, W)
        and preds["Pfannendach_l"].dtype == np.float16
        and preds["Pfannendach_l"].max() == 1.0
    )
    all_ok &= result("run_sam output shape and dtype",  ok,
                     f"shape={preds['Pfannendach_l'].shape} dtype={preds['Pfannendach_l'].dtype}")

    # ── 2c. predict() end-to-end with mock models ─────────────────────────────
    #  Build a minimal YAML with two classes and mock everything that touches
    #  actual weights.
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False
    ) as yf:
        yf.write(
            "names:\n"
            "  0: Pfannendach_l.npy\n"
            "  1: Pfannendach_r.npy\n"
            "  2: ilium_l.npy\n"
        )
        yaml_path = yf.name

    # Build realistic mock masks — one 200×200 region per landmark
    def fake_mask(row, col, size=200):
        m = np.zeros((H, W), dtype=np.float16)
        m[row:row+size, col:col+size] = 1.0
        return m

    mock_predictions = {
        "Pfannendach_l": fake_mask(100,  80),
        "Pfannendach_r": fake_mask(100, 750),
        "ilium_l":       fake_mask(300, 120),
    }

    mock_yolo_model = MagicMock()
    mock_yolo_result = MagicMock()
    mock_yolo_result.boxes.xyxy = torch.tensor([
        [ 80., 100., 280., 300.],
        [750., 100., 950., 300.],
        [120., 300., 320., 500.],
    ])
    mock_yolo_result.boxes.cls  = torch.tensor([0, 1, 2])
    mock_yolo_result.boxes.conf = torch.tensor([0.92, 0.88, 0.76])
    mock_yolo_model.return_value = [mock_yolo_result]

    mock_models = {
        "yolo":      mock_yolo_model,
        "sam_model": MagicMock(),
        "processor": MagicMock(),
        "device":    device,
    }

    try:
        with patch("app.inference.run_sam", return_value=mock_predictions):
            preds_out, img_out = predict(
                models    = mock_models,
                image     = test_img,
                yaml_path = yaml_path,
                save_vis  = vis_out,
            )

        ok = (
            isinstance(preds_out, dict)
            and len(preds_out) == 3
            and img_out.size == (W, H)
        )
        all_ok &= result("predict() returns correct types and counts", ok,
                         f"{len(preds_out)} masks, image {img_out.size}")

        if os.path.exists(vis_out):
            vis_img = Image.open(vis_out)
            ok      = vis_img.size == (W, H) and vis_img.mode == "RGB"
            all_ok &= result(f"Visualisation saved as RGB {W}×{H}", ok,
                             f"→ {vis_out}")
        else:
            all_ok &= result("Visualisation file created", False,
                             f"{vis_out} not found")

    except Exception as e:
        all_ok &= result("predict() end-to-end", False, str(e))
        traceback.print_exc()
    finally:
        os.unlink(yaml_path)

    # ── 2d. predict() with empty detection ───────────────────────────────────
    mock_empty = MagicMock()
    mock_empty.boxes.xyxy = torch.zeros((0, 4))
    mock_empty.boxes.cls  = torch.zeros(0)
    mock_empty.boxes.conf = torch.zeros(0)
    mock_models["yolo"].return_value = [mock_empty]

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as yf:
        yf.write("names:\n  0: Pfannendach_l.npy\n")
        yaml_empty = yf.name
    try:
        preds_empty, _ = predict(models=mock_models, image=test_img,
                                  yaml_path=yaml_empty)
        ok = preds_empty == {}
        all_ok &= result("predict() returns {} when YOLO finds nothing", ok)
    finally:
        os.unlink(yaml_empty)

    return all_ok


# ── Summary ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preprocess-only", action="store_true",
        help="Run only the preprocess tests (no torch/ultralytics needed)",
    )
    parser.add_argument(
        "--vis-out", default="test_vis.png",
        help="Path for the mock visualisation output (default: test_vis.png)",
    )
    args = parser.parse_args()

    ok1 = run_preprocess_tests(vis_out=args.vis_out)

    if args.preprocess_only:
        ok2 = True
    else:
        ok2 = run_inference_tests(vis_out=args.vis_out)

    section("Summary")
    all_ok = ok1 and ok2
    if all_ok:
        print("\033[92m  All tests passed.\033[0m")
    else:
        print("\033[91m  Some tests failed — see details above.\033[0m")
        sys.exit(1)


if __name__ == "__main__":
    main()