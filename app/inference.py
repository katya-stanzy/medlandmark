"""
app/inference.py
----------------
Core ML inference pipeline for landmark detection.

Loads YOLO11 and fine-tuned MedSAM weights and runs them in sequence:
  1. YOLO detects bounding boxes around each landmark region
  2. MedSAM segments the precise landmark mask within each box

Accepts x-ray images in JPG, PNG, DICOM (.dcm) or NPZ format.
Called by app/main.py at the /api/predict endpoint.

Model paths are resolved relative to the project root via BASE_DIR.

Key design note
---------------
YOLO always returns bounding boxes in the *original input image's* pixel
coordinate space — it handles its own internal resizing.  This means we can
pass a single PIL image to both YOLO and SAM with no coordinate mismatch.

"""

import os
import argparse
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageDraw
import yaml

from ultralytics import YOLO
from transformers import SamModel, SamProcessor

from pathlib import Path

import logging
logger = logging.getLogger(__name__)

# ── 1. CONFIG ─────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.parent

YOLO_WEIGHTS   = BASE_DIR / "models" / "yolo" / "best.pt"
SAM_WEIGHTS    = BASE_DIR / "models" / "medsam" / "pre_trained_full2401"
SAM_PROCESSOR  = BASE_DIR / "models" / "medsam_processor"
YAML_PATH      = BASE_DIR / "models" / "yolo_full_set.yaml"

SAM_OUTPUT_SIZE = (1024, 1024)   # must match your training resolution
SAM_THRESHOLD   = 0.1            # logit threshold for binarising the mask


# ── 2. UNIVERSAL IMAGE LOADER ─────────────────────────────────────────────────

def load_image(path: str) -> Image.Image:
    """
    Load an x-ray from any supported format and return a normalised RGB PIL Image.

    Supported formats
    -----------------
    .jpg / .jpeg    Standard JPEG — loaded directly via PIL.
    .png            Standard PNG  — loaded directly via PIL.
    .dcm            DICOM — windowing applied via VOI LUT before normalisation.
                    Requires:  pip install pydicom
    .npz            Numpy archive (original dataset format) — pixel values
                    normalised to 0-255 using the same logic as the training pipeline.

    All outputs are uint8 RGB, ready to pass directly to YOLO and SAM.
    """
    ext = os.path.splitext(path)[1].lower()

    # ── JPEG / PNG ────────────────────────────────────────────────────────────
    if ext in (".jpg", ".jpeg", ".png"):
        image = Image.open(path).convert("RGB")
        return image

    # ── DICOM ─────────────────────────────────────────────────────────────────
    elif ext == ".dcm":
        try:
            import pydicom
            from pydicom.pixel_data_handlers.util import apply_voi_lut
        except ImportError:
            raise ImportError(
                "pydicom is required for DICOM files.\n"
                "Install it with:  pip install pydicom"
            )

        dicom = pydicom.dcmread(path)

        # apply_voi_lut respects WindowCenter/WindowWidth or a LUT table —
        # this matches the normalisation used in your notebook's obtain_dicom_dim()
        pixel_array = apply_voi_lut(dicom.pixel_array, dicom)

        # Some DICOMs store inverted values (MONOCHROME1 photometric interpretation)
        if getattr(dicom, "PhotometricInterpretation", "") == "MONOCHROME1":
            pixel_array = pixel_array.max() - pixel_array

        # Normalise to 0-255
        pixel_array = pixel_array.astype(np.float32)
        pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min() + 1e-8)
        pixel_array = (pixel_array * 255).astype(np.uint8)

        return Image.fromarray(pixel_array).convert("RGB")

    # ── NPZ (original dataset format) ─────────────────────────────────────────
    elif ext == ".npz":
        arr = np.load(path)
        img = arr[arr.files[0]].astype(np.float32)
        img = img * 255.0 / (img.max() + 1e-8)
        return Image.fromarray(np.uint8(img)).convert("RGB")

    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'.\n"
            f"Supported: .jpg, .jpeg, .png, .dcm, .npz"
        )


# ── 3. HELPERS ─────────────────────────────────────────────────────────────────

def load_label_map(yaml_path: str) -> dict:
    """Return {class_int: label_str} with '.npy' suffix stripped."""
    with open(yaml_path, "r") as f:
        data = yaml.load(f, Loader=yaml.SafeLoader)
    return {k: v[:-4] if v.endswith(".npy") else v for k, v in data["names"].items()}


def get_best_boxes(yolo_result, label_map: dict) -> dict:
    """
    Keep only the highest-confidence box per class (mirrors remove_doubles).

    YOLO returns boxes sorted highest-confidence first, so we take the first
    occurrence of each class and skip duplicates.

    Returns {label_str: [[x1, y1, x2, y2]]}
    Coordinates are in the original input image's pixel space.
    """
    boxes = yolo_result.boxes
    seen  = set()
    out   = {}

    for i, box in enumerate(boxes.xyxy):
        cls = int(boxes.cls[i].cpu().item())
        if cls in seen:
            continue
        seen.add(cls)
        label      = label_map.get(cls, f"class_{cls}")
        out[label] = [box.cpu().tolist()]   # list-of-boxes format expected by SAM processor

    return out


def run_sam(image: Image.Image,
            boxes_dict: dict,
            sam_model: SamModel,
            processor: SamProcessor,
            device: torch.device) -> dict:
    """
    For every YOLO box run SAM segmentation.
    Returns {label_str: binary_mask (np.float16, 1024x1024)}.
    """
    predictions = {}

    for label, prompt in boxes_dict.items():
        inputs = processor(image, input_boxes=[prompt], return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = sam_model(**inputs, multimask_output=False)

        # Upsample back to full SAM resolution
        pred_masks = nn.functional.interpolate(
            outputs.pred_masks.squeeze(1),
            size=SAM_OUTPUT_SIZE,
            mode="bilinear",
            align_corners=False,
        )

        mask = pred_masks.cpu().numpy().squeeze()
        mask = (mask > SAM_THRESHOLD).astype(np.float16)
        predictions[label] = mask

    return predictions


def visualise(image: Image.Image, predictions: dict, save_path: str) -> None:
    """Overlay landmark centroids on the image and save."""
    vis     = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", vis.size, (0, 0, 0, 0))
    draw    = ImageDraw.Draw(overlay)

    colours = ["#FF4444", "#44FF44", "#4444FF", "#FFAA00", "#00FFFF", "#FF00FF"]
    for i, (label, mask) in enumerate(predictions.items()):
        colour = colours[i % len(colours)]
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            continue
        cx, cy = int(xs.mean()), int(ys.mean())
        r = 6
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour, outline="white")
        draw.text((cx + 8, cy - 8), label, fill=colour)

    Image.alpha_composite(vis, overlay).convert("RGB").save(save_path)
    print(f"  Saved visualisation -> {save_path}")


# ── 4. MAIN PREDICTION FUNCTIONS ───────────────────────────────────────────────
def load_models(
    yolo_weights: Path  = YOLO_WEIGHTS,
    sam_weights: Path   = SAM_WEIGHTS,
    sam_processor: Path = SAM_PROCESSOR,
    device: torch.device = None
) -> dict:
    """
    Load YOLO and MedSAM models into memory.
    Call once at application startup and pass the result to predict().
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Device: {device}")
    logger.info("Loading YOLO...")

    yolo      = YOLO(str(yolo_weights))
    processor = SamProcessor.from_pretrained(str(sam_processor), local_files_only=True)
    sam_model = SamModel.from_pretrained(str(sam_weights)).to(device)
    sam_model.eval()

    return {
        "yolo":      yolo,
        "sam_model": sam_model,
        "processor": processor,
        "device":    device,
    }

def predict(image_path: str,
            models: dict,
            yaml_path: str     = YAML_PATH,
            save_vis: str      = None) -> dict:
    """
    Full YOLO -> SAM pipeline for a single x-ray.

    Parameters
    ----------
    image_path  : path to x-ray file (.jpg, .jpeg, .png, .dcm, or .npz)
    models      : dict returned by load_models()
    yaml_path   : path to YOLO class label YAML
    save_vis    : if given, saves an annotated PNG to this path

    Returns
    -------
    dict {label_str: binary_mask (np.float16, 1024x1024)}
    """
    # -- Unpack pre-loaded models
    yolo      = models["yolo"]
    sam_model = models["sam_model"]
    processor = models["processor"]
    device    = models["device"]

    # -- Load label map
    label_map = load_label_map(yaml_path)
    logger.info(f"Loaded {len(label_map)} landmark classes from {yaml_path}")

    # -- Load image (one call handles all formats)
    logger.info(f"Loading image: {image_path} ...")
    image = load_image(image_path)
    logger.info(f"  Image size: {image.size[0]}x{image.size[1]} px")

    # -- Step 1: YOLO detection
    # Pass the PIL image directly — YOLO handles its own resizing internally
    # and returns boxes rescaled back to the original image's coordinate space
    logger.info("Running YOLO ...")
    yolo_result = yolo(image)[0]
    boxes_dict  = get_best_boxes(yolo_result, label_map)
    logger.info(f"  {len(boxes_dict)} unique landmarks detected")

    if not boxes_dict:
        logger.warning("  Warning: no landmarks detected. Check image quality or model compatibility.")
        return {}

    # -- Step 2: SAM segmentation
    # Same image, same coordinate space — no conversion needed
    logger.info("Running MedSAM ...")
    predictions = run_sam(image, boxes_dict, sam_model, processor, device)
    logger.info(f"  {len(predictions)} masks generated")

    # -- Optional visualisation
    if save_vis:
        visualise(image, predictions, save_vis)

    return predictions


# ── 5. CLI ENTRY POINT ────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLO + MedSAM landmark detection -- accepts JPG, PNG, DICOM or NPZ"
    )
    parser.add_argument(
        "--image", required=True,
        help="Path to x-ray file (.jpg, .jpeg, .png, .dcm, or .npz)"
    )
    parser.add_argument(
        "--out", default="predictions.npy",
        help="Where to save the predictions dict (.npy)"
    )
    parser.add_argument(
        "--vis", default=None,
        help="Optional: path to save annotated PNG visualisation"
    )
    parser.add_argument("--yolo",  default=YOLO_WEIGHTS,  help="YOLO weights path")
    parser.add_argument("--sam",   default=SAM_WEIGHTS,   help="MedSAM weights path")
    parser.add_argument("--proc",  default=SAM_PROCESSOR, help="SAM processor path")
    parser.add_argument("--yaml",  default=YAML_PATH,     help="YOLO class YAML path")
    args = parser.parse_args()

    # Load models once, then pass to predict()
    models = load_models(
        yolo_weights  = args.yolo,
        sam_weights   = args.sam,
        sam_processor = args.proc,
    )

    results = predict(
        image_path = args.image,
        models     = models,
        yaml_path  = args.yaml,
        save_vis   = args.vis,
    )

    if results:
        np.save(args.out, results)
        print(f"\nDone. {len(results)} masks saved to {args.out}")

        print("\nDetected landmarks:")
        for label, mask in results.items():
            ys, xs = np.where(mask > 0)
            if len(xs):
                print(f"  {label:45s}  centroid ({int(xs.mean()):4d}, {int(ys.mean()):4d})  "
                      f"area {int(mask.sum()):6.0f} px")
            else:
                print(f"  {label:45s}  (empty mask)")