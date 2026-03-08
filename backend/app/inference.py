"""
app/inference.py
----------------
Core ML inference pipeline for landmark detection.

Loads YOLO11 and fine-tuned MedSAM weights and runs them in sequence:
  1. YOLO detects bounding boxes around each landmark region
  2. MedSAM segments the precise landmark mask within each box

Input images are preprocessed to 1024x1024 RGB before reaching either model
(see preprocess_inference.py). This ensures both models operate in the same
coordinate space they were trained on — YOLO bounding boxes are therefore
already in 1024x1024 space and can be passed directly to SAM without any
coordinate conversion.

Accepted input formats: .jpg, .jpeg, .png, .dcm
Called by app/main.py at the /api/predict endpoint.

Model paths are resolved relative to the project root via BASE_DIR.
"""

import argparse
import logging

import numpy as np
import torch
import yaml
from pathlib import Path
from PIL import Image, ImageDraw
from torch import nn
from transformers import SamModel, SamProcessor
from ultralytics import YOLO

from .preprocess_inference import preprocess_image, PIPELINE_SIZE, SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


# ── 1. CONFIG ─────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent.parent

YOLO_WEIGHTS  = BASE_DIR / "models" / "yolo" / "best.pt"
SAM_WEIGHTS   = BASE_DIR / "models" / "medsam" / "pre_trained_full2401"
SAM_PROCESSOR = BASE_DIR / "models" / "medsam_processor"
YAML_PATH     = BASE_DIR / "models" / "yolo_full_set.yaml"

SAM_THRESHOLD = 0.1    # logit threshold for binarising the SAM mask


# ── 2. HELPERS ────────────────────────────────────────────────────────────────

def load_label_map(yaml_path: str) -> dict:
    """Return {class_int: label_str} with '.npy' suffix stripped."""
    with open(yaml_path, "r") as f:
        data = yaml.load(f, Loader=yaml.SafeLoader)
    return {k: v[:-4] if v.endswith(".npy") else v for k, v in data["names"].items()}


def get_best_boxes(yolo_result, label_map: dict) -> dict:
    """
    Keep only the highest-confidence box per class.

    YOLO returns detections sorted highest-confidence first, so the first
    occurrence of each class is the best one.

    Returns
    -------
    {label_str: [[x1, y1, x2, y2]]}
        Coordinates are in the preprocessed image's pixel space (1024x1024).
        The inner list wraps the single box in the format expected by
        SamProcessor's input_boxes argument.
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
        out[label] = [box.cpu().tolist()]

    return out


def run_sam(
    image: Image.Image,
    boxes_dict: dict,
    sam_model: SamModel,
    processor: SamProcessor,
    device: torch.device,
) -> dict:
    """
    Run SAM segmentation for every YOLO bounding box.

    The image and boxes must be in the same coordinate space (1024x1024),
    which is guaranteed by preprocess_image() being called before both
    YOLO and SAM.

    Returns
    -------
    {label_str: binary_mask (np.float16, 1024x1024)}
    """
    predictions = {}
    total = len(boxes_dict)  # ADD THIS

    for i, (label, prompt) in enumerate(boxes_dict.items(), 1):
        logger.info(f"  Segmenting {i}/{total}: {label}")
        inputs = processor(image, input_boxes=[prompt], return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = sam_model(**inputs, multimask_output=False)

        # Upsample logits back to the full pipeline resolution
        pred_masks = nn.functional.interpolate(
            outputs.pred_masks.squeeze(1),
            size=PIPELINE_SIZE,
            mode="bilinear",
            align_corners=False,
        )

        mask = pred_masks.cpu().numpy().squeeze()
        mask = (mask > SAM_THRESHOLD).astype(np.float16)
        predictions[label] = mask

    return predictions


def visualise(
    image: Image.Image,
    predictions: dict,
    save_path: str = None,
) -> Image.Image:
    """
    Overlay predicted masks and landmark labels on the image.

    For each landmark:
      - The full binary mask is drawn as a semi-transparent colour fill
      - A centroid dot and label text are drawn on top

    Parameters
    ----------
    image       : The 1024x1024 RGB PIL Image used for inference.
    predictions : {label_str: binary_mask (np.float16, 1024x1024)}
    save_path   : If given, the annotated image is also saved to this path.

    Returns
    -------
    Annotated RGB PIL Image.
    """
    vis     = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", vis.size, (0, 0, 0, 0))

    # RGBA colours: semi-transparent fill for mask, opaque for centroid dot
    palette = [
        (255,  68,  68, 80),
        ( 68, 255,  68, 80),
        ( 68,  68, 255, 80),
        (255, 170,   0, 80),
        (  0, 255, 255, 80),
        (255,   0, 255, 80),
        (255, 255,   0, 80),
        (  0, 200, 150, 80),
    ]
    dot_colours = ["#FF4444", "#44FF44", "#4444FF", "#FFAA00",
                   "#00FFFF", "#FF00FF", "#FFFF00", "#00C896"]

    for i, (label, mask) in enumerate(predictions.items()):
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            continue

        fill   = palette[i % len(palette)]
        colour = dot_colours[i % len(dot_colours)]

        # Draw the full mask as a semi-transparent fill
        mask_px        = np.zeros((*vis.size[::-1], 4), dtype=np.uint8)
        mask_px[ys, xs] = fill
        mask_layer     = Image.fromarray(mask_px, mode="RGBA")
        overlay        = Image.alpha_composite(overlay, mask_layer)

        # Draw centroid dot and label on top
        draw = ImageDraw.Draw(overlay)
        cx, cy = int(xs.mean()), int(ys.mean())
        r = 8
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour, outline="white")
        draw.text((cx + r + 2, cy - 8), label, fill=colour)

    annotated = Image.alpha_composite(vis, overlay).convert("RGB")

    if save_path:
        annotated.save(save_path)
        logger.info(f"Visualisation saved -> {save_path}")

    return annotated


# ── 3. MODEL LOADING ──────────────────────────────────────────────────────────

def load_models(
    yolo_weights:  Path = YOLO_WEIGHTS,
    sam_weights:   Path = SAM_WEIGHTS,
    sam_processor: Path = SAM_PROCESSOR,
    device: torch.device = None,
) -> dict:
    """
    Load YOLO and MedSAM models into memory.

    Call once at application startup and pass the returned dict to predict().
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Device: {device}")
    logger.info("Loading YOLO ...")
    yolo = YOLO(str(yolo_weights))

    logger.info("Loading MedSAM ...")
    processor = SamProcessor.from_pretrained(str(sam_processor), local_files_only=True)
    sam_model = SamModel.from_pretrained(str(sam_weights)).to(device)
    sam_model.eval()

    return {
        "yolo":      yolo,
        "sam_model": sam_model,
        "processor": processor,
        "device":    device,
    }


# ── 4. PREDICTION ─────────────────────────────────────────────────────────────

def predict(
    models: dict,
    image_path: str       = None,
    image: Image.Image    = None,
    yaml_path: str        = YAML_PATH,
    save_vis: str         = None,
) -> tuple[dict, Image.Image]:
    """
    Full YOLO -> SAM landmark detection pipeline for a single X-ray.

    Accepts either a file path or a pre-loaded PIL Image.  When called from
    main.py, pass the pre-loaded image to avoid reading the file twice.  When
    called from the CLI, pass image_path and preprocessing is done internally.

    Parameters
    ----------
    models      : Dict returned by load_models().
    image_path  : Path to an X-ray file (.jpg, .jpeg, .png, or .dcm).
                  Ignored if `image` is provided.
    image       : Pre-processed 1024x1024 RGB PIL Image.  If supplied,
                  image_path is not used and no preprocessing is performed.
    yaml_path   : Path to the YOLO class-label YAML.
    save_vis    : If given, saves an annotated PNG to this path.

    Returns
    -------
    predictions : {label_str: binary_mask (np.float16, 1024x1024)}
    image       : The 1024x1024 RGB PIL Image that was used for inference
                  (useful for downstream visualisation in main.py).

    Raises
    ------
    ValueError  : Neither image_path nor image was provided.
    """
    if image is None and image_path is None:
        raise ValueError("Provide either image_path or image.")

    yolo      = models["yolo"]
    sam_model = models["sam_model"]
    processor = models["processor"]
    device    = models["device"]

    label_map = load_label_map(yaml_path)
    logger.info(f"Loaded {len(label_map)} landmark classes from {yaml_path}")

    # ── Preprocessing ─────────────────────────────────────────────────────────
    # If a PIL Image was passed in (e.g. from main.py which already preprocessed
    # the upload), use it directly.  Otherwise load and preprocess from path.
    if image is None:
        logger.info(f"Preprocessing image: {image_path}")
        image = preprocess_image(image_path)
    logger.info(f"Image size: {image.size[0]}x{image.size[1]} px")

    # ── Step 1: YOLO detection ────────────────────────────────────────────────
    # Image is already 1024x1024; YOLO boxes are in 1024x1024 pixel space.
    logger.info("Running YOLO ...")
    yolo_result = yolo(image)[0]
    boxes_dict  = get_best_boxes(yolo_result, label_map)
    logger.info(f"  {len(boxes_dict)} unique landmarks detected")

    if not boxes_dict:
        logger.warning("No landmarks detected. Check image quality or model compatibility.")
        return {}, image

    # ── Step 2: SAM segmentation ──────────────────────────────────────────────
    # Same 1024x1024 image and same coordinate space — no conversion needed.
    logger.info("Running MedSAM ...")
    predictions = run_sam(image, boxes_dict, sam_model, processor, device)
    logger.info(f"  {len(predictions)} masks generated")

    if save_vis:
        image = visualise(image, predictions, save_vis)

    return predictions, image


# ── 5. CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLO + MedSAM landmark detection — accepts JPG, PNG, or DICOM"
    )
    parser.add_argument(
        "--image", required=True,
        help=f"Path to X-ray file ({', '.join(sorted(SUPPORTED_EXTENSIONS))})",
    )
    parser.add_argument(
        "--out", default="predictions.npy",
        help="Where to save the predictions dict (.npy)",
    )
    parser.add_argument(
        "--vis", default=None,
        help="Optional: path to save annotated PNG visualisation",
    )
    parser.add_argument("--yolo", default=YOLO_WEIGHTS,  help="YOLO weights path")
    parser.add_argument("--sam",  default=SAM_WEIGHTS,   help="MedSAM weights path")
    parser.add_argument("--proc", default=SAM_PROCESSOR, help="SAM processor path")
    parser.add_argument("--yaml", default=YAML_PATH,     help="YOLO class YAML path")
    args = parser.parse_args()

    models = load_models(
        yolo_weights  = args.yolo,
        sam_weights   = args.sam,
        sam_processor = args.proc,
    )

    results, _ = predict(
        models     = models,
        image_path = args.image,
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
                print(
                    f"  {label:45s}  centroid ({int(xs.mean()):4d}, {int(ys.mean()):4d})  "
                    f"area {int(mask.sum()):6.0f} px"
                )
            else:
                print(f"  {label:45s}  (empty mask)")