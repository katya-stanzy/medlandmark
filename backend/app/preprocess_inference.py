"""
preprocess_inference.py
-----------------------
Single source of truth for loading and preprocessing any pelvic X-ray image
into the format expected by the YOLO + MedSAM inference pipeline.

All supported formats are normalised to the same output:
    - Size:   1024 × 1024 px  (must match training resolution)
    - Mode:   RGB uint8
    - Range:  0 – 255, normalised by per-image maximum

Supported input formats
-----------------------
.jpg / .jpeg    Resized to 1024×1024, converted to RGB.
.png            Resized to 1024×1024, converted to RGB.
.dcm            VOI LUT windowing applied, MONOCHROME1 inversion handled,
                then normalised and resized to 1024×1024 RGB.

This module is imported by inference.py; it can also be run as a standalone
script to batch-preprocess a folder of images before inference.

Usage (standalone)
------------------
    # Single file:
    python preprocess_inference.py --input scan.dcm --output ./ready/

    # Custom size (must match training):
    python preprocess_inference.py --input scan.jpg --output ./ready/ --resize 640 640
"""

import os
import argparse

import numpy as np
from PIL import Image

PIPELINE_SIZE = (1024, 1024)   # width x height; must match training resolution

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".dcm"}


# ── Format-specific loaders ───────────────────────────────────────────────────

def _load_standard(path: str) -> np.ndarray:
    """Load a JPEG or PNG and return a uint8 greyscale array."""
    img = Image.open(path)
    # Convert to greyscale to keep normalisation consistent with DICOM path;
    # the final step converts everything to RGB.
    return np.array(img.convert("L"))


def _load_dicom(path: str) -> np.ndarray:
    """
    Load a DICOM and return a uint8 array after windowing + normalisation.

    Applies VOI LUT (respects WindowCenter / WindowWidth or embedded LUT tables)
    and corrects MONOCHROME1 inversion, matching the convention used in the
    training preprocessing notebooks.
    """
    try:
        import pydicom
        from pydicom.pixel_data_handlers.util import apply_voi_lut
    except ImportError:
        raise ImportError(
            "pydicom is required to load DICOM files.\n"
            "Install it with:  pip install pydicom"
        )

    ds = pydicom.dcmread(path)
    pixel_array = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)

    # Some DICOMs store inverted values (dark = high value)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixel_array = pixel_array.max() - pixel_array

    # Normalise to [0, 255]
    lo, hi = pixel_array.min(), pixel_array.max()
    pixel_array = (pixel_array - lo) / (hi - lo + 1e-8) * 255.0
    return pixel_array.astype(np.uint8)


# ── Core public function ──────────────────────────────────────────────────────

def preprocess_image(
    path: str,
    resize: tuple = PIPELINE_SIZE,
) -> Image.Image:
    """
    Load any supported X-ray image and return a pipeline-ready RGB PIL Image.

    The output is:
        - Resized to `resize` (default 1024x1024) using LANCZOS resampling
        - Normalised to [0, 255] using the per-image maximum
          (matches the normalisation in YOLODatasetBuilder._npz_to_jpg)
        - Converted to RGB (required by both YOLO and SAM)

    Resizing happens here — before the image reaches YOLO or SAM — so that
    both models receive an image in the same 1024x1024 coordinate space they
    were trained on. YOLO bounding boxes are therefore already in 1024x1024
    space and can be passed directly to SAM without any coordinate conversion.

    Parameters
    ----------
    path    : Path to the input image file.
    resize  : Target (width, height). Must match the dimensions used during
              training. Do not change unless models were retrained at a
              different resolution.

    Returns
    -------
    PIL.Image in RGB mode, ready to pass directly to YOLO and SAM.

    Raises
    ------
    ValueError    : Unsupported file extension.
    ImportError   : pydicom not installed when loading a .dcm file.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # ── Load to greyscale uint8 array ────────────────────────────────────────
    if ext in (".jpg", ".jpeg", ".png"):
        array = _load_standard(path)
    else:  # .dcm
        array = _load_dicom(path)

    # ── Normalise to [0, 255] using per-image maximum ─────────────────────────
    # Mirrors YOLODatasetBuilder._npz_to_jpg used during training:
    #   normalised = image * 255.0 / image.max()
    arr_float = array.astype(np.float32)
    arr_norm  = arr_float * 255.0 / (arr_float.max() + 1e-8)
    arr_uint8 = arr_norm.astype(np.uint8)

    # ── Resize to pipeline dimensions ────────────────────────────────────────
    pil_grey = Image.fromarray(arr_uint8)
    pil_grey = pil_grey.resize(resize, Image.Resampling.LANCZOS)

    # ── Convert to RGB ────────────────────────────────────────────────────────
    return pil_grey.convert("RGB")


# ── Batch / standalone save helper ───────────────────────────────────────────

def save_preprocessed(
    image: Image.Image,
    output_dir: str,
    name: str,
) -> str:
    """
    Save a preprocessed PIL Image as a JPEG in output_dir.

    Parameters
    ----------
    image       : RGB PIL Image returned by preprocess_image().
    output_dir  : Directory to write the JPEG into (created if absent).
    name        : Base filename without extension (e.g. the patient / scan ID).

    Returns
    -------
    Full path to the saved JPEG.
    """
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, name + ".jpg")
    image.save(save_path, format="JPEG")
    return save_path


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess a pelvic X-ray (JPG, PNG, or DICOM) into a "
            "1024x1024 RGB JPEG ready for YOLO + MedSAM inference."
        )
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to the input image (.jpg, .jpeg, .png, or .dcm)",
    )
    parser.add_argument(
        "--output", required=True,
        help="Directory where the preprocessed JPEG will be saved",
    )
    parser.add_argument(
        "--resize", nargs=2, type=int, default=list(PIPELINE_SIZE),
        metavar=("WIDTH", "HEIGHT"),
        help=(
            f"Target dimensions (default: {PIPELINE_SIZE[0]} {PIPELINE_SIZE[1]}). "
            "Must match training resolution."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    image = preprocess_image(args.input, resize=tuple(args.resize))

    base_name = os.path.splitext(os.path.basename(args.input))[0]
    saved_to  = save_preprocessed(image, args.output, base_name)

    print(f"Saved: {saved_to}  ({image.size[0]}x{image.size[1]} px, {image.mode})")