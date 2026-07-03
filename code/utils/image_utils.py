"""
Image loading and encoding utilities.
"""

import base64
import mimetypes
from pathlib import Path
from typing import List, Tuple, Optional

from config import IMAGES_DIR


def get_image_id(image_path: str) -> str:
    """Extract image ID from path (filename without extension)."""
    return Path(image_path).stem


def parse_image_paths(image_paths_str: str) -> List[str]:
    """Parse semicolon-separated image paths."""
    if not image_paths_str or image_paths_str.strip() == "":
        return []
    return [p.strip() for p in image_paths_str.split(";") if p.strip()]


def load_image_as_base64(image_path: str) -> Optional[str]:
    """Load an image file and return base64-encoded string."""
    full_path = IMAGES_DIR / image_path
    if not full_path.exists():
        print(f"  [WARN] Image not found: {full_path}")
        return None
    try:
        with open(full_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        print(f"  [WARN] Failed to load image {full_path}: {e}")
        return None


def get_mime_type(image_path: str) -> str:
    """Get MIME type for an image file."""
    mime, _ = mimetypes.guess_type(image_path)
    return mime or "image/jpeg"


def load_images_for_claim(image_paths_str: str) -> List[Tuple[str, str, str]]:
    """
    Load all images for a claim.
    Returns list of (image_id, base64_data, mime_type) tuples.
    """
    paths = parse_image_paths(image_paths_str)
    results = []
    for path in paths:
        img_id = get_image_id(path)
        b64 = load_image_as_base64(path)
        if b64:
            mime = get_mime_type(path)
            results.append((img_id, b64, mime))
    return results
