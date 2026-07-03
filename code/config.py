"""
Configuration and constants for Multi-Modal Evidence Review Pipeline.
"""

import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
CLAIMS_CSV = DATASET_DIR / "claims.csv"
SAMPLE_CLAIMS_CSV = DATASET_DIR / "sample_claims.csv"
USER_HISTORY_CSV = DATASET_DIR / "user_history.csv"
EVIDENCE_REQ_CSV = DATASET_DIR / "evidence_requirements.csv"
IMAGES_DIR = DATASET_DIR
OUTPUT_CSV = PROJECT_ROOT / "output.csv"

# ── Model Configuration ──────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# If no API key is provided, we fall back to "mock" mode
default_provider = "openai"
if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
    default_provider = "mock"

VLM_PROVIDER = os.getenv("VLM_PROVIDER", default_provider)  # "openai" or "anthropic" or "mock"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")


# ── Processing ────────────────────────────────────────────────
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "5"))
MAX_RETRIES = 3
RETRY_DELAY = 2.0
REQUEST_TIMEOUT = 90

# ── Allowed Values ────────────────────────────────────────────
CLAIM_STATUSES = ["supported", "contradicted", "not_enough_information"]

ISSUE_TYPES = [
    "dent", "scratch", "crack", "glass_shatter", "broken_part",
    "missing_part", "torn_packaging", "crushed_packaging",
    "water_damage", "stain", "none", "unknown",
]

CAR_PARTS = [
    "front_bumper", "rear_bumper", "door", "hood", "windshield",
    "side_mirror", "headlight", "taillight", "fender",
    "quarter_panel", "body", "unknown",
]

LAPTOP_PARTS = [
    "screen", "keyboard", "trackpad", "hinge", "lid",
    "corner", "port", "base", "body", "unknown",
]

PACKAGE_PARTS = [
    "box", "package_corner", "package_side", "seal",
    "label", "contents", "item", "unknown",
]

PARTS_BY_OBJECT = {
    "car": CAR_PARTS,
    "laptop": LAPTOP_PARTS,
    "package": PACKAGE_PARTS,
}

RISK_FLAGS = [
    "none", "blurry_image", "cropped_or_obstructed",
    "low_light_or_glare", "wrong_angle", "wrong_object",
    "wrong_object_part", "damage_not_visible", "claim_mismatch",
    "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk",
    "manual_review_required",
]

SEVERITIES = ["none", "low", "medium", "high", "unknown"]

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part", "claim_status",
    "claim_status_justification", "supporting_image_ids",
    "valid_image", "severity",
]
