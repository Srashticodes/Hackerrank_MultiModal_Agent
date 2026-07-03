"""
Claim Extractor Agent – rule-based extraction of the actual damage claim
from the user conversation transcript. No API call required.
"""

import re
from typing import Dict


class ClaimExtractor:
    """Parses the user_claim conversation to extract structured claim details."""

    # Keywords that map to issue types
    ISSUE_KEYWORDS = {
        "dent": ["dent", "dented", "denting", "dab"],
        "scratch": ["scratch", "scratched", "scrape", "scraped", "mark"],
        "crack": ["crack", "cracked", "cracking"],
        "glass_shatter": ["shatter", "shattered", "shattering"],
        "broken_part": ["broken", "broke", "break", "toot", "missing"],
        "missing_part": ["missing", "gone", "not there", "came off", "faltan"],
        "torn_packaging": ["torn", "torn-open", "ripped", "phati", "opened"],
        "crushed_packaging": ["crushed", "crush", "smashed", "squeezed"],
        "water_damage": ["water", "wet", "liquid", "spill", "rain"],
        "stain": ["stain", "stained", "oily", "oil", "mark", "coffee"],
    }

    # Keywords for object parts
    PART_KEYWORDS = {
        "car": {
            "front_bumper": ["front bumper", "front side"],
            "rear_bumper": ["rear bumper", "back bumper", "behind", "parachoques trasero"],
            "door": ["door", "door panel"],
            "hood": ["hood", "bonnet", "top panel"],
            "windshield": ["windshield", "front glass", "windscreen"],
            "side_mirror": ["side mirror", "mirror"],
            "headlight": ["headlight", "head light", "front light"],
            "taillight": ["taillight", "tail light", "back light"],
            "fender": ["fender"],
            "quarter_panel": ["quarter panel"],
            "body": ["body", "body panel", "side panel"],
        },
        "laptop": {
            "screen": ["screen", "display", "pantalla", "monitor"],
            "keyboard": ["keyboard", "keys", "keycap", "tecla"],
            "trackpad": ["trackpad", "touchpad", "palm-rest"],
            "hinge": ["hinge"],
            "lid": ["lid", "cover", "outer"],
            "corner": ["corner"],
            "port": ["port", "usb"],
            "base": ["base", "bottom"],
            "body": ["body", "outer body", "casing"],
        },
        "package": {
            "box": ["box", "delivery box", "shipping box", "parcel"],
            "package_corner": ["corner", "package corner"],
            "package_side": ["side", "surface"],
            "seal": ["seal", "tape", "flap"],
            "label": ["label", "shipping label"],
            "contents": ["contents", "inside", "product inside", "item inside"],
            "item": ["item", "product", "inside"],
        },
    }

    def extract(self, row: Dict) -> Dict:
        """
        Extract structured claim info from the conversation.
        Returns dict with: claimed_issue, claimed_part, multi_part_claim,
                           detected_language, raw_claim_summary
        """
        claim_text = row.get("user_claim", "")
        claim_object = row.get("claim_object", "")

        # Detect language
        lang = self._detect_language(claim_text)

        # Extract issue type
        claimed_issue = self._extract_issue(claim_text)

        # Extract object part
        claimed_part = self._extract_part(claim_text, claim_object)

        # Detect multi-part claims
        multi = self._is_multi_part(claim_text)

        # Build summary
        summary = self._build_summary(claim_text)

        return {
            "user_id": row.get("user_id", ""),
            "claim_object": claim_object,
            "image_paths": row.get("image_paths", ""),
            "claimed_issue": claimed_issue,
            "claimed_part": claimed_part,
            "multi_part_claim": multi,
            "detected_language": lang,
            "raw_claim_summary": summary,
        }

    def _detect_language(self, text: str) -> str:
        """Simple language detection based on character patterns."""
        # Chinese characters
        if re.search(r"[\u4e00-\u9fff]", text):
            return "zh"
        # Hindi / Devanagari or Romanised Hindi markers
        hindi_markers = ["mein", "hai", "kiya", "nahi", "sirf", "haan",
                         "hua", "toh", "abhi", "aap", "bhi", "karna",
                         "mera", "meri", "upar", "karke"]
        lower = text.lower()
        if any(f" {m} " in f" {lower} " for m in hindi_markers):
            return "hi"
        # Spanish markers
        spanish_markers = ["mi ", "yo ", "quiero", "por favor", "daño",
                           "está", "parachoques", "si,", "reportar",
                           "despues", "caida", "pantalla", "cayo"]
        if any(m in lower for m in spanish_markers):
            return "es"
        return "en"

    def _extract_issue(self, text: str) -> str:
        """Extract the most likely issue type from conversation."""
        lower = text.lower()
        for issue, keywords in self.ISSUE_KEYWORDS.items():
            for kw in keywords:
                if kw in lower:
                    return issue
        return "unknown"

    def _extract_part(self, text: str, claim_object: str) -> str:
        """Extract the object part from conversation."""
        lower = text.lower()
        parts = self.PART_KEYWORDS.get(claim_object, {})
        for part, keywords in parts.items():
            for kw in keywords:
                if kw in lower:
                    return part
        return "unknown"

    def _is_multi_part(self, text: str) -> bool:
        """Detect if multiple parts are being claimed."""
        multi_indicators = [
            "two things", "two issues", "both",
            "first,", "second,", "and the",
            "also", "together",
        ]
        lower = text.lower()
        return any(ind in lower for ind in multi_indicators)

    def _build_summary(self, text: str) -> str:
        """Extract the customer's final claim statement."""
        # Get the last customer statement
        parts = re.split(r"\|", text)
        customer_parts = [
            p.strip() for p in parts
            if "customer:" in p.lower()
        ]
        if customer_parts:
            last = customer_parts[-1]
            last = re.sub(r"^Customer:\s*", "", last, flags=re.IGNORECASE)
            return last.strip()
        return text[:200]
