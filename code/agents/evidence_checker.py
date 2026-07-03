"""
Evidence Checker Agent – validates image evidence against the
minimum evidence requirements from evidence_requirements.csv.
"""

from typing import Dict, List


class EvidenceChecker:
    """Rule-based checker that validates VLM output against evidence requirements."""

    def __init__(self, requirements: List[Dict]):
        self.requirements = requirements
        self._index = self._build_index(requirements)

    def _build_index(self, reqs: List[Dict]) -> Dict:
        """Index requirements by (claim_object, applies_to) for quick lookup."""
        idx = {}
        for r in reqs:
            obj = r.get("claim_object", "all")
            applies = r.get("applies_to", "")
            idx.setdefault(obj, []).append({
                "id": r.get("requirement_id", ""),
                "applies_to": applies,
                "min_evidence": r.get("minimum_image_evidence", ""),
            })
        return idx

    def get_relevant_requirements(self, claim_object: str, issue_type: str) -> List[Dict]:
        """Get relevant evidence requirements for this claim."""
        relevant = []
        # Get 'all' requirements
        for req in self._index.get("all", []):
            relevant.append(req)
        # Get object-specific requirements
        for req in self._index.get(claim_object, []):
            applies = req["applies_to"].lower()
            # Check if the issue type matches the applies_to field
            if issue_type in applies or self._issue_matches_category(issue_type, applies):
                relevant.append(req)
        return relevant

    def _issue_matches_category(self, issue: str, category: str) -> bool:
        """Check if an issue type matches a broad evidence category."""
        mappings = {
            "dent": ["dent or scratch", "body panel", "general"],
            "scratch": ["dent or scratch", "body panel", "general"],
            "crack": ["crack, broken, or missing", "glass", "screen"],
            "glass_shatter": ["crack, broken, or missing", "glass"],
            "broken_part": ["crack, broken, or missing", "hinge", "body"],
            "missing_part": ["crack, broken, or missing", "contents"],
            "torn_packaging": ["crushed, torn, or seal", "exterior"],
            "crushed_packaging": ["crushed, torn, or seal", "exterior"],
            "water_damage": ["water, stain, or label"],
            "stain": ["water, stain, or label"],
        }
        cats = mappings.get(issue, [])
        return any(c in category for c in cats)

    def format_requirements_for_prompt(self, claim_object: str, claimed_issue: str) -> str:
        """Format relevant requirements as text for VLM prompt context."""
        reqs = self.get_relevant_requirements(claim_object, claimed_issue)
        if not reqs:
            return "Standard evidence review applies."
        lines = []
        for r in reqs:
            lines.append(f"- [{r['id']}] {r['min_evidence']}")
        return "\n".join(lines)
