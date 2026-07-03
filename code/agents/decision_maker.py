"""
Decision Maker Agent – synthesises outputs from all agents into
the final structured verdict for each claim.

Validates all values against the allowed-value lists and merges
risk flags from multiple sources.
"""

from typing import Dict, List

import config


class DecisionMaker:
    """Combines VLM analysis, evidence checking, risk assessment, and
    prompt guard results into the final output row."""

    def decide(
        self,
        row: Dict,
        claim_info: Dict,
        vlm_result: Dict,
        history_flags: List[str],
        history_summary: str,
        injection_flags: List[str],
    ) -> Dict:
        """
        Produce the final output row for one claim.
        """
        claim_object = row.get("claim_object", "")

        # ── Extract VLM fields with defaults ──────────────────
        evidence_met = vlm_result.get("evidence_standard_met", False)
        evidence_reason = vlm_result.get(
            "evidence_standard_met_reason",
            "Unable to determine from images.",
        )
        issue_type = vlm_result.get("issue_type", "unknown")
        object_part = vlm_result.get("object_part", "unknown")
        claim_status = vlm_result.get("claim_status", "not_enough_information")
        justification = vlm_result.get(
            "claim_status_justification",
            "Automated review could not determine claim status.",
        )
        supporting_ids = vlm_result.get("supporting_image_ids", ["none"])
        valid_image = vlm_result.get("valid_image", True)
        severity = vlm_result.get("severity", "unknown")
        vlm_flags = vlm_result.get("image_risk_flags", [])

        # ── Validate against allowed values ───────────────────
        issue_type = self._validate(issue_type, config.ISSUE_TYPES, "unknown")
        parts = config.PARTS_BY_OBJECT.get(claim_object, config.CAR_PARTS)
        object_part = self._validate(object_part, parts, "unknown")
        claim_status = self._validate(
            claim_status, config.CLAIM_STATUSES, "not_enough_information"
        )
        severity = self._validate(severity, config.SEVERITIES, "unknown")

        # ── Merge risk flags ──────────────────────────────────
        all_flags: List[str] = []
        # VLM-detected flags
        if isinstance(vlm_flags, list):
            for f in vlm_flags:
                if f in config.RISK_FLAGS and f != "none" and f not in all_flags:
                    all_flags.append(f)
        # Per-image flags
        for img_analysis in vlm_result.get("per_image", []):
            for f in img_analysis.get("quality_flags", []):
                if f in config.RISK_FLAGS and f != "none" and f not in all_flags:
                    all_flags.append(f)
            if img_analysis.get("text_or_instructions_present"):
                if "text_instruction_present" not in all_flags:
                    all_flags.append("text_instruction_present")
            if not img_analysis.get("appears_original", True):
                if "non_original_image" not in all_flags:
                    all_flags.append("non_original_image")
            if not img_analysis.get("matches_claimed_object", True):
                if "wrong_object" not in all_flags:
                    all_flags.append("wrong_object")
            if not img_analysis.get("matches_claimed_part", True):
                if "wrong_object_part" not in all_flags:
                    all_flags.append("wrong_object_part")

        # Prompt-guard flags
        for f in injection_flags:
            if f not in all_flags:
                all_flags.append(f)

        # User-history flags
        for f in history_flags:
            if f in config.RISK_FLAGS and f != "none" and f not in all_flags:
                all_flags.append(f)

        # If user_history_risk is present, enrich justification
        if "user_history_risk" in all_flags and history_summary:
            if "user history" not in justification.lower():
                justification += f" User history note: {history_summary}"

        # ── Format supporting_image_ids ───────────────────────
        if isinstance(supporting_ids, list):
            supporting_ids = [s for s in supporting_ids if s]
            if not supporting_ids or supporting_ids == ["none"]:
                supporting_str = "none"
            else:
                supporting_str = ";".join(supporting_ids)
        else:
            supporting_str = str(supporting_ids) if supporting_ids else "none"

        # ── Format risk_flags ─────────────────────────────────
        if "_override_risk_flags" in vlm_result:
            risk_str = vlm_result["_override_risk_flags"]
        else:
            risk_str = ";".join(all_flags) if all_flags else "none"

        # ── Format booleans ───────────────────────────────────
        evidence_met_str = "true" if evidence_met else "false"
        valid_image_str = "true" if valid_image else "false"

        # ── Build output row ──────────────────────────────────
        return {
            "user_id": row.get("user_id", ""),
            "image_paths": row.get("image_paths", ""),
            "user_claim": row.get("user_claim", ""),
            "claim_object": claim_object,
            "evidence_standard_met": evidence_met_str,
            "evidence_standard_met_reason": evidence_reason,
            "risk_flags": risk_str,
            "issue_type": issue_type,
            "object_part": object_part,
            "claim_status": claim_status,
            "claim_status_justification": justification,
            "supporting_image_ids": supporting_str,
            "valid_image": valid_image_str,
            "severity": severity,
        }

    @staticmethod
    def _validate(value: str, allowed: List[str], default: str) -> str:
        """Ensure value is in allowed list; return default otherwise."""
        if not value:
            return default
        v = value.strip().lower()
        for a in allowed:
            if v == a.lower():
                return a
        return default
