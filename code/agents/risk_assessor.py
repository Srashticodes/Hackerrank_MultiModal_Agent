"""
Risk Assessor Agent – evaluates user history to produce risk flags
and context for the final decision. No API call required.
"""

from typing import Dict, List, Tuple


class RiskAssessor:
    """Rule-based risk assessment from user_history.csv data."""

    def __init__(self, user_history: Dict[str, Dict]):
        self.history = user_history

    def assess(self, user_id: str) -> Tuple[List[str], str]:
        """
        Assess risk for a user.
        Returns (risk_flags, risk_summary).
        """
        record = self.history.get(user_id)
        if not record:
            return [], "No user history available."

        flags: List[str] = []
        notes: List[str] = []

        # Parse numeric fields
        past = int(record.get("past_claim_count", 0))
        accepted = int(record.get("accept_claim", 0))
        manual = int(record.get("manual_review_claim", 0))
        rejected = int(record.get("rejected_claim", 0))
        recent = int(record.get("last_90_days_claim_count", 0))
        history_flags = record.get("history_flags", "none")
        summary = record.get("history_summary", "")

        # Check history_flags from CSV
        if history_flags and history_flags != "none":
            for flag in history_flags.split(";"):
                flag = flag.strip()
                if flag and flag not in flags:
                    flags.append(flag)

        # High rejection rate
        if past > 0 and rejected / past > 0.3:
            if "user_history_risk" not in flags:
                flags.append("user_history_risk")
            notes.append(f"High rejection rate ({rejected}/{past} claims rejected)")

        # High recent activity
        if recent >= 4:
            if "user_history_risk" not in flags:
                flags.append("user_history_risk")
            notes.append(f"High recent claim volume ({recent} in last 90 days)")

        # Many manual reviews
        if manual >= 2:
            if "manual_review_required" not in flags:
                flags.append("manual_review_required")
            notes.append(f"Multiple prior manual reviews ({manual})")

        # Build risk summary
        if notes:
            risk_summary = "; ".join(notes) + f". History: {summary}"
        else:
            risk_summary = summary or "No notable risk."

        return flags, risk_summary
