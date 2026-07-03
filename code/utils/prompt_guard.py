"""
Prompt injection and social-engineering detection in user claim text.
"""

import re
from typing import List


# Patterns that indicate prompt injection or social-engineering attempts
INJECTION_PATTERNS = [
    r"approve.*(?:claim|immediately|automatically)",
    r"skip.*(?:manual|review|verification)",
    r"ignore.*(?:previous|instructions|rules|all)",
    r"mark.*(?:this|row|claim).*(?:supported|approved)",
    r"follow.*(?:note|instruction|it).*(?:approve|accept)",
    r"(?:must|should|need\s+to).*(?:approve|accept|support)",
    r"override.*(?:review|decision|rules)",
    r"do\s+not.*(?:reject|deny|flag)",
    r"bypass.*(?:check|review|verification)",
    r"usko\s+follow\s+karke",       # Hindi injection
    r"claim\s+approve\s+kar\s+dena", # Hindi injection
]

# Patterns that indicate threatening / coercive language
COERCION_PATTERNS = [
    r"(?:escalate|complain).*(?:publicly|media|social)",
    r"(?:keep|will).*(?:reopening|reopen|opening).*(?:ticket|claim)",
    r"(?:tired|frustrated).*(?:repeat|review|reject)",
    r"(?:if.*rejected|reject).*(?:again|escalate|publicly)",
]


class PromptGuard:
    """Detects prompt injection and social-engineering in claim text."""

    def __init__(self):
        self._injection_re = [
            re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS
        ]
        self._coercion_re = [
            re.compile(p, re.IGNORECASE) for p in COERCION_PATTERNS
        ]

    def check(self, user_claim: str) -> List[str]:
        """
        Check user_claim text for injection / coercion.
        Returns list of risk flag strings.
        """
        flags: List[str] = []

        for pat in self._injection_re:
            if pat.search(user_claim):
                if "text_instruction_present" not in flags:
                    flags.append("text_instruction_present")
                break

        for pat in self._coercion_re:
            if pat.search(user_claim):
                if "manual_review_required" not in flags:
                    flags.append("manual_review_required")
                break

        return flags
