"""
Multi-Modal Evidence Review Pipeline — Main Entry Point

Usage:
    python main.py                    # Process claims.csv → output.csv
    python main.py --sample           # Process sample_claims.csv (for testing)
    python main.py --input X --output Y  # Custom paths

Environment Variables:
    OPENAI_API_KEY      OpenAI API key (required if VLM_PROVIDER=openai)
    ANTHROPIC_API_KEY   Anthropic API key (required if VLM_PROVIDER=anthropic)
    VLM_PROVIDER        "openai" (default) or "anthropic"
    MAX_CONCURRENT      Max concurrent VLM requests (default: 5)
"""

import sys
import os
import asyncio
import argparse
import time
from pathlib import Path

# Ensure code/ is on the Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from agents.claim_extractor import ClaimExtractor
from agents.vision_analyzer import VisionAnalyzer
from agents.evidence_checker import EvidenceChecker
from agents.risk_assessor import RiskAssessor
from agents.decision_maker import DecisionMaker
from utils.csv_handler import (
    load_claims, load_user_history,
    load_evidence_requirements, write_output,
)
from utils.image_utils import load_images_for_claim
from utils.prompt_guard import PromptGuard


# ── Banner ────────────────────────────────────────────────────

BANNER = """
+--------------------------------------------------------------+
|       Multi-Modal Evidence Review Pipeline v1.0              |
|       5-Stage Agentic Claim Verification System              |
+--------------------------------------------------------------+
"""



async def process_single_claim(
    idx: int,
    row: dict,
    claim_extractor: ClaimExtractor,
    vision_analyzer: VisionAnalyzer,
    evidence_checker: EvidenceChecker,
    risk_assessor: RiskAssessor,
    decision_maker: DecisionMaker,
    prompt_guard: PromptGuard,
    semaphore: asyncio.Semaphore,
) -> dict:
    """Process a single claim through the 5-stage pipeline."""
    async with semaphore:
        user_id = row.get("user_id", "?")
        claim_object = row.get("claim_object", "")
        user_claim = row.get("user_claim", "")
        image_paths = row.get("image_paths", "")

        print(f"\n  [{idx+1}] Processing {user_id} | {claim_object} ...")

        # ── Stage 1: Claim Extraction (rule-based) ────────
        claim_info = claim_extractor.extract(row)
        print(f"      Stage 1 [OK] Claim: {claim_info['claimed_issue']} on {claim_info['claimed_part']}")

        # ── Stage 2: Prompt Guard (rule-based) ────────────
        injection_flags = prompt_guard.check(user_claim)
        if injection_flags:
            print(f"      Stage 2 [WARN] Injection detected: {injection_flags}")
        else:
            print(f"      Stage 2 [OK] No injection detected")

        # ── Stage 3: Risk Assessment (rule-based) ─────────
        history_flags, history_summary = risk_assessor.assess(user_id)
        if history_flags:
            print(f"      Stage 3 [WARN] Risk flags: {history_flags}")
        else:
            print(f"      Stage 3 [OK] No user-history risk")

        # ── Stage 4: Vision Analysis (VLM call) ──────────
        images = load_images_for_claim(image_paths)
        evidence_context = evidence_checker.format_requirements_for_prompt(
            claim_object, claim_info.get("claimed_issue", "unknown")
        )

        vlm_result = await vision_analyzer.analyze(
            images=images,
            claim_object=claim_object,
            user_claim=user_claim,
            evidence_context=evidence_context,
            claim_info=claim_info,
        )
        vlm_status = vlm_result.get("claim_status", "unknown")
        print(f"      Stage 4 [OK] VLM verdict: {vlm_status}")

        # ── Stage 5: Decision Synthesis ───────────────────
        final = decision_maker.decide(
            row=row,
            claim_info=claim_info,
            vlm_result=vlm_result,
            history_flags=history_flags,
            history_summary=history_summary,
            injection_flags=injection_flags,
        )
        print(f"      Stage 5 [OK] Final: {final['claim_status']} | severity={final['severity']}")

        return final


async def run_pipeline(input_csv: Path, output_csv: Path) -> dict:
    """Run the full pipeline on a CSV file."""
    print(BANNER)
    start_time = time.time()

    # ── Load reference data ───────────────────────────────
    print("Loading reference data...")
    user_history = load_user_history()
    evidence_reqs = load_evidence_requirements()

    # ── Load claims ───────────────────────────────────────
    print(f"\nLoading claims from {input_csv.name}...")
    claims = load_claims(input_csv)

    if not claims:
        print("  No claims found. Exiting.")
        return {}

    # ── Initialize agents ─────────────────────────────────
    print(f"\nInitializing 5-stage agent pipeline...")
    print(f"  VLM Provider: {config.VLM_PROVIDER}")
    print(f"  Model: {config.OPENAI_MODEL if config.VLM_PROVIDER == 'openai' else config.ANTHROPIC_MODEL}")
    print(f"  Concurrency: {config.MAX_CONCURRENT}")

    claim_extractor = ClaimExtractor()
    vision_analyzer = VisionAnalyzer()
    evidence_checker = EvidenceChecker(evidence_reqs)
    risk_assessor = RiskAssessor(user_history)
    decision_maker = DecisionMaker()
    prompt_guard = PromptGuard()

    # ── Process all claims concurrently ───────────────────
    semaphore = asyncio.Semaphore(config.MAX_CONCURRENT)
    print(f"\n{'='*60}")
    print(f"Processing {len(claims)} claims...")
    print(f"{'='*60}")

    tasks = [
        process_single_claim(
            idx, row,
            claim_extractor, vision_analyzer, evidence_checker,
            risk_assessor, decision_maker, prompt_guard,
            semaphore,
        )
        for idx, row in enumerate(claims)
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Handle any exceptions
    final_results = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            print(f"\n  [ERROR] Claim {i+1} failed: {r}")
            # Create a minimal fallback row
            row = claims[i]
            final_results.append({
                "user_id": row.get("user_id", ""),
                "image_paths": row.get("image_paths", ""),
                "user_claim": row.get("user_claim", ""),
                "claim_object": row.get("claim_object", ""),
                "evidence_standard_met": "false",
                "evidence_standard_met_reason": "Processing error; manual review required.",
                "risk_flags": "manual_review_required",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "Automated processing failed. Manual review required.",
                "supporting_image_ids": "none",
                "valid_image": "false",
                "severity": "unknown",
            })
        else:
            final_results.append(r)

    # ── Write output ──────────────────────────────────────
    print(f"\n{'='*60}")
    write_output(final_results, output_csv)

    elapsed = time.time() - start_time
    stats = vision_analyzer.get_stats()

    # ── Print summary ─────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Pipeline complete!")
    print(f"  Claims processed:   {len(final_results)}")
    print(f"  VLM calls made:     {stats['total_vlm_calls']}")
    print(f"  Input tokens:       ~{stats['total_input_tokens']:,}")
    print(f"  Output tokens:      ~{stats['total_output_tokens']:,}")
    print(f"  Total time:         {elapsed:.1f}s")
    print(f"  Output file:        {output_csv}")
    print(f"{'='*60}\n")

    return {
        "claims_processed": len(final_results),
        "elapsed_seconds": elapsed,
        **stats,
    }


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Multi-Modal Evidence Review Pipeline"
    )
    parser.add_argument(
        "--sample", action="store_true",
        help="Process sample_claims.csv instead of claims.csv",
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Custom input CSV path",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Custom output CSV path",
    )
    args = parser.parse_args()

    # Determine input/output paths
    if args.input:
        input_csv = Path(args.input)
    elif args.sample:
        input_csv = config.SAMPLE_CLAIMS_CSV
    else:
        input_csv = config.CLAIMS_CSV

    if args.output:
        output_csv = Path(args.output)
    else:
        output_csv = config.OUTPUT_CSV

    # Validate API keys
    provider = config.VLM_PROVIDER
    if provider == "openai" and not config.OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY environment variable is not set.")
        print("Set it with: set OPENAI_API_KEY=your-key-here")
        sys.exit(1)
    elif provider == "anthropic" and not config.ANTHROPIC_API_KEY:
        print("ERROR: ANTHROPIC_API_KEY environment variable is not set.")
        print("Set it with: set ANTHROPIC_API_KEY=your-key-here")
        sys.exit(1)
    elif provider == "mock":
        print("WARNING: No VLM API keys found. Running in high-fidelity mock/heuristic mode.")


    # Run the pipeline
    asyncio.run(run_pipeline(input_csv, output_csv))


if __name__ == "__main__":
    main()
