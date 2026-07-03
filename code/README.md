# Multi-Modal Evidence Review Pipeline

> **5-Stage Agentic Claim Verification System** — Verifies damage claims using images, conversation transcripts, user history, and evidence requirements.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    MAIN ORCHESTRATOR                        │
│                      (main.py)                              │
├─────────┬──────────┬──────────┬───────────┬─────────────────┤
│ Stage 1 │ Stage 2  │ Stage 3  │  Stage 4  │    Stage 5      │
│ Claim   │ Prompt   │  Risk    │  Vision   │   Decision      │
│ Extract │ Guard    │ Assess   │ Analyzer  │   Maker         │
│ (rules) │ (rules)  │ (rules)  │  (VLM)    │  (synthesis)    │
└─────────┴──────────┴──────────┴───────────┴─────────────────┘
     │          │          │          │              │
     ▼          ▼          ▼          ▼              ▼
  claim_info  injection  risk_flags  vlm_result   output.csv
              flags      + summary   (JSON)
```

### Pipeline Stages

| # | Agent | Description | API Calls |
|---|-------|-------------|-----------|
| 1 | **Claim Extractor** | Rule-based NLP: extracts issue type, object part, language from conversation | 0 |
| 2 | **Prompt Guard** | Detects prompt injection & social-engineering attempts in claim text | 0 |
| 3 | **Risk Assessor** | Evaluates user history for risk flags (rejection rate, claim frequency) | 0 |
| 4 | **Vision Analyzer** | Sends images + context to GPT-4o/Claude for structured damage analysis | 1/claim |
| 5 | **Decision Maker** | Merges all agent outputs, validates against allowed values, produces final row | 0 |

### Key Features

- **Multi-VLM Support**: Works with OpenAI GPT-4o (default) or Anthropic Claude
- **Async Concurrent Processing**: Processes multiple claims simultaneously with rate limiting
- **Prompt Injection Detection**: Catches attempts to manipulate claim outcomes via text
- **Multi-Language Support**: Handles English, Hindi, Spanish, and Chinese claims
- **Evidence Requirements Validation**: Cross-references against minimum evidence standards
- **User History Risk Scoring**: Flags high-risk users based on claim patterns
- **Graceful Degradation**: Fallback analysis when VLM calls fail
- **Structured JSON Output**: Validates all outputs against allowed value lists

---

## Quick Start

### 1. Install Dependencies

```bash
cd code
pip install -r requirements.txt
```

### 2. Set API Key

```bash
# Windows
set OPENAI_API_KEY=your-key-here

# Linux/Mac
export OPENAI_API_KEY=your-key-here
```

### 3. Run on Test Data

```bash
python main.py
```

This processes `dataset/claims.csv` and writes `output.csv` to the project root.

### 4. Run on Sample Data (with evaluation)

```bash
python main.py --sample
```

### 5. Evaluate Predictions

```bash
# Full pipeline evaluation (runs pipeline + compares)
python evaluation/main.py

# Evaluate existing predictions file
python evaluation/main.py --predictions ../output.csv
```

---

## Configuration

All settings are configurable via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | OpenAI API key (required for openai provider) |
| `ANTHROPIC_API_KEY` | — | Anthropic API key (required for anthropic provider) |
| `VLM_PROVIDER` | `openai` | VLM provider: `openai` or `anthropic` |
| `OPENAI_MODEL` | `gpt-4o` | OpenAI model name |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-20250514` | Anthropic model name |
| `MAX_CONCURRENT` | `5` | Max concurrent VLM requests |

---

## Project Structure

```
code/
├── main.py                         # Pipeline entry point
├── config.py                       # Configuration & constants
├── requirements.txt                # Python dependencies
├── .env.example                    # Example environment file
├── README.md                       # This file
├── agents/
│   ├── claim_extractor.py          # Stage 1: Claim extraction
│   ├── vision_analyzer.py          # Stage 4: VLM image analysis
│   ├── evidence_checker.py         # Evidence requirements validation
│   ├── risk_assessor.py            # Stage 3: User history risk
│   └── decision_maker.py           # Stage 5: Final synthesis
├── utils/
│   ├── image_utils.py              # Image loading & base64 encoding
│   ├── csv_handler.py              # CSV I/O utilities
│   └── prompt_guard.py             # Stage 2: Injection detection
└── evaluation/
    ├── main.py                     # Evaluation script
    └── evaluation_report.md        # Operational analysis
```

---

## Output Schema

Each row in `output.csv` contains:

| Column | Description |
|--------|-------------|
| `user_id` | User submitting the claim |
| `image_paths` | Submitted image paths |
| `user_claim` | Original conversation transcript |
| `claim_object` | car / laptop / package |
| `evidence_standard_met` | true/false — evidence sufficiency |
| `evidence_standard_met_reason` | Reason for evidence decision |
| `risk_flags` | Semicolon-separated risk flags |
| `issue_type` | Visible damage type |
| `object_part` | Relevant object part |
| `claim_status` | supported / contradicted / not_enough_information |
| `claim_status_justification` | Image-grounded explanation |
| `supporting_image_ids` | Supporting image IDs |
| `valid_image` | true/false — image usability |
| `severity` | none / low / medium / high / unknown |

---

## Cost & Performance

- **~$1.06** estimated cost for full test set (45 claims) with GPT-4o
- **~60-90 seconds** total runtime with 5 concurrent requests
- **1 VLM call per claim** — minimized through rule-based pre/post processing
- See `evaluation/evaluation_report.md` for detailed operational analysis
