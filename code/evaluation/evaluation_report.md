# Operational Analysis Report

## Multi-Modal Evidence Review Pipeline — Evaluation Report

### System Architecture

The pipeline uses a **5-stage agentic architecture**:

| Stage | Agent | Type | API Calls |
|-------|-------|------|-----------|
| 1 | Claim Extractor | Rule-based NLP | 0 |
| 2 | Prompt Guard | Rule-based regex | 0 |
| 3 | Risk Assessor | Rule-based lookup | 0 |
| 4 | Vision Analyzer | VLM (GPT-4o / Claude) | 1 per claim |
| 5 | Decision Maker | Rule-based synthesis | 0 |

### Model Call Estimates

| Dataset | Claims | VLM Calls | Images Processed |
|---------|--------|-----------|------------------|
| sample_claims.csv | 20 | 20 | ~30 |
| claims.csv (test) | 45 | 45 | ~85 |
| **Total** | **65** | **65** | **~115** |

### Token Usage Estimates

Assuming GPT-4o with `detail=high` image processing:

| Component | Per Claim | Total (65 claims) |
|-----------|-----------|-------------------|
| System prompt | ~500 tokens | ~32,500 |
| User prompt (text) | ~400 tokens | ~26,000 |
| Images (avg 1.8/claim, high detail) | ~2,000 tokens/img | ~234,000 |
| **Total Input** | **~4,500** | **~292,500** |
| Output (JSON) | ~500 tokens | ~32,500 |
| **Total Output** | **~500** | **~32,500** |

### Cost Estimates

Using OpenAI GPT-4o pricing (as of June 2026):

| Item | Rate | Estimated Cost |
|------|------|----------------|
| Input tokens (~292K) | $2.50/1M tokens | ~$0.73 |
| Output tokens (~32K) | $10.00/1M tokens | ~$0.33 |
| **Total estimated cost** | | **~$1.06** |

Using Anthropic Claude Sonnet (alternative):

| Item | Rate | Estimated Cost |
|------|------|----------------|
| Input tokens (~292K) | $3.00/1M tokens | ~$0.88 |
| Output tokens (~32K) | $15.00/1M tokens | ~$0.49 |
| **Total estimated cost** | | **~$1.37** |

### Latency and Runtime

| Metric | Estimate |
|--------|----------|
| Per-claim VLM latency | 3-8 seconds |
| Concurrency level | 5 simultaneous |
| Total pipeline time (45 claims) | ~60-90 seconds |
| Total pipeline time (20 sample) | ~30-50 seconds |
| Pre/post processing overhead | <1 second |

### TPM/RPM Considerations

| Concern | Strategy |
|---------|----------|
| Rate limiting | Async semaphore limits to 5 concurrent requests |
| Token throughput | ~4,500 tokens/request × 5 concurrent ≈ 22,500 TPM |
| Retry logic | Exponential backoff (2s, 4s, 6s) with max 3 retries |
| Error handling | Fallback analysis for failed VLM calls |
| Caching | Not implemented (each claim is unique) |
| Batching | Not applicable (VLM processes one claim at a time) |

### Optimization Decisions

1. **Single VLM call per claim**: All images for a claim are sent in one request, avoiding redundant calls.
2. **Rule-based pre-processing**: Claim extraction, prompt guard, and risk assessment use zero API calls.
3. **Structured JSON output**: `response_format=json_object` ensures parseable output without retry for format issues.
4. **Concurrent processing**: asyncio with semaphore balances throughput against rate limits.
5. **Graceful degradation**: Failed VLM calls produce conservative fallback results instead of crashing.

### Areas for Future Improvement

- Image similarity detection to flag reused evidence across claims
- Response caching for repeated user/image combinations
- Confidence scoring with multi-model consensus
- Batch API support when available
- Fine-tuned smaller model for cost reduction
