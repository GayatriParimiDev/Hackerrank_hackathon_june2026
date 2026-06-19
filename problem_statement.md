# Problem Statement

**Multi‑Modal Evidence Review System**

Participants must build a production‑ready system that reads claim data and associated evidence, validates the evidence against configurable requirements, incorporates user claim‑history risk, and produces a structured prediction per claim.

### Input files (under `dataset/`)
1. **claims.csv** (and **sample_claims.csv**) – rows with:
   - `user_id`
   - `image_paths` – semi‑colon separated paths to evidence images.
   - `user_claim` – free‑form text describing the claim.
   - `claim_object` – the object being claimed (e.g., `car`, `laptop`, `package`).
2. **user_history.csv** – columns `user_id`, `prior_claims`, `risk_score` (numeric). If `risk_score` exceeds a threshold, the flag `user_history_risk;manual_review_required` must be added to `risk_flags`.
3. **evidence_requirements.csv** – columns `claim_object`, `min_images`, `required_angles`, etc. The system must verify that the claim meets the minimum evidence standards (`evidence_standard_met`).
4. **images/** – folder containing all referenced image files.

### Output (`output.csv`)
For every input row, output a new row with the original columns plus the following fields **exactly** in this order:

```
user_id,image_paths,user_claim,claim_object,

evidence_standard_met,risk_flags,issue_type,object_part,claim_status,
valid_image,severity,supporting_image_ids
```
All values must be lowercase strings and conform to the token lists defined in the specification (see §3 of the user request).

### Evaluation (`code/evaluation/main.py`)
- Run on `dataset/sample_claims.csv`.
- Compute **absolute accuracy**, **precision**, **recall**, and **macro‑F1** for the three categorical fields: `claim_status`, `issue_type`, `object_part`.
- Compare two prompt pipelines (zero‑shot vs. chain‑of‑thought) and report token usage, cost, runtime, and throttling handling.
- Summarize results in `code/evaluation/evaluation_report.md`.

### Requirements
- Deterministic where possible.
- Use environment variables for any API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).
- Robust error handling for missing files, invalid images, malformed CSV rows.
- No hard‑coded secrets; all configuration lives in `code/config.py`.
- Follow the strict schema token lists; reject any out‑of‑vocabulary values.

---
*The repository layout must remain exactly as described in the challenge description.*
