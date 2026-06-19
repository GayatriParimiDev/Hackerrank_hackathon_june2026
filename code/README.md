# Multi-Modal Evidence Review System

A production-ready system for verifying damage claims using submitted images,
claim conversations, user history, and minimum evidence requirements.

Built for the **HackerRank Orchestrate** 24-hour hackathon (June 2026).

---

## Overview

This system processes insurance-style damage claims for three object types
(**cars**, **laptops**, **packages**) and determines whether submitted
photographic evidence supports, contradicts, or provides insufficient
information for each claim.

### Key Capabilities

- **Image evidence analysis** via a pluggable VLM (Vision-Language Model)
- **User-history risk enrichment** from `user_history.csv`
- **Evidence-standard validation** against `evidence_requirements.csv`
- **Image integrity checks** (missing files, empty files)
- **Severity scoring** based on risk flags and evidence quality
- **Structured output** with justifications and supporting image IDs

---

## Repository Layout

```text
.
├── AGENTS.md                           # AI coding tool rules + logging
├── problem_statement.md                # Full task spec and I/O schema
├── README.md                           # You are here
├── .env                                # Environment variables (not committed)
├── output.csv                          # Generated predictions
│
├── code/
│   ├── __init__.py                     # Python package marker
│   ├── config.py                       # Enums, path constants, validators
│   ├── utils.py                        # Logging, base64 encoding, CSV I/O
│   ├── agent.py                        # Core orchestration + business rules
│   ├── main.py                         # Inference entry point
│   └── evaluation/
│       ├── __init__.py
│       ├── main.py                     # Evaluation entry point
│       └── evaluation_report.md        # Generated metrics report
│
├── dataset/
│   ├── sample_claims.csv               # Labeled examples (dev/eval)
│   ├── claims.csv                      # Test inputs (no labels)
│   ├── user_history.csv                # Per-user risk context
│   ├── evidence_requirements.csv       # Min evidence rules
│   └── images/
│       ├── sample/                     # Images for sample_claims.csv
│       └── test/                       # Images for claims.csv
│
└── tests/
    └── test_helpers.py                 # Unit tests for business logic
```

---

## Setup

### Prerequisites

- **Python 3.10+**
- pip (or any Python package manager)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd hackerrank-orchestrate-june26

# Install dependencies
pip install pandas pydantic requests python-dotenv pytest
```

### Environment Variables

Create a `.env` file at the project root:

```env
# Required for real VLM integration (optional for stub mode)
OPENAI_API_KEY=your_api_key_here

# Optional: Anthropic, Google, etc.
# ANTHROPIC_API_KEY=your_key
# GOOGLE_API_KEY=your_key
```

> **Note:** The system runs in **stub mode** by default (deterministic
> responses without API calls). Set a valid API key and update `call_vlm()`
> in `code/agent.py` to enable real model inference.

---

## Usage

### Run Inference (generate output.csv)

```bash
python -m code.main
```

This reads `dataset/claims.csv`, processes each claim through the agent
pipeline, and writes `output.csv` at the repository root.

### Run Evaluation (against sample_claims.csv)

```bash
python -m code.evaluation.main
```

This runs the agent on `dataset/sample_claims.csv`, compares predictions
to ground-truth columns, computes metrics (accuracy, precision, recall, F1),
and generates `code/evaluation/evaluation_report.md`.

### Run Unit Tests

```bash
pytest tests/test_helpers.py -v
```

---

## Architecture

### Pipeline Flow

```
CSV Row --> Image Loading --> Prompt Building --> VLM Call --> Business Rules --> Output Row
                                                    |
                                        +-----------+-----------+
                                        |           |           |
                                   Risk Flags   Evidence    Severity
                                  (user hist)   Standard   Computation
```

### Components

| Module | Responsibility |
|--------|---------------|
| `config.py` | Schema enums (`IssueType`, `ObjectPart`, `ClaimStatus`, etc.), path constants, validation helpers |
| `utils.py` | Shared logging, base64 image encoding, CSV read/write utilities |
| `agent.py` | VLM interaction (stub), risk-flag enrichment, evidence checks, image validation, severity scoring, claim orchestration |
| `main.py` | Inference loop: reads claims.csv, calls `process_claim()`, writes output.csv |
| `evaluation/main.py` | Evaluation loop: runs agent on sample data, computes metrics, writes report |

### Business Rules

1. **Risk Flags** (`_compute_risk_flags`): Reads `history_flags` from
   `user_history.csv` and merges with VLM-detected flags.

2. **Evidence Standard** (`_check_evidence_standard`): Validates that at
   least one image is submitted per claim.

3. **Image Validation** (`_validate_images`): Checks that image files exist
   and are non-empty; extracts image IDs (filename stems).

4. **Severity** (`_compute_severity`): Heuristic scoring based on user
   history flags, rejected claim count, and image availability.

---

## Output Schema

The system produces one row per claim with these columns (in order):

| Column | Description |
|--------|------------|
| `user_id` | User submitting the claim |
| `image_paths` | Submitted image paths (semicolon-separated) |
| `user_claim` | Chat transcript about the issue |
| `claim_object` | `car`, `laptop`, or `package` |
| `evidence_standard_met` | `true` / `false` |
| `evidence_standard_met_reason` | Short reason for evidence decision |
| `risk_flags` | Semicolon-separated flags, or `none` |
| `issue_type` | Visible damage type |
| `object_part` | Relevant object part |
| `claim_status` | `supported` / `contradicted` / `not_enough_information` |
| `claim_status_justification` | Concise image-grounded explanation |
| `supporting_image_ids` | Image IDs (stems), or `none` |
| `valid_image` | `true` / `false` |
| `severity` | `none` / `low` / `medium` / `high` / `unknown` |

---

## Extending with a Real VLM

To replace the stub with a real model:

1. Open `code/agent.py`
2. Edit the `call_vlm()` function
3. Use the OpenAI, Anthropic, or Google API to send:
   - The `SYSTEM_PROMPT` as the system message
   - The constructed `prompt` as the user message
   - Base64-encoded images as vision content
4. Parse the model's JSON response into the expected dict format
5. Set your API key in `.env`

Example (OpenAI GPT-4o):

```python
import openai
import json

def call_vlm(prompt, images_base64):
    client = openai.OpenAI()
    content = [{"type": "text", "text": prompt}]
    for img in images_base64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img}"}
        })
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content}
        ],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)
```

---

## Testing

The test suite in `tests/test_helpers.py` covers:

- **`TestComputeRiskFlags`** - Flag merging, deduplication, empty inputs
- **`TestCheckEvidenceStandard`** - Zero/positive/negative image counts
- **`TestValidateImages`** - Valid files, missing files, empty files, mixed
- **`TestComputeSeverity`** - Risk-based, rejection-based, clean-user paths

Tests are self-contained and do not require dataset files or API keys.

---

## License

This project was developed for the HackerRank Orchestrate hackathon.
All rights reserved by the participant.
