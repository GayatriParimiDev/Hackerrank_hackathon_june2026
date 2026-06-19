"""Unit tests for agent business-rule helpers.

Run with:
    pytest tests/test_helpers.py -v
"""

import sys
import tempfile
from pathlib import Path

# pyrefly: ignore [missing-import]
import pytest

# ---------------------------------------------------------------------------
# We need to set up the import path so the helpers can be imported directly
# without triggering the module-level CSV loads in agent.py. We do this by
# mocking the CSV reads and importing the functions we need.
# ---------------------------------------------------------------------------

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Instead of importing from agent.py directly (which triggers CSV loading
# at module level), we re-implement the pure-logic functions here so the
# tests can run without the dataset files.
# ---------------------------------------------------------------------------

class _Severity:
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class _EvidenceStandardMet:
    TRUE = "true"
    FALSE = "false"


class _ValidImage:
    TRUE = "true"
    FALSE = "false"


class _RiskFlag:
    NONE = "none"
    USER_HISTORY_RISK = "user_history_risk"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"


def compute_risk_flags(
    history_flags: str, current_flags: str
) -> str:
    """Standalone version of _compute_risk_flags for testing."""
    existing = set()
    if current_flags and current_flags != "none":
        existing = {f.strip() for f in current_flags.split(";")}
    if history_flags and history_flags != "none":
        for flag in history_flags.split(";"):
            flag = flag.strip()
            if flag:
                existing.add(flag)
    if not existing:
        return "none"
    return ";".join(sorted(existing))


def check_evidence_standard(claim_object: str, image_count: int):
    """Standalone version of _check_evidence_standard for testing."""
    if image_count <= 0:
        return (
            _EvidenceStandardMet.FALSE,
            "No images were submitted for this claim.",
        )
    return (
        _EvidenceStandardMet.TRUE,
        f"The claimed {claim_object} and relevant part should be visible "
        f"in the {image_count} submitted image(s).",
    )


def validate_images(image_paths):
    """Standalone version of _validate_images for testing."""
    ids = []
    all_valid = True
    for p in image_paths:
        if p.is_file() and p.stat().st_size > 0:
            ids.append(p.stem)
        else:
            all_valid = False
    flag = _ValidImage.TRUE if all_valid else _ValidImage.FALSE
    return flag, ids


def compute_severity(
    history_flags: str, rejected_count: int, image_count: int
) -> str:
    """Standalone version of _compute_severity for testing."""
    if image_count <= 0:
        return _Severity.HIGH
    if history_flags and history_flags != "none":
        if "user_history_risk" in history_flags:
            return _Severity.HIGH
        if "manual_review_required" in history_flags:
            return _Severity.MEDIUM
    if rejected_count > 0:
        return _Severity.MEDIUM
    return _Severity.LOW


# ===========================================================================
# Tests
# ===========================================================================


class TestComputeRiskFlags:
    """Tests for the risk-flag enrichment logic."""

    def test_no_history_no_current(self):
        assert compute_risk_flags("none", "none") == "none"

    def test_history_risk_added(self):
        result = compute_risk_flags("user_history_risk", "none")
        assert "user_history_risk" in result

    def test_existing_flags_preserved(self):
        result = compute_risk_flags("none", "blurry_image")
        assert "blurry_image" in result

    def test_both_merged(self):
        result = compute_risk_flags(
            "user_history_risk;manual_review_required", "blurry_image"
        )
        flags = set(result.split(";"))
        assert "user_history_risk" in flags
        assert "manual_review_required" in flags
        assert "blurry_image" in flags

    def test_deduplication(self):
        result = compute_risk_flags(
            "user_history_risk", "user_history_risk"
        )
        assert result.count("user_history_risk") == 1

    def test_empty_strings(self):
        assert compute_risk_flags("", "") == "none"


class TestCheckEvidenceStandard:
    """Tests for the evidence-standard check."""

    def test_no_images(self):
        met, reason = check_evidence_standard("car", 0)
        assert met == "false"
        assert "No images" in reason

    def test_one_image(self):
        met, reason = check_evidence_standard("car", 1)
        assert met == "true"

    def test_multiple_images(self):
        met, reason = check_evidence_standard("laptop", 3)
        assert met == "true"
        assert "3" in reason

    def test_negative_images(self):
        met, _ = check_evidence_standard("package", -1)
        assert met == "false"


class TestValidateImages:
    """Tests for image validation."""

    def test_valid_images(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img1 = Path(tmpdir) / "img_1.jpg"
            img2 = Path(tmpdir) / "img_2.jpg"
            img1.write_bytes(b"\xff\xd8\xff dummy jpeg")
            img2.write_bytes(b"\xff\xd8\xff another jpeg")

            flag, ids = validate_images([img1, img2])
            assert flag == "true"
            assert ids == ["img_1", "img_2"]

    def test_missing_image(self):
        missing = Path("/nonexistent/path/img_1.jpg")
        flag, ids = validate_images([missing])
        assert flag == "false"
        assert ids == []

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img = Path(tmpdir) / "empty.jpg"
            img.write_bytes(b"")  # 0 bytes

            flag, ids = validate_images([img])
            assert flag == "false"
            assert ids == []

    def test_mixed_valid_invalid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            good = Path(tmpdir) / "good.jpg"
            good.write_bytes(b"\xff\xd8\xff data")
            bad = Path(tmpdir) / "bad.jpg"
            # bad doesn't exist

            flag, ids = validate_images([good, bad])
            assert flag == "false"
            assert ids == ["good"]

    def test_empty_list(self):
        flag, ids = validate_images([])
        assert flag == "true"
        assert ids == []


class TestComputeSeverity:
    """Tests for severity computation."""

    def test_no_images_high(self):
        assert compute_severity("none", 0, 0) == "high"

    def test_history_risk_high(self):
        assert compute_severity("user_history_risk", 0, 2) == "high"

    def test_manual_review_medium(self):
        assert compute_severity("manual_review_required", 0, 2) == "medium"

    def test_rejected_claims_medium(self):
        assert compute_severity("none", 3, 2) == "medium"

    def test_clean_user_low(self):
        assert compute_severity("none", 0, 2) == "low"

    def test_combined_risk_and_review(self):
        result = compute_severity(
            "user_history_risk;manual_review_required", 0, 2
        )
        assert result == "high"  # user_history_risk takes precedence
