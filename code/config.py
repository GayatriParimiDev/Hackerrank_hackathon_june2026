import enum
from pathlib import Path

# -----------------------------------------------------------------------------
#   Schema Enums – strict allowed values (lower‑case strings)
# -----------------------------------------------------------------------------

class EvidenceStandardMet(str, enum.Enum):
    TRUE = "true"
    FALSE = "false"

class RiskFlag(str, enum.Enum):
    NONE = "none"
    CLAIM_MISMATCH = "claim_mismatch"
    USER_HISTORY_RISK = "user_history_risk"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"
    WRONG_ANGLE = "wrong_angle"
    DAMAGE_NOT_VISIBLE = "damage_not_visible"
    BLURRY_IMAGE = "blurry_image"
    POSSIBLE_MANIPULATION = "possible_manipulation"
    CROPPED_OR_OBSTRUCTED = "cropped_or_obstructed"
    TEXT_INSTRUCTION_PRESENT = "text_instruction_present"

class IssueType(str, enum.Enum):
    DENT = "dent"
    SCRATCH = "scratch"
    CRACK = "crack"
    BROKEN_PART = "broken_part"
    STAIN = "stain"
    CRUSHED_PACKAGING = "crushed_packaging"
    TORN_PACKAGING = "torn_packaging"
    WATER_DAMAGE = "water_damage"
    UNKNOWN = "unknown"
    NONE = "none"

class ObjectPart(str, enum.Enum):
    # Car parts
    REAR_BUMPER = "rear_bumper"
    FRONT_BUMPER = "front_bumper"
    WINDSHIELD = "windshield"
    SIDE_MIRROR = "side_mirror"
    HEADLIGHT = "headlight"
    DOOR = "door"
    HOOD = "hood"
    # Laptop parts
    SCREEN = "screen"
    HINGE = "hinge"
    KEYBOARD = "keyboard"
    CORNER = "corner"
    TRACKPAD = "trackpad"
    # Package parts
    PACKAGE_CORNER = "package_corner"
    SEAL = "seal"
    PACKAGE_SIDE = "package_side"
    CONTENTS = "contents"
    BOX = "box"

class ClaimStatus(str, enum.Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFORMATION = "not_enough_information"

class ValidImage(str, enum.Enum):
    TRUE = "true"
    FALSE = "false"

class Severity(str, enum.Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"

# -----------------------------------------------------------------------------
#   Path constants – absolute locations resolved from repo root
# -----------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
OUTPUT_CSV = REPO_ROOT / "output.csv"

# -----------------------------------------------------------------------------
#   Validation helpers – guarantee that only allowed tokens are ever written
# -----------------------------------------------------------------------------

def validate_enum(value: str, enum_cls: enum.EnumMeta) -> str:
    """Return a valid enum member value or raise ValueError.

    Args:
        value: The raw string (may be any case).
        enum_cls: The Enum class to validate against.
    """
    try:
        return enum_cls(value.lower()).value
    except ValueError as exc:
        raise ValueError(f"Invalid value '{value}' for {enum_cls.__name__}") from exc
