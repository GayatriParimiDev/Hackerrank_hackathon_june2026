import base64
import logging
import os
from pathlib import Path
from typing import List, Tuple

# -----------------------------------------------------------------------------
#   Logging helper – writes structured entries to the shared log file (outside repo)
# -----------------------------------------------------------------------------

def get_shared_log_path() -> Path:
    """Return the absolute path of the shared log file.

    The location follows AGENTS.md rules: %USERPROFILE%\\hackerrank_orchestrate\\log.txt on Windows.
    """
    home = Path(os.path.expanduser("~"))
    return home / "hackerrank_orchestrate" / "log.txt"


def log_entry(message: str) -> None:
    """Append a plain‑text log entry to the shared log.

    This helper is lightweight – it does not enforce the full §5 format because
    those entries are added by the agent orchestrator itself. It is used for
    internal debugging and runtime diagnostics.
    """
    try:
        log_path = get_shared_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")
    except Exception as exc:
        # Fallback to stdout if logging fails – never raise to break the pipeline
        print(f"[LOGGING ERROR] {exc}")

# -----------------------------------------------------------------------------
#   Image utilities – read image file and return base64 string
# -----------------------------------------------------------------------------

def image_path_to_base64(image_path: Path) -> str:
    """Convert an image file to a base64‑encoded string.

    The VLM API expects raw bytes encoded as base64. If the file does not exist or
    cannot be read, an empty string is returned and a warning is logged.
    """
    try:
        with image_path.open("rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")
    except Exception as exc:
        log_entry(f"[WARNING] Failed to read image {image_path}: {exc}")
        return ""

# -----------------------------------------------------------------------------
#   CSV helpers – small wrappers for reading CSV rows as dicts
# -----------------------------------------------------------------------------

def read_csv_as_dicts(csv_path: Path) -> List[dict]:
    """Read a CSV file and return a list of dictionaries.

    The first row is assumed to be the header. Empty rows are ignored.
    """
    import csv

    rows: List[dict] = []
    with csv_path.open(newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            if any(row.values()):
                rows.append(row)
    return rows


def write_dicts_to_csv(csv_path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    """Write a list of dictionaries to CSV using the supplied field order.
    """
    import csv

    with csv_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

# -----------------------------------------------------------------------------
#   Misc helpers
# -----------------------------------------------------------------------------

def split_image_paths(paths_str: str) -> List[Path]:
    """Split a semicolon‑separated string of image relative paths into absolute Path objects.
    """
    if not paths_str:
        return []
    parts = [p.strip() for p in paths_str.split(";") if p.strip()]
    return [Path(p) for p in parts]
