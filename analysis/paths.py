from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT / "archive"
OUTPUT = PROJECT / "output"
OUTPUT.mkdir(exist_ok=True)
