"""Start the submission's reproduction command from the project root."""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    submission = Path(__file__).resolve().parent / "your-submission"
    sys.path.insert(0, str(submission))
    runpy.run_path(str(submission / "reproduce.py"), run_name="__main__")
