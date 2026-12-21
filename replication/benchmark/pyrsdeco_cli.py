"""The command line of pyrsdeco (python -m pyrsdeco) from any folder: adds the repository to the path."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pyrsdeco.__main__ import main  # noqa: E402

sys.exit(main(sys.argv[1:]))
