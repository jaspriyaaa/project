"""LUXURA AI entry point.  Run with:  python -m streamlit run app.py"""
import sys
from pathlib import Path

# Make sure `config` and `utils` import correctly regardless of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fashion_app import main  # noqa: E402

main()
