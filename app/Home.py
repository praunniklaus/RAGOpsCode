"""
InsightPDF — Intelligent PDF Search & Answers
Main entry point for the Streamlit app.

Run with:
    streamlit run app/Home.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import and run the home page
from app._home import main

if __name__ == "__main__":
    main()
