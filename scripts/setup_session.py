"""
scripts/setup_session.py  –  One-time login to save browser session.
Run this FIRST before anything else.
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scraper.session_manager import create_session_if_missing

if __name__ == "__main__":
    create_session_if_missing()
    print("Done. You can now run: python scripts/run_bot.py")