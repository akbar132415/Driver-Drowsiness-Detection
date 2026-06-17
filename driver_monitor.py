"""Compatibility launcher for the Streamlit dashboard.

Run the production dashboard with:
    streamlit run dashboard.py
"""

import subprocess
import sys


def main() -> int:
    return subprocess.call([sys.executable, "-m", "streamlit", "run", "dashboard.py"])


if __name__ == "__main__":
    raise SystemExit(main())
