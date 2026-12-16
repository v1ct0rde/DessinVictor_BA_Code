"""Runs the scripts in order. Default: all analyses, tables and figures from the shipped analysis table.

  python run_all.py              03_Analysis + 04_Tables_and_figures (about one minute)
  python run_all.py --rebuild    first rebuilds the analysis table from 01_Data/01_Raw (02_Preparation)
The data collection (01_Collection/01_scrape.py) is never run from here: it sends ~250,000 requests to Steam.
01_Collection/02_export.py needs the raw response cache, which is not included.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
STEPS = {
    "02_Preparation": ["01_build_analysis_table.py"],
    "03_Analysis": ["01_sample_and_descriptives.py", "02_h0.py", "03_h1_did.py", "04_h1_event_study.py",
                    "05_robustness.py", "06_publisher_checks.py", "07_exploratory.py", "08_text_numbers.py",
                    "09_sensitivity_checks.py", "10_honestdid_export.py"],
    "04_Tables_and_figures": ["01_tables.py", "02_figures.py"],
}


def main():
    folders = list(STEPS) if "--rebuild" in sys.argv else ["03_Analysis", "04_Tables_and_figures"]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.time()
    for folder in folders:
        for script in STEPS[folder]:
            t = time.time()
            print(f"--- {folder}/{script}", flush=True)
            subprocess.run([sys.executable, script], cwd=CODE / folder, env=env, check=True, stdout=subprocess.DEVNULL)
            print(f"    {time.time() - t:.1f} s", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
