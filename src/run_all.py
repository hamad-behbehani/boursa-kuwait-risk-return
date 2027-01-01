"""Run the whole pipeline in order. Steps 1-3 need internet access to Yahoo Finance."""
import subprocess
import sys
from pathlib import Path

STEPS = ["fetch_prices.py", "clean_prices.py", "build_quarterly.py", "build_database.py", "ranking.py", "bank_selection.py", "regression_models.py",
         "regression_robustness.py", "classification_walkforward.py", "portfolio_check.py", "costs_liquidity.py",
         "make_charts.py", "make_dashboard_image.py", "build_site_data.py"]

if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else STEPS[0]
    here = Path(__file__).parent
    for step in STEPS[STEPS.index(start):]:
        print(f"\n>>> {step}")
        subprocess.run([sys.executable, str(here / step)], check=True, cwd=here)
