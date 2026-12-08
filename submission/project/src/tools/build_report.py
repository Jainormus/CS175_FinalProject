"""Renders the report and the individual contribution page to PDF with headless Chrome (run from the repository root).
Output: submission/FinalReport.pdf, submission/IndividualContribution_58636917.pdf"""
import os, subprocess
from pathlib import Path

CHROME = next(p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"] if os.path.exists(p))
JOBS = [("submission/report/report.html", "submission/FinalReport.pdf"),
        ("submission/report/individual.html", "submission/IndividualContribution_58636917.pdf")]

for src, dst in JOBS:
    for f in (src, "submission/report/style.css"):
        assert "\u2014" not in open(f, encoding="utf-8").read(), f"em dash in {f}"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={Path(dst).resolve()}", Path(src).resolve().as_uri()], check=True, capture_output=True)
    print("wrote", dst)
