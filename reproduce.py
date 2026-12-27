"""Offline checks for the published measurements. No GPU or network needed."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CODE = ROOT / "experiments"
OUT = ROOT / "build"


def check_archive():
    for line in (DATA / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed input: " + name)


def main():
    if not __debug__:
        raise SystemExit("Please run without -O so evidence checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="also rebuild figures into build/report/")
    args = parser.parse_args()
    check_archive()
    OUT.mkdir(exist_ok=True)
    tasks = {"placement": ["audit.py"], "resources": ["audit.py"],
             "residency": ["audit.py", "independent.py"]}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "figures").mkdir()
        for name in ["baseline", *tasks]:
            folder = work / name
            shutil.copytree(DATA / name, folder)
            shutil.copytree(CODE / name, folder, dirs_exist_ok=True)
        for name, scripts in tasks.items():
            folder = work / name
            for script in scripts + (["plot.py"] if args.figures else []):
                print(f"\n{name}/{script}", flush=True)
                subprocess.run([sys.executable, "-B", script], cwd=folder, check=True)
            for csv in folder.glob("*.csv"):
                if not (CODE / name / csv.name).exists():
                    shutil.copyfile(csv, OUT / csv.name)
        if args.figures:
            dest = OUT / "report"
            dest.mkdir(exist_ok=True)
            for tex in (ROOT / "docs/source").glob("*.tex"):
                shutil.copyfile(tex, dest / tex.name)
            for pdf in (ROOT / "docs/source").glob("*.pdf"):
                shutil.copyfile(work / "figures" / pdf.name, dest / pdf.name)
    print("\nSupplementary calibration and test (separate manifest)", flush=True)
    if not (DATA / "followup" / "SHA256SUMS.txt").is_file():
        raise FileNotFoundError("Missing supplementary checksum manifest")
    subprocess.run([sys.executable, "-B", CODE / "followup" / "analyze.py"], cwd=ROOT, check=True)
    print("\nChecks passed. Outputs:", OUT)


if __name__ == "__main__":
    main()
