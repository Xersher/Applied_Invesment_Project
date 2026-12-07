"""
00_run_all.py: runs the whole project in order, with one click (VS Code run button) or one command.

Run (from the project folder):
    python code/00_run_all.py                 every numbered script, in order (01, 02, ..., 22, 30, ...)
    python code/00_run_all.py 22 30           only the scripts whose number is listed
    python code/00_run_all.py 20-29           a range: here, every strategy
    python code/00_run_all.py --force         also redo the data steps whose output already exists
    python code/00_run_all.py --list          show the scripts in order and what is already done

How it finds the scripts: every file in code/ whose name starts with two digits and an underscore
(01_load_crsp.py, 22_s03_accounting.py, ...), in the order of the numbers. A new strategy saved as
23_s04_something.py is picked up automatically: nothing to change here.

Data steps (01-09) take time and their result never changes, so they are SKIPPED when their output file
already exists AND is newer than the script (a data script edited after its output was written is rerun
automatically; add --force to redo every data step). Strategies (20-29) and results (30-39) always run.
04_check_vs_french.py only writes a log, so it always runs (about a minute).
Each script runs as a separate process and writes its own log in output/logs/. The run stops at the
first script that fails, and says which one.
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import utils_paths as up

# output of each data step: if it exists, the step is skipped (unless --force)
OUTPUT_OF = {"01": up.CRSP_MONTHLY, "02": up.CRSP_PANEL, "03": up.FACTORS, "05": up.SPREADS,
             "06": up.SIGNALS_CRSP, "07": up.SIGNALS_COMPUSTAT}


def scripts() -> list[Path]:
    """Numbered scripts of code/, in order (00_run_all.py itself excluded)."""
    found = [p for p in up.CODE.glob("*.py") if re.match(r"^\d\d_", p.name) and not p.name.startswith("00_")]
    return sorted(found, key=lambda p: p.name)


def up_to_date(script: Path, out: Path) -> bool:
    """True if the output of a data step exists and was written after the script was last edited."""
    return out.exists() and out.stat().st_mtime >= script.stat().st_mtime


def wanted(num: str, selection: list[str]) -> bool:
    """True if the script number matches the selection ('22', '20-29'); everything if no selection."""
    if not selection:
        return True
    for s in selection:
        if "-" in s:
            lo, hi = s.split("-")
            if int(lo) <= int(num) <= int(hi):
                return True
        elif int(s) == int(num):
            return True
    return False


def main() -> None:
    args = sys.argv[1:]
    force = "--force" in args
    selection = [a for a in args if not a.startswith("--")]
    todo = [p for p in scripts() if wanted(p.name[:2], selection)]

    if "--list" in args:
        for p in scripts():
            out = OUTPUT_OF.get(p.name[:2])
            state = ("always runs" if out is None else "done (skipped)" if up_to_date(p, out)
                     else "TO DO (script newer than its output)" if out.exists() else "TO DO")
            print(f"  {p.name:32s} {state}")
        return
    if not todo:
        sys.exit(f"no script matches {selection}; see: python code/00_run_all.py --list")

    summary = []
    for p in todo:
        num = p.name[:2]
        print(f"\n{'=' * 100}\n{p.name}\n{'=' * 100}", flush=True)
        out = OUTPUT_OF.get(num)
        if out is not None and up_to_date(p, out) and not force:
            print(f"{out.name} already exists and is newer than {p.name} -> skipped (add --force to redo)")
            summary.append((p.name, "skipped", 0.0))
            continue
        t0 = time.time()
        r = subprocess.run([sys.executable, str(p)], cwd=up.ROOT)
        if r.returncode != 0:
            summary.append((p.name, "FAILED", time.time() - t0))
            print(f"\n{p.name} FAILED. Fix it, then rerun from there:  python code/00_run_all.py {num}-99")
            break
        summary.append((p.name, "ok", time.time() - t0))

    print(f"\n{'=' * 100}\nSummary (each script's printout is in output/logs/)")
    for name, state, sec in summary:
        print(f"  {name:32s} {state:8s} {sec:6.0f}s")
    if any(s == "FAILED" for _, s, _ in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()