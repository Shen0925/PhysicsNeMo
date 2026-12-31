"""Experiments and archive checks. The default action never starts training."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

HERE = Path(__file__).resolve().parent
os.environ.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                  OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
os.environ.setdefault("MPLCONFIGDIR", str(HERE/"output"/"mpl_cache"))


def run(folder, *args):
    print(f"\n[{folder}] python {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-B", "-u", *args], cwd=HERE/folder, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="check",
                        choices=["check", "figures", "diagnostics", "smoke", "train", "analyze", "all"])
    parser.add_argument("experiment", nargs="?", choices=["1", "2", "3"])
    opts = parser.parse_args()
    action, num = opts.action, opts.experiment
    if not __debug__:
        parser.error("Run without -O so numerical checks stay enabled.")
    if action in {"check", "figures", "diagnostics"}:
        if num:
            parser.error("This action needs no experiment number.")
        if action == "check":
            run(".", "check.py")
        elif action == "figures":
            for module in ("wake_figures", "channel_figures"):
                run("analysis", module+".py")
            print("Figures 1-8:", HERE/"output"/"figures")
        else:
            run("analysis", "diagnostics.py")
            print("Channel diagnostics:", HERE/"output"/"diagnostics.json")
        return
    if not num:
        parser.error("Specify experiment 1, 2 or 3.")
    folder = "exp"+num
    if num == "3":
        if action == "analyze":
            run("analysis", "metrics.py")
        elif action == "smoke":
            run(folder, "train.py", "--smoke")
        else:
            run(folder, "train.py")  # the original entry point includes evaluation and plots
        return
    run(".", "prepare_data.py")
    if action == "smoke":
        if num == "1":
            run(folder, "verify.py")
        else:
            run(folder, "-c", "from validation import test_autograd; test_autograd()")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run(folder, "train.py", "--root", "smoke/"+stamp, "--seeds", "11", "--steps", "10")
        return
    if action == "all":
        run(folder, "-c", "import torch, numpy, pandas, matplotlib, physicsnemo")
    if action in ("train", "all"):
        if num == "1":
            for kind in ("basic", "nemo"):
                run(folder, "train.py", "--kinds", kind)
        else:
            run(folder, "train.py")
    if action in ("all", "analyze"):
        kinds = ("basic", "nemo") if num == "1" else ("nemo",)
        for k in kinds:
            for seed in (11, 22, 33):
                pt = HERE/folder/"runs"/f"{k}_{seed}"/"state.pt"
                if not pt.exists():
                    parser.error(f"Missing {pt}. Use 'python run.py check' for archived results or train first.")
        if num == "1":
            run(folder, "evaluate.py", "--aggregate")
            run(folder, "reference.py")
            run(folder, "figures.py")
            run(folder, "verify.py", "--final")
        else:
            run(folder, "validation.py")
            run(folder, "evaluate.py")
            run(folder, "figures.py")
            run(folder, "verify.py")


if __name__ == "__main__":
    main()
