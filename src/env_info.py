"""Write a compact hardware/software environment summary to results/environment.txt."""
import os
import platform
import sys

import matplotlib
import numpy
import pandas
import scipy
import sklearn

from . import config as C


def main():
    lines = [
        f"Python        : {sys.version.split()[0]}",
        f"Platform      : {platform.platform()}",
        f"Machine       : {platform.machine()}",
        f"Processor     : {platform.processor() or 'n/a'}",
        f"CPU cores     : {os.cpu_count()}",
    ]
    try:
        with open("/proc/meminfo") as f:
            kb = int(f.readline().split()[1])
        lines.append(f"RAM           : {kb / 1024**2:.1f} GB")
    except OSError:
        try:
            import subprocess
            b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
            lines.append(f"RAM           : {b / 1024**3:.1f} GB")
        except Exception:
            lines.append("RAM           : n/a")
    lines += [
        f"numpy         : {numpy.__version__}",
        f"pandas        : {pandas.__version__}",
        f"scipy         : {scipy.__version__}",
        f"scikit-learn  : {sklearn.__version__}",
        f"matplotlib    : {matplotlib.__version__}",
        f"Global seed   : {C.SEED}",
    ]
    txt = "\n".join(lines)
    (C.ROOT / "results" / "environment.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
