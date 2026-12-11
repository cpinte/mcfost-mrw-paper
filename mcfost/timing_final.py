"""Run times of the temperature step from run_timing_final.sh (labels tf_*, one session, seeds 1-3).
Prints mean, standard deviation and range per scheme and optical depth, and the speed-ups against standard MC.
Usage: python3 timing_final.py [Z5]   (writes results/timing_final[_Z5].txt; Z5: labels tfZ5_*, dark-zone threshold 5000)
"""
import glob
import os
import re
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [("tf_std", "standard MC"),
        ("tf_g2old", "gamma 2 original"), ("tf_g2any", "gamma 2 any interaction"), ("tf_g2fin", "gamma 2 no cutoff"),
        ("tf_g5old", "gamma 5 original"), ("tf_g5any", "gamma 5 any interaction"), ("tf_g5fin", "gamma 5 no cutoff"),
        ("tf_g10old", "gamma 10 original"), ("tf_g10old30", "gamma 10 original, 30 int."),
        ("tf_c5", "final, gamma <= 5"), ("tf_c10", "final, gamma 10")]
TAUS = ("1e5", "1e6", "1e9")


def seconds(log):
    m = re.search(r"Temperature calculation complete in\s+(.*)", open(log).read())
    if not m:
        return np.nan
    t = m.group(1)
    hms = re.match(r"(\d+)h\s+(\d+)m\s+([\d.]+)s", t)
    return 3600 * int(hms[1]) + 60 * int(hms[2]) + float(hms[3]) if hms else float(t.rstrip("s"))


SUFFIX = sys.argv[1] if len(sys.argv) > 1 else ""


def times(label, tau):
    label = label.replace("tf_", f"tf{SUFFIX}_", 1)
    return np.array([seconds(f) for f in sorted(glob.glob(f"{HERE}/runs/{label}_t{tau}_s[0-9].log"))])


if __name__ == "__main__":
    out = open(f"{HERE}/results/timing_final{'_' + SUFFIX if SUFFIX else ''}.txt", "w")

    def log(s=""):
        print(s)
        out.write(s + "\n")

    log("# temperature step [s], 8 threads, one session: mean +- std (n) [min-max]; speed-up = std MC / scheme")
    ref = {tau: times("tf_std", tau).mean() for tau in TAUS}
    for lab, name in ROWS:
        cells = []
        for tau in TAUS:
            t = times(lab, tau)
            if t.size == 0:
                cells.append(f"{'-':>28s}")
                continue
            cells.append(f"{t.mean():6.1f} +- {t.std(ddof=1) if t.size > 1 else 0:4.1f} ({t.size}) "
                         f"x{ref[tau] / t.mean():4.2f}")
        log(f"{name:28s} " + "  ".join(cells))
    log("# relative scatter (std / mean) per scheme and tau, %")
    for lab, name in ROWS:
        log(f"{name:28s} " + " ".join(f"{100 * t.std(ddof=1) / t.mean():5.1f}" if (t := times(lab, tau)).size > 1
                                       else "   - " for tau in TAUS))
