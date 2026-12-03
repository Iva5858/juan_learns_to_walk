"""Health during a walk, from a robot log (robot/logs/*.npz): servo temperatures, battery voltage, Pi temperature and
CPU load, and the control loop's time per tick, each against the limit the robot acts on.

    python scripts/analysis/health_plot.py robot/logs/<log>.npz              # -> out/slides/health_<log>.png

Needs matplotlib (uv sync --extra plots).
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("log")
    p.add_argument("--out")
    a = p.parse_args()
    d = np.load(a.log, allow_pickle=True)
    n = min(len(d[k]) for k in ("t", "temp", "vin", "pi", "tick_ms", "link_s"))
    t = (d["t"] - d["t"][0])[:n]
    pi = dict(zip([str(x) for x in d["pi_fields"]], d["pi"][:n].T))
    temp, vin = d["temp"][:n], d["vin"][:n]
    fig, ax = plt.subplots(4, 1, figsize=(9.6, 7.2), sharex=True)
    for k, name in enumerate(str(j) for j in d["joints"]):
        ax[0].plot(t, temp[:, k], lw=1.1, label=name.replace("_", " "))
    ax[0].axhline(60, color="r", ls="--", lw=1)
    ax[0].text(t[-1], 60.5, "servo limit 60 °C: relax + lock", ha="right", va="bottom", fontsize=8, color="r")
    ax[0].set_ylabel("servo temp (°C)")
    ax[0].legend(ncol=4, fontsize=7, loc="lower right")
    ax[0].set_ylim(20, 65)
    ax[1].plot(t, np.nanmean(vin, 1), color="#2f4b7c", lw=1.3, label="battery at the servos (mean of 8)")
    ax[1].axhline(10.5, color="r", ls="--", lw=1)
    ax[1].text(t[-1], 10.6, "low battery 10.5 V", ha="right", va="bottom", fontsize=8, color="r")
    ax[1].set_ylabel("volts")
    ax[1].legend(fontsize=8, loc="lower left")
    ax[1].set_ylim(10, 13)
    ax[2].plot(t, pi["temp"], color="#d45087", lw=1.3, label="Pi CPU temperature (°C)")
    ax[2].plot(t, pi["cpu"], color="#665191", lw=1, label="Pi CPU load (%)")
    ax[2].axhline(75, color="r", ls="--", lw=1)
    ax[2].text(t[-1], 76, "Pi limit 75 °C: relax all", ha="right", va="bottom", fontsize=8, color="r")
    ax[2].legend(fontsize=8, loc="center left")
    ax[2].set_ylim(0, 85)
    ax[3].plot(t, d["tick_ms"][:n], color="#ffa600", lw=0.8, label="control loop time per tick")
    ax[3].axhline(20, color="r", ls="--", lw=1)
    ax[3].text(t[-1], 20.5, "budget 20 ms (50 Hz)", ha="right", va="bottom", fontsize=8, color="r")
    ax[3].set_ylabel("ms")
    ax[3].set_xlabel("time (s)")
    ax[3].legend(fontsize=8, loc="upper left")
    ax[3].set_ylim(0, 30)
    for x in ax:
        x.grid(alpha=0.3)
    fig.suptitle(f"Ongoing health monitoring during a walk ({Path(a.log).stem}), logged at 50 Hz on the Pi\n"
                 f"page link: longest gap {d['link_s'].max():.2f} s (stand still at 2 s, stop at 6 s); tilt stop at 40°; "
                 f"stale-sensor stop after 3 ticks; ended: {d['status']}", fontsize=8)
    fig.tight_layout()
    out = Path(a.out or f"out/slides/health_{Path(a.log).stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
