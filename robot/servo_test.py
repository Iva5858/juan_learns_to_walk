#!/usr/bin/env python3
"""Health test of single servos: compare a suspect one with its mirror (5 = right hip roll, 1 = left).

Hang the robot (feet off the ground): each servo moves a few degrees around where it is now. Stop the
dashboard first (it holds the serial ports). Run on the Pi:

    python3 -m robot.servo_test 5 1           # servo 5, then 1 for comparison; table at the end
    python3 -m robot.servo_test 5 --step 25   # smaller steps (counts; 1 count = 0.24 deg)
    python3 -m robot.servo_test 5 --hand      # torque off: turn the horn by hand, shows jumps in the sensor

Per servo: voltage, temperature, stored limits; sensor noise while holding; steps of +-step counts at
full speed (time to 90 %, overshoot, error left after 0.6 s, both directions); the same target reached
from above and from below (slack / dead band); a slow sweep (tracking lag). A worn servo shows up as a
big dead band or slack, a large error left over, slow or unequal directions, or a jumpy sensor.
Each servo goes limp at the end (--hold keeps it holding).
"""
import argparse
import statistics
import sys
import time

from robot import hiwonder
from robot.joints import BY_ID

DEG = 0.24          # degrees per count
TEMP_STOP = 55      # deg C: refuse to test a servo this hot


def find(ids):
    bus_of = {}
    for port in hiwonder.ports():
        try:
            bus = hiwonder.Bus(port)
        except Exception as e:
            print(f"can't open {port}: {e} (is the dashboard still running?)")
            continue
        for sid in ids:
            if sid not in bus_of and bus.ping(sid):
                bus_of[sid] = bus
    return bus_of


def read(bus, sid, n=1):
    vals = [p for p in (bus.position(sid) for _ in range(n)) if p is not None]
    return vals


def trace(bus, sid, seconds):
    """(t, position) as fast as the bus answers."""
    out, t0 = [], time.monotonic()
    while (t := time.monotonic() - t0) < seconds:
        p = bus.position(sid)
        if p is not None:
            out.append((t, p))
    return out


def step(bus, sid, start, target):
    """Full-speed step start -> target: time to 90 %, overshoot and final error (counts)."""
    bus.move(sid, start, 400)
    time.sleep(0.7)
    p0 = statistics.median(read(bus, sid, 5) or [start])
    bus.move(sid, target, 0)
    tr = trace(bus, sid, 0.6)
    if not tr:
        return None
    span = target - p0
    t90 = next((t for t, p in tr if (p - p0) / span >= 0.9), None) if span else None
    over = max(((p - target) * (1 if span > 0 else -1) for _, p in tr), default=0)
    final = statistics.median(p for _, p in tr[-5:]) - target
    return {"t90": t90, "over": max(0, over), "err": final, "moved": statistics.median(p for _, p in tr[-5:]) - p0}


def test(bus, sid, step_counts, hold):
    name = BY_ID[sid][0]
    print(f"\n=== servo {sid} ({name}) ===")
    temp, vin, info = bus.temperature(sid), bus.voltage(sid), bus.info(sid)
    print(f"  temperature {temp} C, voltage {vin} V, limits {info['angle_limits']}, offset {info['offset']}")
    if temp is not None and temp >= TEMP_STOP:
        print(f"  too hot (>= {TEMP_STOP} C): skipped")
        return None
    pos = read(bus, sid, 5)
    if not pos:
        print("  no position reply: skipped")
        return None
    here = int(statistics.median(pos))
    lo, hi = info["angle_limits"] or (0, 1000)
    centre = max(lo + step_counts + 10, min(hi - step_counts - 10, here))   # steps stay inside the stored limits
    r = {"sid": sid, "temp": temp, "vin": vin}

    bus.move(sid, centre, 600)                                  # torque on, hold here
    time.sleep(1.0)
    noise = read(bus, sid, 60)
    r["hold_err"] = statistics.median(noise) - centre
    r["noise"] = max(noise) - min(noise)
    print(f"  holding at {centre}: error {r['hold_err']:+.0f} counts, sensor spread {r['noise']} counts over 60 reads")

    ups, downs = [], []
    for _ in range(3):
        ups.append(step(bus, sid, centre - step_counts, centre + step_counts))
        downs.append(step(bus, sid, centre + step_counts, centre - step_counts))
    for label, rs in (("up  ", ups), ("down", downs)):
        rs = [x for x in rs if x]
        t90 = [x["t90"] for x in rs if x["t90"] is not None]
        print(f"  step {label} {2 * step_counts} counts: to 90 % in "
              + (f"{1000 * statistics.median(t90):.0f} ms" if t90 else "never")
              + f", overshoot {max(x['over'] for x in rs):.0f}, error left {statistics.median(x['err'] for x in rs):+.0f} counts"
              + " (runs: " + ", ".join(format(x["err"], "+.0f") for x in rs) + ")")
    r["t90_up"] = statistics.median([x["t90"] for x in ups if x and x["t90"] is not None] or [float("nan")])
    r["t90_dn"] = statistics.median([x["t90"] for x in downs if x and x["t90"] is not None] or [float("nan")])
    r["err_up"] = statistics.median(x["err"] for x in ups if x)
    r["err_dn"] = statistics.median(x["err"] for x in downs if x)

    # the same target from above and from below: the difference is slack + dead band
    finals = {}
    for side in (-1, 1):
        vals = []
        for _ in range(3):
            bus.move(sid, centre + side * step_counts, 300)
            time.sleep(0.5)
            bus.move(sid, centre, 300)
            time.sleep(0.8)
            vals.append(statistics.median(read(bus, sid, 7) or [centre]))
        finals[side] = statistics.median(vals)
    r["deadband"] = finals[1] - finals[-1]
    print(f"  target {centre} from below -> {finals[-1]:.0f}, from above -> {finals[1]:.0f}: dead band {abs(r['deadband']):.0f} counts")

    # slow sweep: 2*step counts over 1 s each way; lag = mean |position - commanded ramp|
    bus.move(sid, centre - step_counts, 400)
    time.sleep(0.6)
    lags = []
    for a, b in ((centre - step_counts, centre + step_counts), (centre + step_counts, centre - step_counts)):
        bus.move(sid, b, 1000)
        for t, p in trace(bus, sid, 1.0):
            lags.append(abs(p - (a + (b - a) * min(1.0, t / 1.0))))
        time.sleep(0.3)
    r["lag"] = statistics.mean(lags) if lags else float("nan")
    print(f"  slow sweep: mean lag {r['lag']:.1f} counts ({r['lag'] * DEG:.1f} deg)")

    bus.move(sid, centre, 400)
    time.sleep(0.5)
    if not hold:
        bus.set_torque(sid, False)
    r["temp_after"] = bus.temperature(sid)
    return r


def hand(bus, sid):
    """Torque off; the sensor while the horn is turned by hand. A worn potentiometer jumps or sticks."""
    bus.set_torque(sid, False)
    print(f"servo {sid} limp: turn the joint slowly through its range by hand. Ctrl-C to stop.")
    last, big = None, 0
    try:
        while True:
            p = bus.position(sid)
            if p is None:
                continue
            if last is not None and abs(p - last) > 15:
                big += 1
                print(f"  JUMP {last} -> {p} ({p - last:+d} counts)")
            if last is None or p != last:
                print(f"  {p:5d}  {p * DEG - 120:+7.1f} deg  " + "#" * max(0, min(60, p // 17)), flush=True)
            last = p
            time.sleep(0.02)
    except KeyboardInterrupt:
        print(f"\n{big} jumps over 15 counts")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", type=int, nargs="+", help="servo IDs (1-8)")
    ap.add_argument("--step", type=int, default=40, help="step size in counts (default 40 = 9.6 deg)")
    ap.add_argument("--hand", action="store_true", help="torque off, watch the sensor while turning by hand")
    ap.add_argument("--hold", action="store_true", help="keep holding at the end instead of going limp")
    a = ap.parse_args()
    bus_of = find(a.ids)
    missing = [s for s in a.ids if s not in bus_of]
    if missing:
        print(f"no answer from servo(s) {missing}: power, cable, or the dashboard holds the port")
    if not bus_of:
        sys.exit(1)
    if a.hand:
        hand(bus_of[a.ids[0]], a.ids[0])
        return
    input("Robot hung up, feet free? Each servo moves about +-%.0f deg. Enter to start, Ctrl-C to quit. " % (a.step * DEG))
    rows = []
    try:
        for sid in a.ids:
            if sid in bus_of:
                r = test(bus_of[sid], sid, a.step, a.hold)
                if r:
                    rows.append(r)
    except KeyboardInterrupt:
        for sid, bus in bus_of.items():
            bus.set_torque(sid, False)
        print("\nstopped, servos limp")
        return
    print("\nservo  volt  temp  hold err  spread  t90 up/down ms  err left up/down  dead band  sweep lag")
    for r in rows:
        print(f"{r['sid']:5d}  {r['vin'] or 0:4.1f}  {r['temp']}->{r['temp_after']}  {r['hold_err']:+8.0f}  {r['noise']:6d}"
              f"  {1000 * r['t90_up']:6.0f}/{1000 * r['t90_dn']:<6.0f}  {r['err_up']:+8.0f}/{r['err_dn']:<+8.0f}"
              f"  {abs(r['deadband']):9.0f}  {r['lag']:9.1f}")
    print("counts: 1 = 0.24 deg. Compare the suspect with its mirror; a healthy HTD-35H holds within a few counts.")


if __name__ == "__main__":
    main()
