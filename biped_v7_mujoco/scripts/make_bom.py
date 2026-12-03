"""Bill of materials for the sim robot, from parts.pkl (the same masses the MJCF was built from).
Leg rows count both sides (Qty 2 x per-side amount). Writes bom.csv and bom_rows.json (for the Sheet)."""
import pickle, collections, json, csv, re
P = pickle.load(open("/home/claude/robot/sim7/parts.pkl", "rb"))["parts"]
SRC = {}
for r in csv.DictReader(open("/mnt/user-data/outputs/v6/Mass_Table_v6.csv")): SRC.setdefault(r["part"], r["source"])

BODY = lambda link: link.split("_", 1)[1] if "_" in link else link      # left_hip -> hip
agg = collections.OrderedDict()
def add(key, body, qty, mass, **kw):
    k = (key, body)
    if k not in agg: agg[k] = dict(part=key, body=body, qty=0, mass=0.0, **kw)
    agg[k]["qty"] += qty; agg[k]["mass"] += mass

PRINT = {"PLA_body": "sliced, PLA, 4 walls, 20 % gyroid", "PLA_leg": "sliced, PLA, 4 walls, 25 % infill",
         "TPU": "sliced, TPU 95A, 3 walls, 20 % infill"}
SIM_SHAPE = "shape + collision"
SIM_LUMP = "mass only (at its real place)"
for p in P:
    n, b, m = p["name"], BODY(p["link"]), p["mass_g"]
    if p["kind"] == "structure":
        if n == "HTD-35H servo":
            add("HTD-35H servo", b, 1, m, mat="servo (bought)", src="datasheet 64 g", sim=SIM_SHAPE, cat=1)
        else:
            body_part = b == "torso"
            src = PRINT["TPU"] if p["material"] == "TPU" else PRINT["PLA_body" if body_part else "PLA_leg"]
            inside = n in ("head shelf v4", "debug-board holder")
            add(n, b, 1, m, mat="TPU 95A" if p["material"] == "TPU" else "PLA", src=src,
                sim="shape only (inside the head, no collision)" if inside else SIM_SHAPE, cat=0)
        continue
    # lumped
    if n.startswith("M2 x 8 screw + insert"):
        add("M2 x 8 socket-head screw", b, 1, 0.27, mat="steel", src="0.27 g each", sim=SIM_LUMP, cat=3)
        add("M2 heat-set insert", b, 1, 0.12, mat="brass", src="0.12 g each", sim=SIM_LUMP, cat=3); continue
    if re.match(r"M2 x (8|12) socket-head screw|M2 heat-set insert|M2 x 5 horn screw|HTD-35H horn", n):
        add(n, b, 1, m, mat="brass" if "insert" in n else "servo accessory" if n.endswith("horn") else "steel",
            src=SRC.get(n, ""), sim=SIM_LUMP, cat=3); continue
    if n.startswith("BusLinker"):
        add("BusLinker V2.2 debug board", b, 0, m, mat="PCB", src="8 g (estimate)", sim=SIM_LUMP, cat=2); continue
    if n.startswith("Dupont housing"):
        add("Dupont housings on the mic pins", b, 1, m, mat="nylon/brass", src=SRC.get(n, ""), sim=SIM_LUMP, cat=4); continue
    if n.startswith("cable") or n.startswith("connector"):
        if b != "torso": key = "servo leads + PH2.0 plugs + heat-shrink"
        elif "servo lead" in n: key = "servo lead A + PH2.0 plugs (torso part)"
        elif "USB" in n: key = "USB / USB-C cables and plugs"
        elif "jumper" in n or "ribbon" in n: key = "IMU + mic jumper wires, camera ribbon"
        else: key = "battery leads, XT60/XT30 + balance plugs, pigtails"
        add(key, b, 0, m, mat="copper / PVC", src="estimate from CAD length", sim=SIM_LUMP, cat=4); continue
    nice = {"battery 3S 2200 mAh (motors)": "LiPo 3S 2200 mAh (servos)", "battery 3S 650 mAh (Pi)": "LiPo 3S 650 mAh (Pi)",
            "Adafruit LSM9DS1 IMU (3387), headers soldered pins up": "Adafruit LSM9DS1 IMU (3387)",
            "INMP441 I2S microphone module, headers soldered": "INMP441 I2S microphone",
            "speaker 20 x 30 x 4.5 mm, 8 ohm 1.5 W (uxcell)": "speaker 20 x 30 mm, 8 ohm",
            "MAX98357A I2S amplifier board, taped upright to the front of the speaker box (wires soldered)": "MAX98357A I2S amplifier"}.get(n, n)
    mat = "LiPo pack" if "battery" in n else "speaker" if "speaker" in n else "PCB"
    add(nice, b, 1, m, mat=mat, src=SRC.get(n, ""), sim=SIM_LUMP, cat=2)

for v in agg.values():
    if v["qty"] == 0: v["qty"] = 1 if v["body"] == "torso" else 2      # aggregated sets: one per body (per side on the legs)
rows = list(agg.values())
# legs: the two sides are identical -> one row, Qty doubled; per-side cable sets count as 1 per side
legs = collections.OrderedDict()
out = []
for v in rows:
    if v["body"] == "torso": out.append(dict(v, each=v["mass"] / v["qty"])); continue
    k = (v["part"], v["body"])
    if k in legs: legs[k]["qty"] += v["qty"]; legs[k]["mass"] += v["mass"]
    else: legs[k] = dict(v); out.append(legs[k])
for v in out:
    v["each"] = v["mass"] / v["qty"]
ORDER = {"torso": 0, "hip": 1, "thigh": 2, "shin": 3, "foot": 4}
out.sort(key=lambda v: (v["cat"], ORDER[v["body"]], -v["each"] * v["qty"]))
tot = sum(v["mass"] for v in out)
print(f"{len(out)} rows, total {tot:.1f} g")
for v in out: print(f'{v["part"][:48]:48s} {v["body"]:6s} x{v["qty"]:<3d} {v["each"]:8.2f} {v["mass"]:8.2f}')
HDR = ["Part", "Qty", "Est. each (g)", "Measured each (g)", "Total used (g)", "Sim body", "Material", "Weight source / print settings", "In the sim as", "Est. total (g)"]
with open("/home/claude/robot/sim7/bom.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(HDR)
    for v in out: w.writerow([v["part"], v["qty"], round(v["each"], 2), "", round(v["mass"], 2), v["body"], v["mat"], v["src"], v["sim"], round(v["mass"], 2)])
json.dump([[v["part"], v["qty"], round(v["each"], 2), v["body"], v["mat"], v["src"], v["sim"]] for v in out],
          open("/home/claude/robot/sim7/bom_rows.json", "w"))
