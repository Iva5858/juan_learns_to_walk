"""Put your measured weights into the MuJoCo model.
  1. In the BOM Sheet, fill in 'Measured each (g)' for what you have weighed (blank = keep the estimate).
  2. Download the BOM tab as CSV.
  3. python apply_masses.py BOM.csv mjcf/biped_v7.xml        -> writes mjcf/biped_v7_measured.xml
     (point scene.xml's <include file=...> at the new file, or rename it)
Each body's mass and inertia are scaled by (your total for that body / the model's mass for it); its centre of mass
stays where it is. Good for the usual few-percent differences; if one heavy part moves (e.g. a battery), ask for a rebuild."""
import csv, sys, collections
import xml.etree.ElementTree as ET
bom, xml = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else xml.replace(".xml", "_measured.xml")
grams = collections.defaultdict(float)
for r in csv.DictReader(open(bom, encoding="utf-8-sig")):
    body = (r.get("Sim body") or "").strip()
    if not body: continue
    grams[body] += float(str(r["Total used (g)"]).replace(",", ""))
per_body = {"torso": grams["torso"]}
for k in ("hip", "thigh", "shin", "foot"):                 # leg rows hold both sides
    per_body[f"left_{k}"] = per_body[f"right_{k}"] = grams[k] / 2.0
tree = ET.parse(xml, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
total_old = total_new = 0.0
for b in tree.getroot().iter("body"):
    name = b.get("name")
    if name not in per_body: continue
    inn = b.find("inertial")
    m_old = float(inn.get("mass")); m_new = per_body[name] / 1000.0; s = m_new / m_old
    inn.set("mass", f"{m_new:.5f}")
    inn.set("fullinertia", " ".join(f"{float(v) * s:.4e}" for v in inn.get("fullinertia").split()))
    total_old += m_old; total_new += m_new
    print(f"{name:12s} {m_old * 1000:8.1f} g -> {m_new * 1000:8.1f} g  ({(s - 1) * 100:+.1f} %)")
tree.write(out, encoding="unicode")
print(f"total {total_old * 1000:.1f} g -> {total_new * 1000:.1f} g; wrote {out}")
