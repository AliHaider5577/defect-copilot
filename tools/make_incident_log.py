"""Generate the SYNTHETIC incident log used by the agent (knowledge/incidents.csv).

Deterministic (fixed seed), so everyone gets the same file. A few patterns are planted on purpose,
so there is something real for the agent to find:
- metal_nut line MN-2: a burst of "flip" incidents in November (worn orientation wiper)
- screw line SC-1: thread_side incidents rising in December (die misalignment)
- wood line WD-1: scratch incidents every ~60 operating hours (sanding belt wear)

Run:  python tools/make_incident_log.py
"""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "knowledge" / "incidents.csv"

# (cause, action, manual section) per product/defect type, most frequent cause first
CAUSES = {
    "metal_nut": {
        "bent": [("worn stamping die", "die insert reground", "MN-01"),
                 ("press ram misaligned after die change", "ram re-aligned (P-14)", "MN-01"),
                 ("part jammed in transfer gripper", "jam cleared, gripper fingers replaced", "MN-01")],
        "color": [("coolant residue after stamping", "wash nozzles cleaned", "MN-02"),
                  ("oxidation in humid storage", "parts moved to dry store", "MN-02")],
        "flip": [("orientation wiper worn", "orientation wiper replaced", "MN-03"),
                 ("feeder amplitude too high", "amplitude reset to 62 percent", "MN-03"),
                 ("orientation sensor dirty", "sensor cleaned and re-enabled", "MN-03")],
        "scratch": [("burr on transfer guide rail", "guide rail deburred", "MN-04"),
                    ("worn gripper pads", "gripper pads replaced", "MN-04"),
                    ("metal chips on conveyor", "conveyor vacuumed, chip extraction fixed", "MN-04")],
    },
    "screw": {
        "manipulated_front": [("worn pointing tool", "pointing tool replaced", "SC-01"),
                              ("cut-off knife misaligned", "knife re-aligned", "SC-01")],
        "scratch_head": [("hopper drop too high", "drop-height reducer chute fitted", "SC-02"),
                         ("damaged head-forming punch", "punch polished", "SC-02")],
        "scratch_neck": [("worn gripper jaw inserts", "jaw inserts replaced", "SC-03")],
        "thread_side": [("rolling dies misaligned", "dies re-aligned", "SC-04"),
                        ("blank diameter out of tolerance", "wire diameter corrected", "SC-04")],
        "thread_top": [("chipped rolling die", "die replaced", "SC-05"),
                       ("debris in die grooves", "dies cleaned", "SC-05")],
    },
    "tile": {
        "crack": [("kiln cooling too fast in zone 3", "zone 3 fan speed reduced", "TL-01"),
                  ("uneven press fill", "fill shoe re-levelled", "TL-01")],
        "glue_strip": [("film applicator glue overflow", "applicator rollers cleaned", "TL-02")],
        "gray_stroke": [("worn conveyor rollers", "rollers replaced", "TL-03"),
                        ("pencil marking at sorting", "staff reminded of marking rule", "TL-03")],
        "oil": [("hydraulic leak at press", "fitting replaced", "TL-04"),
                ("chain lubrication drip", "drip tray installed", "TL-04")],
        "rough": [("damaged guide", "guide replaced", "TL-05"),
                  ("glaze applied too thin", "glaze weight corrected", "TL-05")],
    },
    "wood": {
        "color": [("sap stain in timber", "graded as natural variation", "WD-01"),
                  ("blocked stain nozzle", "nozzle cleaned", "WD-01")],
        "combined": [("forklift impact", "handling retraining", "WD-02")],
        "hole": [("loose knot fell out", "timber batch checked", "WD-03"),
                 ("drilling misfeed", "drilling program corrected", "WD-03")],
        "liquid": [("water drip from air line", "air line drain fixed", "WD-04"),
                   ("lacquer drip from applicator", "applicator seals replaced", "WD-04")],
        "scratch": [("worn sanding belt", "sanding belt replaced", "WD-05"),
                    ("debris on conveyor", "conveyor cleaned", "WD-05")],
    },
}
LINES = {"metal_nut": ["MN-1", "MN-2"], "screw": ["SC-1", "SC-2"], "tile": ["TL-1"], "wood": ["WD-1"]}
START, END = date(2026, 6, 1), date(2026, 12, 15)


def row(rng, d, product, line, dtype, cause_idx=None):
    options = CAUSES[product][dtype]
    weights = [0.6, 0.3, 0.1][: len(options)]
    cause, action, section = options[cause_idx] if cause_idx is not None else rng.choices(options, weights)[0]
    return {"date": d.isoformat(), "line": line, "product": product, "defect_type": dtype,
            "root_cause": cause, "action": action, "manual_section": section,
            "downtime_min": rng.choice([0, 0, 10, 15, 20, 30, 45, 60, 90])}


def main():
    rng = random.Random(7)
    rows = []
    d = START
    while d <= END:
        for product, lines in LINES.items():
            for line in lines:
                if rng.random() < 0.10:  # background: roughly one incident per line every 10 days
                    rows.append(row(rng, d, product, line, rng.choice(list(CAUSES[product]))))
        d += timedelta(days=1)
    # planted patterns
    for i in range(9):
        rows.append(row(rng, date(2026, 11, 3) + timedelta(days=2 * i), "metal_nut", "MN-2", "flip", cause_idx=0))
    for i in range(7):
        rows.append(row(rng, date(2026, 12, 1) + timedelta(days=2 * i), "screw", "SC-1", "thread_side", cause_idx=0))
    for i in range(6):
        rows.append(row(rng, date(2026, 7, 1) + timedelta(days=25 * i), "wood", "WD-1", "scratch", cause_idx=0))
    rows.sort(key=lambda r: (r["date"], r["line"]))
    for i, r in enumerate(rows, 1):
        r["incident_id"] = f"INC-{i:04d}"
    cols = ["incident_id", "date", "line", "product", "defect_type", "root_cause", "action", "manual_section",
            "downtime_min"]
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({c: r[c] for c in cols} for r in rows)
    print(f"wrote {len(rows)} incidents to {OUT}")


if __name__ == "__main__":
    main()
