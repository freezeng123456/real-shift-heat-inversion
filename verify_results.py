"""Check the locked files and the three reported certificate comparisons."""
import hashlib, json
from decimal import Decimal
from pathlib import Path

base = Path(__file__).resolve().parent / "work/replication/mass_test"
for manifest in ("MAIN.sha256", "FROZEN.sha256"):
    for line in (base / manifest).read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        assert hashlib.sha256((base / path).read_bytes()).hexdigest() == sha, path
bounds = json.loads((base / "finite_lower.json").read_text())
rows = json.loads((base / "raw/summary.json").read_text())
assert len(rows) == 9 and len(bounds) == 3
for i, count in enumerate((9, 22, 35)):
    table = {r["method"]: r for r in rows if r["id"].startswith(str(i) + "_")}
    lower = bounds[i]["requested"]
    assert Decimal(bounds[i]["radius_lo"]) >= Decimal.from_float(lower)
    assert table["product"]["lower"] == lower
    for name in ("product", "independent"):
        row = table[name]
        assert row["same"] and row["checked"] and row["reads"] == count
        excess = row["upper"] / lower - 1
        assert 0 <= excess <= 0.0025
        print(count, name, f"{100 * excess:.6f}% above lower bound")
    assert table["independent"]["upper"] < table["product"]["upper"]
