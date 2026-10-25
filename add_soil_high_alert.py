"""Add a high soil moisture alert to Gage: soil above 80 % raises
"High soil moisture (waterlogging risk)", and it clears at 78 % or below.
Readings above 80 % are also kept out of FlyBrain's normal baseline.

Run once from the Gage folder:  python add_soil_high_alert.py
It stops without changing anything if a file does not look as expected.
"""
from pathlib import Path

EDITS = {
    "backend/config.py": [
        ("    soil_moisture_min: float = 20.0  # % -> too dry (water stress)\n",
         "    soil_moisture_min: float = 20.0  # % -> too dry (water stress)\n"
         "    soil_moisture_max: float = 80.0  # % -> too wet (waterlogging risk)\n"),
        ("    soil_moisture_clear_margin: float = 2.0  # resolves at >= soil_moisture_min + 2\n",
         "    soil_moisture_clear_margin: float = 2.0  # resolves at >= soil_moisture_min + 2\n"
         "    soil_high_clear_margin: float = 2.0      # resolves at <= soil_moisture_max - 2\n"),
    ],
    "backend/services/alerts.py": [
        ("- soil_low        : soil_moisture < soil_moisture_min\n",
         "- soil_low        : soil_moisture < soil_moisture_min\n"
         "- soil_high       : soil_moisture > soil_moisture_max\n"),
        ("        out[\"soil_low\"] = f\"soil moisture {soil:g}%\"\n",
         "        out[\"soil_low\"] = f\"soil moisture {soil:g}%\"\n"
         "    if soil is not None and soil <= s.soil_moisture_max - s.soil_high_clear_margin:\n"
         "        out[\"soil_high\"] = f\"soil moisture {soil:g}%\"\n"),
        ("                   f\"Low soil moisture {reading.soil_moisture:.0f}% (water stress)\",\n"
         "                   reading.soil_moisture))\n",
         "                   f\"Low soil moisture {reading.soil_moisture:.0f}% (water stress)\",\n"
         "                   reading.soil_moisture))\n"
         "    if reading.soil_moisture is not None and reading.soil_moisture > s.soil_moisture_max:\n"
         "        add(_raise(db, reading.farm_id, reading.node_id, \"soil_high\", \"warning\",\n"
         "                   f\"High soil moisture {reading.soil_moisture:.0f}% (waterlogging risk)\",\n"
         "                   reading.soil_moisture))\n"),
    ],
    "backend/services/anomaly.py": [
        ("    return (r.humidity <= s.humidity_max and r.soil_moisture >= s.soil_moisture_min\n",
         "    return (r.humidity <= s.humidity_max and r.soil_moisture >= s.soil_moisture_min\n"
         "            and r.soil_moisture <= s.soil_moisture_max\n"),
    ],
}

new_text = {}
for name, pairs in EDITS.items():
    text = Path(name).read_text(encoding="utf-8")
    if "soil_moisture_max" in text or "soil_high" in text:
        raise SystemExit(f"{name} already has the high soil rule. Nothing changed.")
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"{name} does not look as expected. Nothing changed.")
        text = text.replace(old, new)
    new_text[name] = text
for name, text in new_text.items():
    Path(name).write_text(text, encoding="utf-8")
    print("updated", name)
print("Done. Restart the backend.")
