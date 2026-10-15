"""Part 1: verify the MaleCNS v1.0 tables the graph needs, compile, report.

    python scripts/flybrain/part1_build.py

Only annotations, transmitters and weights are needed (flycns
compile_malecns_v1 reads the synapse-point table only for positions of
neurons without a soma location, when synapse_centroids_for_missing=True).
Looks for each table in data/malecns_raw, then the candidate folders below;
a table is reused only if its SHA-256 matches flycns's locked hash.
Writes test_runs/flybrain/part1_build.json.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
RAW = ROOT / "data" / "malecns_raw"
COMPILED = ROOT / "data" / "malecns_compiled"
OUT = ROOT / "test_runs" / "flybrain" / "part1_build.json"
CANDIDATES = [Path(r"D:\Zaids Work\_gage_build_tmp"), ROOT / "models" / "malecns" / "raw"]
NEEDED = ("annotations", "transmitters", "weights")


def main():
    from flycns.compiled import read_compiled, sha256_file
    from flycns.release.malecns_v1 import TABLES, compile_malecns_v1

    RAW.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    report = {"needed_tables": list(NEEDED), "not_needed": ["synapses"], "tables": {}}
    free = shutil.disk_usage(ROOT).free
    report["free_disk_bytes_before"] = free
    missing = []
    for key in NEEDED:
        t = TABLES[key]
        entry = {"file": t.file_name, "bytes_expected": t.bytes, "sha256_expected": t.sha256, "checked": []}
        dest = RAW / t.file_name
        found = None
        for folder in [RAW] + CANDIDATES:
            p = folder / t.file_name
            if not p.is_file():
                entry["checked"].append({"path": str(p), "exists": False})
                continue
            h = sha256_file(p)
            ok = h == t.sha256
            entry["checked"].append({"path": str(p), "exists": True, "sha256": h, "match": ok})
            if ok:
                found = p
                break
        if found is not None and found != dest:
            # Hard link: same volume, no second 1 GB copy; the source is left in place.
            if dest.exists():
                dest.unlink()
            subprocess.run(["powershell", "-NoProfile", "-Command",
                            f"New-Item -ItemType HardLink -Path '{dest}' -Target '{found}' | Out-Null"],
                           check=True)
            entry["reused_from"] = str(found)
            entry["placed_as"] = "hardlink"
        elif found == dest:
            entry["reused_from"] = str(found)
        else:
            missing.append(key)
        report["tables"][key] = entry
    report["missing_to_download"] = missing
    if missing:
        need = sum(TABLES[k].bytes for k in missing)
        report["download_bytes"] = need
        if need > free - 5 * 2**30:
            raise SystemExit(f"not enough disk: need {need}, free {free}")
        for key in missing:
            t = TABLES[key]
            subprocess.run(["curl", "-L", "--fail", "-o", str(RAW / t.file_name), t.url], check=True)
            if sha256_file(RAW / t.file_name) != t.sha256:
                raise SystemExit(f"{t.file_name}: SHA-256 mismatch after download")

    t0 = time.time()
    if (COMPILED / "manifest.json").exists():
        shutil.rmtree(COMPILED)
    manifest = compile_malecns_v1(RAW, COMPILED, synapse_centroids_for_missing=False, progress=print)
    report["compile_seconds"] = round(time.time() - t0, 1)

    g = read_compiled(COMPILED)
    indptr, sign, count = g["csr_indptr"], g["neuron_sign"].astype(np.int64), g["csr_count"].astype(np.int64)
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    edge_sign = sign[rows]
    n_edges = len(edge_sign)
    syn = count.sum()
    report["graph"] = {
        "neurons": int(len(indptr) - 1),
        "connections": int(n_edges),
        "synapses_in_connections": int(syn),
        "neuron_sign": manifest["counts"]["sign"],
        "connections_excitatory": int((edge_sign > 0).sum()),
        "connections_inhibitory": int((edge_sign < 0).sum()),
        "connections_no_sign": int((edge_sign == 0).sum()),
        "share_connections_excitatory": round(float((edge_sign > 0).mean()), 4),
        "share_connections_inhibitory": round(float((edge_sign < 0).mean()), 4),
        "share_connections_no_sign": round(float((edge_sign == 0).mean()), 4),
        "share_synapses_excitatory": round(float(count[edge_sign > 0].sum() / syn), 4),
        "share_synapses_inhibitory": round(float(count[edge_sign < 0].sum() / syn), 4),
        "transmitter_neurons": manifest["counts"]["transmitter"],
        "sources_in_manifest": [s["key"] for s in manifest["sources"]],
    }
    report["free_disk_bytes_after"] = shutil.disk_usage(ROOT).free
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["graph"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
