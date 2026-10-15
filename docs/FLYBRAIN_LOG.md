# FlyBrain run log (branch `flybrain-real`)

Every run, its seeds and where its output is. Numbers come from the files named.
Interpreter: Python 3.14, torch 2.12.0+cu130, flycns 0.7.0, RTX 3050 6 GB.

## Part 1: build the real connectome (15 October 2026)

Run: `python scripts/flybrain/part1_build.py` → `test_runs/flybrain/part1_build.json`,
`test_runs/flybrain/part1_stdout.txt`. No random seeds (deterministic compile).

- **Which tables the graph needs** (flycns 0.7.0, `release/malecns_v1.py`,
  `compile_malecns_v1`): `annotations` (which neurons are kept, type, side),
  `transmitters` (each neuron's sign: excitatory, inhibitory or none) and
  `weights` (the connections and synapse counts that become the CSR graph). The
  fourth table, `synapses` (13,061,489,098 bytes), is read only when
  `synapse_centroids_for_missing=True`, to give a position to neurons with no
  soma location. Connections never come from it. It was not downloaded.
- **Reuse:** `D:\Zaids Work\_gage_build_tmp` holds no tables (only pip
  folders and `flycns.log`). All three tables were found in `models/malecns/raw`
  with SHA-256 equal to flycns's locked hashes, and hard-linked into
  `data/malecns_raw` (no second copy). Nothing was downloaded.
- **Compile:** `data/malecns_compiled`, 56.2 s, without synapse positions.
- **Graph:** 166,700 neurons; 25,582,938 connections carrying 124,177,617 synapses.
  - Connections from excitatory neurons 15,418,584 (60.27 %), from inhibitory
    neurons 9,862,789 (38.55 %), from neurons with no clear transmitter 301,565
    (1.18 %, weight 0). By synapse count: 60.77 % excitatory, 38.38 % inhibitory.
  - Neurons: 104,951 excitatory, 59,649 inhibitory, 2,100 unclear.

## Part 2: public sensor data (15 October 2026)

Run: `python scripts/flybrain/part2_data.py` → `test_runs/flybrain/part2_data.json`;
clean copies in `data/public/clean/`. No random seeds (deterministic).

- All three sources downloaded without blocking (Mendeley public API, Zenodo
  via curl; Zenodo refused Python's default client with HTTP 403, curl worked).
  Checksums match the published SHA-256 (Mendeley) and MD5 (Zenodo).
- Clean rows: radish (device DVC-E08CFE365C50) 21,359; jute 5,235; grapevine
  1,511 days. Data cards and rules: [FLYBRAIN_DATA.md](FLYBRAIN_DATA.md).
