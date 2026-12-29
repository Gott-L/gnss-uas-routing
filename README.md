# GNSS-aware UAS routing

This project compares nine routing policies on building maps of Futian in Shenzhen and Kowloon in Hong Kong. It measures how much extra distance an unmanned aircraft would travel to limit the risk of a positioning error. One or more horizontal errors outside the specified radius at guidance updates count as a single mission event. A candidate passes the risk test when the model places the upper bound on that event probability within the chosen budget.

The planner uses the local variation in error scale to price edges, then checks each candidate on a single sampling schedule over the whole route. The default flight height is 40 m, speed is 15 m/s and updates are 0.2 s apart. The map assumes a relationship between obstruction and error. Vehicle and aircraft records provide separate checks of that assumption. A passing route gives no operational clearance, integrity protection level or guarantee of containment in flight.

![Positioning error scales and example routes in Futian and Kowloon](figures/map.png)

*Per-axis standard deviation at 40 m. Charcoal indicates excluded nodes. The red and dashed lines show an example shortest path and a route that passed the model test. The two coincide in Kowloon.*  
Map data © OpenStreetMap contributors · <https://www.openstreetmap.org/copyright>

## Check the results locally

Start in a fresh checkout. Keep one copy of the supplied results for comparison. The commands below use Linux, Bash, Python 3.12 and a C++17 compiler. The reference runs used Ubuntu 24.04 under WSL, Python 3.12.3 and g++ 13.3.0 on an Intel Core i7-13700H.

```bash
sha256sum -c MANIFEST.sha256
python3 -m venv .env
source .env/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for x in search mc; do
    g++ -std=c++17 -O3 -fPIC -shared src/$x.cpp -o $x.so
done
python src/verify_results.py
```

After dependency installation, the checks run offline. They recompute routes for 12 origin–destination pairs at all four budgets, test the sampling schedule and event counter, and verify the tables, binomial tests and measurement summaries. Testing the summaries is distinct from recalculating them from raw sensor logs.

Rebuild five plots from the included arrays and tables with the following commands. The sixth, `figures/real.png`, needs the local measurement records.

```bash
PYTHONPATH=src python -c "import plot; plot.mapsplot(); plot.risk(); plot.detour()"
python src/zfigure.py
```

Run `bash run.sh planning` to repeat route selection, geometry checks, the earlier baseline, the label search for the additive cost and the sensitivity sweep. This runs offline and overwrites the corresponding results.

## Recompute from observations

Check the terms of each data provider before downloading. Install [RTKLIB](https://www.rtklib.com/) `rnx2rtkp` 2.4.3 b34 on `PATH` or set `RTK` to the executable path. No RTKLIB binary is included. The full run needs about 10 GB of RAM and several GB of disk. It uses six workers for the stress tests and seven for the parameter sweep. On smaller machines reduce the pool sizes in `src/stress.py` and `src/extra.py`.

```bash
bash run.sh full
```

This command retrieves missing inputs, checks hashes, rebuilds the maps and probability tables, recomputes single-point positioning (SPP), and runs the measurement analysis, routing, simulation and plotting stages. It overwrites derived arrays, results and figures. Keep the raw records and local derivatives such as `data/private.csv` out of version control.

To reuse a local cache, put these inputs under `data/` before running the command.

| Inputs | File names and checks |
|---|---|
| Nine UrbanNav files, about 1.07 GB | Use the names in [sources.csv](data/sources.csv). The GNSS archives contain receiver logs for both streams. |
| Broadcast navigation data | Use decompressed `0.nav`, `1.nav` and `2.nav`. [additional.sha256](data/additional.sha256) lists navigation, observation and sensor file hashes. |
| INSANE Outdoor 1 | Keep `outdoor_1_sensors.zip` compressed. |
| Zurich flight and maps | [swiss.csv](data/swiss.csv) lists two camera/GPS logs and eight elevation tiles with their hashes. |

The scripts need no private access token. Expired links, rate limits or a provider consent page can require manual retrieval. The repeat run used cached inputs and the same software in a separate directory. It did not test every remote URL from another network. Raw receiver and reference records are excluded.

To repeat the Zurich comparisons after a full run, keep the fitting data from `src/urban.py` and the existing simulation results. Run `python src/zurich.py`, `python src/check_transfer.py` and `python src/zfigure.py` in that order. The SPP diagnosis, `python src/diagnose_spp.py`, requires the six original SPP outputs and the same RTKLIB executable.

## Reading the results

Start with [summary.csv](results/summary.csv) for counts by district, radius, budget and policy. [strata.csv](results/strata.csv) separates the high-exposure and random samples. [all.csv](results/all.csv) contains all 43,200 mission settings. Costs are in metres, risks are proportions and detours are percentages except in `dop.csv`, where detour is a fraction.

- `geometry` means an endpoint was blocked or the endpoints were disconnected. `returned` also includes routes from unconstrained controls. The uniform-cost control preserves shortest-path order.
- `not_found` and the summary count `unresolved` refer to the outcome of the price search. [marginal.csv](results/marginal.csv) tests a separate necessary condition. At a radius of 25 m and a budget of 1%, a single-update lower bound rules out 190 Kowloon pairs under the assumed model. The same pairs at two budgets account for 380 exclusions.
- Join routes on **city, radius `W` and path ID**. A path ID is the first 20 hexadecimal characters of the SHA-256 digest of the ordered, little-endian 32-bit node IDs. `paths*.npz` includes rejected candidates. `routes*.csv` records decisions and `audit*.csv` records entry-search probes at 25 m.

| Results under `results/` | Contents |
|---|---|
| `mc.csv`, `rare.csv`, `paircheck.csv` | Event counts, sample sizes, exact two-sided intervals, raw and adjusted tests, replay estimates, importance estimates with standard errors and ratios, and numerical integration checks. The direct simulation plot uses a one-sided upper limit for zero counts. |
| `real.csv`, `fit.csv`, `windows.csv`, `flight.csv`, `spatial.csv` | Grouped measurements, calibration, window events, flight comparisons and spatial dependence. |
| `paired_gnss.csv`, `reference_audit.csv`, `diagnostic_spp.csv`, `flight_audit.csv`, `window_origins.csv`, `zurich*.csv` | Matched receiver epochs, missing solutions, reference and timing sensitivity, and grouped flight statistics. |
| `paired.csv`, `sensitivity.csv`, `stress.csv`, `transfer.csv`, `rank_ties.csv` | Paired detour differences, model perturbations and replay of recorded discrepancies. |
| `pareto.csv`, `timing.csv` | Label search and uncached timing comparisons. Elapsed seconds depend on load. The 10 ms limit is checked after each priced probe, so timing can also affect which path returns. The main search uses a fixed call limit. |

![Nine policies evaluated on the same Futian origin and destination](figures/atlas.png)

*Routes for the same Futian pair. Percentages give the extra distance relative to a shortest path. White and black dots mark departure and arrival.*  
Map data © OpenStreetMap contributors · <https://www.openstreetmap.org/copyright>

## Implementation

| Files under `src/` unless specified | Role |
|---|---|
| `routes.py`, `search.cpp`, `check.py`, `marginal.py` | Candidate pricing, whole-route acceptance, label search, regression tests and the independent feasibility check. The current acceptance rule is in `routes.py`. |
| `planner.py`, `tables.py`, `crosscheck_q2.py`, `diagnostic_pairs.py` | Earlier baseline, shared quadrature, independent probability brackets and cross-checks of the assembled lookup. |
| `maps.py`, `extra.py`, `dop.py` | Building geometry, parameter sweep, edge checks and static GPS geometry. |
| `data/urban_pilot.py`, `inputs.py`, `spp.sh`, `urban.py`, `spatial.py` | Parsers, input checks, SPP, calibration with entire districts held out and dependence estimates. The pilot module supplies parsers only. |
| `sim.py`, `mc.cpp`, `rare.py`, `continuous.py`, `stress.py` | Simulation, event counts, conditional sampling, block and full-duration replay, and perturbations. |
| `report.py`, `timing.py`, `plot.py` | Summaries, repeated uncached probes and plots. |

The earlier baseline uses `data/rcsp.csv`, `prevalence.csv`, `raw.csv`, `robust.csv` and `sigma.npz`. These are retained solely for comparison with earlier calculations.

### Reproducibility

| Random choice | Seed |
|---|---:|
| Ordered origin–destination pairs | 2061428 |
| Sample from remaining pairs | 730 |
| Direct histories | 4051 |
| Cases within probability bands | 302 |
| Conditional histories | 30266 + case index |
| Stress simulations | 90201 + stride index |
| Paired bootstrap | 2212 |
| Directional block bootstrap | 735 |

Before conditioning, the rare-event estimator checks the sum of marginal tails against the direct run. `check_transfer.py` reconstructs each route from the stored paths and grids and verifies its identity, entry bound and pointwise criterion on the route clock. Direct and importance sampling share the same error model. The two-interval numerical comparison in `paircheck.csv` shares the survival-function library.

Full-duration replay enumerates overlapping windows. Short-block replay multiplies conditional survival probabilities directly, without sampling donor blocks. Ties go to the lower group for target routes and the higher group for donors. `rank_ties.csv` reports the alternative target convention. Repeated windows can contain the same excursion, so these replay fractions cannot estimate a population failure rate.

## Data sources and attribution

**OpenStreetMap.** Map data © OpenStreetMap contributors · <https://www.openstreetmap.org/copyright>. The derived building database, grids and field arrays are available under the [Open Database Licence 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Keep this attribution with the maps. This licence applies to the derived map databases. Other inputs remain subject to their providers’ terms.

`data/buildings.json.gz` contains way IDs, building heights, storey counts and ordered longitude/latitude rings from the [Geofabrik Guangdong extract](https://download.geofabrik.de/asia/china/guangdong.html), replication timestamp `2026-12-21T21:22:51Z`. Reuse this extract to reproduce the results. A newer daily extract will differ. Optional extraction uses `osmium` 4.4.0, `src/extract.py` and a separate PBF. The first way vertex must lie between 113.985° and 114.24° E and either 22.255°–22.365° or 22.48°–22.60° N, with endpoints excluded. `maps.py` defines the grids in UTM zone 50N. Comparing these footprints with 2021 records is a separate sensitivity test.

**Hong Kong.** [UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset), Hsu et al., [NAVIGATION 70(4), navi.602](https://doi.org/10.33012/navi.602). Indices 0, 1 and 2 refer to Medium Urban 1, Deep Urban 1 and Harsh Urban 1. Each record includes the GNSS archive, ground reference and sky masks. A is `ublox.f9p.splitter` and B is `ublox.f9p`. The 0.86 m offset used for sensitivity tests comes from `ANTENNA_T_IMU`. Native GGA and reprocessed solutions share observations. The post-processed reference has its own uncertainty.

**Ephemerides.** [BKG IGS broadcast products](https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2021/) provide mixed DLR BRDM files for days 137, 141 and 138 of 2021, respectively. Both SPP and the GPS-only geometry comparison use these files.

**Open-field flight.** Brommer et al., [INSANE](https://arxiv.org/abs/2210.09114). Retrieve the Outdoor 1 sensor archive from the [University of Klagenfurt](https://www.aau.at/en/smart-systems-technologies/control-of-networked-systems/datasets/insane-dataset/) under the provider’s academic research licence and additional conditions.

**Zurich flight.** [Majdik, Till and Scaramuzza (2017)](https://doi.org/10.1177/0278364917702237) describe the [urban flight](https://rpg.ifi.uzh.ch/zurichmavdataset.html). The scripts use only the numeric camera and GPS logs from this [fixed revision of the mirror](https://github.com/bkarwoski/EKF_fusion/tree/248643a01fa8a0642f410e0e06b8a54af488b3ce/AGZ_subset). GPS tags initialised the image adjustment, so the camera positions share a source of error with the GPS measurements. Published pairs and exact image-ID matches differ. Both comparisons refer to the same flight.

**Swiss elevation data.** The Swiss Federal Office of Topography swisstopo provides [swissSURFACE3D Raster](https://www.swisstopo.admin.ch/en/height-model-swisssurface3d-raster) (2018) and [swissALTI3D](https://www.swisstopo.admin.ch/en/height-model-swissalti3d) (2020). The LV95 tiles in `data/swiss.csv` are identified by hash. The surface includes buildings and vegetation. Both maps postdate the 2015 flight. Fixed heights and recorded camera altitude represent alternative scenarios.
