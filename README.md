# Satellite Tile Prioritization Pipeline

An emulated onboard satellite pipeline that scores and prioritizes Sentinel-2 image tiles under compute, memory, and downlink constraints.
The system ingests raw image tiles from an upstream slicer and routes them through lightweight scoring algorithms.
High-priority tiles are queued in a bounded priority queue while lower-value tiles are dropped or deferred.
Prioritized tiles are then scheduled and transmitted via a downlink simulator to a ground receiver station.
Scorers include pixel variance (S1), Sobel edge density (S2), and a lightweight preview model (S3).
Each scorer must operate at a fraction of the cost of heavy downstream models, with execution latency tracked per tile.
The project emphasizes reproducible experiments, deterministic execution with seeds, and modular contracts.
All modules are tested via pytest and linted with ruff under Python 3.11+.

## Usage

```bash
# Install dependencies into a virtual environment (.venv)
make install

# Run the test suite
make test

# Run code style and lint checks
make lint

# Benchmark scorers on 256x256 synthetic tiles and output results to results/
python -m capstone.scorers.timing --scorers s1,s2,s2_mean,random,fifo
```

## Slicer Interface Specification (Tile Format)

The pipeline interacts with the upstream slicer via the `Tile` contract or pre-sliced on-disk folders.

### 1. In-Memory `Tile` Contract (`src/capstone/contracts/types.py`)

A frozen, validated dataclass representing an individual tile captured by the satellite:

| Field | Type | Description |
|---|---|---|
| `tile_id` | `str` | Unique tile identifier (e.g. `strip-001_tile_0000`). |
| `strip_id` | `str` | Identifier of the parent image strip / swath. |
| `row` | `int` | Non-negative row index in the strip grid. |
| `col` | `int` | Non-negative column index in the strip grid. |
| `pixels` | `np.ndarray` | 3D array of shape `(H, W, C)` with `uint16` dtype (read-only, writeable=False). |
| `band_names` | `tuple[str, ...]` | Spectral band names matching channel count `C` (e.g. `("B02", "B03", "B04", "B08")`). |
| `timestamp` | `float` | Capture time in seconds; dictates ingestion order. |
| `size_bytes` | `int` (property) | Size of `pixels` in memory in bytes (`pixels.nbytes`). |

Tiles are immutable and hashable based on `tile_id`. Modifying `pixels` in place is disallowed (`writeable = False`), and passing a writeable array creates a defensive read-only copy.

### 2. On-Disk Folder Format (`FolderTileSource`)

To stand in for the real slicer's output, a folder must contain:
1. `<tile_id>.npy` files: Binary NumPy arrays saved via `numpy.save` with shape `(H, W, C)` and dtype `uint16`.
2. `manifest.csv`: A CSV index containing the required columns (duplicate `tile_id` entries are rejected):
   ```csv
   tile_id,strip_id,row,col,timestamp,band_names
   strip-001_tile_0000,strip-001,0,0,0.0,B02;B03;B04;B08
   strip-001_tile_0001,strip-001,0,1,2.0,B02;B03;B04;B08
   ```
   - `band_names` is optional; if omitted, defaults to standard Sentinel-2 4-band channels or auto-generated band identifiers.
   - Ingestion order is strictly sorted by `timestamp` in ascending order.
3. `labels.csv` (optional): Ground truth evaluation values:
   ```csv
   tile_id,value
   strip-001_tile_0000,0.85
   strip-001_tile_0001,0.12
   ```
   When present, `FolderTileSource` implements `LabeledTileSource` and exposes `value(tile_id: str) -> float`. If labels are requested but missing or not loaded, a clear `KeyError` or `ValueError` is raised.

---

## Scorers and Registry

Scorers compute an onboard priority score (`float`) for each tile. Higher scores denote higher priority for downlink.

### Built-in Scorers

1. **S1 Variance (`S1VarianceScorer`)**:
   - Computes pixel variance of a single spectral band in `float64` (default `"B08"`).
   - `strict: bool = True`: raises `ValueError` if band is missing; when `strict=False`, warns once per instance and falls back to channel 0.
2. **S2 Edge Density (`S2EdgeScorer`)**:
   - Computes true edge density (`mode="density"`, returning fraction of pixels exceeding gradient `threshold` in `[0, 1]`) or mean Sobel gradient magnitude (`mode="mean_magnitude"`).
   - Normalised by reflectance constant (default `10000.0`). Default `threshold=0.02`.
   - *Note: The 0.02 default threshold is a placeholder to be calibrated on real tiles.*
   - `strict: bool = True`: raises `ValueError` if band is missing; when `strict=False`, warns once per instance and falls back to channel 0.
3. **Random Baseline (`RandomScorer`)**:
   - Pure function of `(seed, tile_id)` mapped stably via `hashlib.blake2b` to $[0.0, 1.0)$, completely independent of call order.
4. **FIFO Baseline (`FifoScorer`)**:
   - Assigns priority based on capture order (`-tile.timestamp`), ensuring earlier tiles receive higher scores.

### Scorer Protocol & Timing Harness

All scorers conform to the `Scorer` Protocol:
```python
class Scorer(Protocol):
    name: str
    def score(self, tile: Tile) -> float: ...
```

The helper `timed_score(scorer, tile) -> ScoreResult` measures execution cost in nanoseconds using `time.perf_counter_ns` (including preprocessing) and returns a validated `ScoreResult`.

Latency and peak memory usage are measured in two separate passes: latency without `tracemalloc` distortion using `timed_score`, and peak memory with `tracemalloc`. `benchmark_scorer` returns `samples_s` of shape `(repeats, num_tiles)`, along with `median`, `p95`, `mean`, and `peak_memory_bytes`.

### Registry & Plugging in External Models

Scorers are constructed dynamically using `build_scorer(name, **kwargs)`. Canonical names are `"s1"`, `"s2"` (edge density), `"s2_mean"` (mean Sobel magnitude), `"random"`, and `"fifo"`.

Teammates can register external lightweight or preview models without modifying pipeline logic:

```python
from capstone.contracts.types import Tile
from capstone.scorers import register_scorer

class TeammatePreviewScorer:
    name = "s3_preview"

    def score(self, tile: Tile) -> float:
        # Preprocessing & inference logic
        return 0.85

# Register with the pipeline
register_scorer("s3", TeammatePreviewScorer)
```

### Benchmarking CLI

Benchmark scorer throughput and memory overhead using synthetic tiles:
```bash
python -m capstone.scorers.timing --scorers s1,s2,s2_mean,random,fifo --num-tiles 10 --height 256 --width 256 --repeats 20
```
Outputs execution latency metrics and tracemalloc peak memory to `results/scorer_benchmarks.csv`.

---

## Queue Policy and Downlink Model

### 1. Bounded Priority Queue Policy (`BoundedPriorityQueue`)
The onboard queue enforces a strict physical memory cap in bytes (`max_bytes`), where each tile consumes `tile.size_bytes` (`H * W * C * 2` bytes for `uint16`).

- **Admission & Eviction**:
  - When the queue has sufficient capacity, tiles are admitted immediately (`pushed` counter incremented).
  - If a tile exceeds available capacity, the queue attempts to make room by evicting the lowest-priority tiles currently in the queue.
  - If the lowest-priority tiles have a lower priority than the incoming tile, they are evicted (`evicted` counter incremented) until enough bytes are freed.
  - If the incoming tile's priority is lower than or equal to the lowest-priority item (or if evicting all lower-priority items still cannot free enough bytes), the incoming tile is rejected (`rejected` counter incremented).
- **Deterministic Tie-Breaking**:
  1. Higher priority score first.
  2. Earlier capture timestamp first (`tile.timestamp`).
  3. Lexicographically smaller `tile_id` first.
- **Implementation**: Implemented using standard library `heapq` with dual min/max tracking and lazy deletion. Whenever stale entries exceed `2 * live + 16`, both heaps are rebuilt in $O(N)$ to keep memory bounded.

### 2. Compute Model (`run_pipeline`)
The pipeline simulates a single onboard scoring core and a bounded FIFO input buffer:
- **Single-Core Scoring**: Each tile takes `cost_seconds * compute_speed_factor` simulated seconds to score, where `compute_speed_factor` converts measured host time into simulated onboard seconds (e.g. >1.0 for a slower radiation-hardened satellite CPU).
- **FIFO Input Buffer (`input_buffer_bytes`)**: Tiles arrive at their capture `timestamp`. If the scorer is idle, scoring starts immediately. If the scorer is busy, arriving tiles wait in a FIFO input buffer. If adding the tile would exceed `input_buffer_bytes` (when not `None`), the tile is dropped unscored (`dropped_unscored_tile_ids`).
- **Queue Entry & Deterministic Overrides**: A tile enters the priority queue only at its scoring-finish time. For exact repeatability in tests and experiments, `cost_override` can replace the live `timed_score` duration.
- **Tile Conservation**: Every captured tile ends in exactly one outcome: `delivered_tiles`, `evicted_tile_ids`, `rejected_tile_ids`, `remaining_tile_ids`, or `dropped_unscored_tile_ids`.

### 3. Downlink Simulator Model (`DownlinkSimulator`)
Downlink passes represent non-overlapping ground station contact windows defined by `Pass(start_s, duration_s, bandwidth_bytes_per_s)`.
- **Pass Capacity**: Total data budget per pass is `duration_s * bandwidth_bytes_per_s`. Overlapping passes are rejected at construction time.
- **Atomicity & Head-of-Line Blocking**: Partial tiles are **never** transmitted. Tiles are popped strictly in priority order; if the highest-scoring tile does not fit in the remaining pass capacity, transmission for that pass stops immediately and the tile stays in the queue.
- **Retention**: Tiles that do not fit in the current pass remain in the priority queue for subsequent passes.
- **Delivered Telemetry**: Each transmitted tile records `sent_at_s = max(pass.start_s, now_s) + cumulative_bytes_sent / bandwidth` (so `delay_s_since_capture = sent_at_s - tile.timestamp` includes transmission time).

### 4. What is NOT Modelled
To maintain clean abstraction boundaries and deterministic benchmarking, the following physical/operational factors are deliberately excluded:
- **Multi-Core / Preemptive Scoring**: Scoring is strictly sequential on a single core without parallel workers or mid-tile preemption.
- **Onboard Tile Compression**: Tiles are stored and transmitted as raw uncompressed arrays (`uint16`); variable-bitrate image compression (e.g., JPEG2000, CCSDS 122.0) is not simulated.
- **Orbital Geo-Visibility & Elevation**: Contact windows are modelled as rectangular step functions with constant bandwidth, rather than dynamic RF link budgets varying with satellite elevation and antenna look angles.
- **Atmospheric Attenuation & Retransmission**: Packet loss, bit errors, rain fade, and ARQ retransmission protocols are not modelled; passes deliver all budgeted bytes error-free.

---

## Experiment Configuration, CLI, and Event Logs

### 1. CLI Usage
Run a configured pipeline experiment:
```bash
python -m capstone run --config configs/example_synthetic.yaml --out results/example_synthetic/
# Or via Makefile:
make run-example
```
This writes three artifacts to the output directory:
- `run_log.csv`: Per-tile lifecycle event log (one row per tile, byte-identical for identical config + cost table).
- `summary.json`: Aggregated outcome counts, total bytes sent, scorer costs, `config_hash`, `git_commit`, `library_versions`, and `seed`.
- `config.yaml`: Exact copy of the run configuration.

### 2. Config Schema (`src/capstone/config.py`)
Configurations are validated `RunConfig` dataclasses loaded from YAML (see `configs/example_synthetic.yaml`):
- `run_id` (`str`): Identifier for the run.
- `seed` (`int`): Explicit RNG seed for reproducibility.
- `tile_source`:
  - `type`: `"folder"` or `"synthetic"`.
  - `path` (`str | null`): Folder path when `type == "folder"`.
  - `scene_id` (`str | null`): Selects a single `strip_id`, or `null` to run all scenes once each.
  - Synthetic params: `num_tiles`, `height`, `width`, `band_names`, `strip_id`.
- `scorer`: `{name: str, params: dict}` passed to `build_scorer`.
- `queue_capacity_bytes` (`int`): Max priority queue size in bytes.
- `input_buffer_bytes` (`int | null`): Max FIFO input buffer size while scorer is busy (`null` = unlimited).
- `compute_speed_factor` (`float`): Simulated onboard seconds per measured scoring second.
- `passes`: List of non-overlapping `{start_s, duration_s, bandwidth_bytes_per_s}`.
- `costs` (`dict[str, float] | null`): Optional fixed cost table (`scorer_name -> seconds per tile`) applied as `cost_override`.
- `reference_path` (`str | null`): Optional path to `ReferenceTable` CSV (`tile_id,is_valuable,label,confidence,heavy_time_s`).
- `policy` (`str`, default `"scorer_order"`): One of `"scorer_order"`, `"p0"`, `"p1"`, `"p2"`, `"p3"`, `"oracle"`.
- `compute_budget_s` (`float | null`): Total simulated CPU-seconds shared by scorer and heavy worker (`null` = unlimited).
- `heavy_speed_factor` (`float`, default `1.0`): Simulated onboard seconds per heavy inference second.
- `heavy_cost_s` (`float`, default `1.0`): Fixed heavy cost per tile when `heavy_time_s` is absent from the reference table.
- `result_bytes` (`int`, default `256`): Size in bytes of compact `ResultItem` payloads.
- `downlink_buffer_bytes` (`int | null`): Separate bounded downlink queue capacity in bytes (defaults to `queue_capacity_bytes`).
- `skip_threshold` (`float`, default `0.0`): Minimum score required in `p2` to avoid skipping a tile.
- `heavy_model` (`{name: str, params: dict} | null`): Heavy model configuration (defaults to `reference_lookup` if `reference_path` is set, else `mock_heavy`).

### 3. Event Log Columns (`run_log.csv`)
| Column | Description |
|---|---|
| `scene_id` | Parent strip/scene identifier (`tile.strip_id`). |
| `tile_id` | Unique tile identifier. |
| `policy` | Scheduling policy (`"scorer_order"`, `"p0"`, `"p1"`, `"p2"`, `"p3"`, or `"oracle"`). |
| `budget_config` | Canonical JSON string of queue, buffer, compute, and pass parameters. |
| `t_captured` | Capture timestamp in seconds. |
| `t_scored` | Simulated scoring completion time in seconds (empty if not scored). |
| `score` | Raw scorer output (empty if not scored). |
| `scoring_cost_s` | Scoring cost in seconds (empty if not scored). |
| `t_enqueued` | Queue admission time (empty if `rejected`, `skipped`, or `dropped_unscored`). |
| `outcome` | One of `delivered`, `evicted`, `rejected`, `remaining`, `dropped_unscored`, `skipped`, `not_processed`. |
| `t_arrived_ground` | Simulated ground arrival time `sent_at_s` (empty unless `delivered`). |
| `bytes_sent` | Total bytes transmitted for this tile (`0` unless `delivered`). |
| `is_valuable` | Ground truth `0`/`1` from `ReferenceTable` (empty if no reference). |
| `processed` | Whether the heavy model processed this tile (`True`/`False`). |
| `t_processed` | Simulated heavy processing completion time in seconds (empty if not processed). |
| `heavy_cost_s` | Heavy model cost in seconds (empty if not processed). |
| `result_sent_at` | Ground arrival time for the compact `ResultItem` (empty if not sent). |
| `raw_sent_at` | Ground arrival time for the full `RAW` tile (empty if not sent). |
| `is_valuable_flagged` | Heavy model's `is_valuable` decision (`True`/`False`, empty if not processed). |

### 4. Policies, Payload Types, and Compute Budget Model
- **Payload Types (`QueueItem`)**:
  - `RAW` (`Tile`): Full uncompressed sensor tile (`H * W * C * 2` bytes).
  - `RESULT` (`ResultItem`, default `256` bytes): Compact inference summary (`tile_id`, `is_valuable`, `confidence`). In `p1`, `p2`, and `p3`, `RESULT` items are always prioritized strictly above all `RAW` items; `RAW` tiles are only enqueued if the heavy model flags `is_valuable=True`, ordered by heavy `confidence` (highest first).
- **Policies (`src/capstone/pipeline/policies.py`)**:
  - `p0`: No scoring, no heavy processing; every tile is queued `RAW` in capture order.
  - `p1`: No scoring; the heavy worker processes pending tiles in capture order until the compute budget runs out.
  - `p2`: Scorer runs first; tiles scoring below `skip_threshold` are marked `skipped` and never processed or sent; the rest are processed by the heavy worker in capture order.
  - `p3`: Scorer runs first; the heavy worker processes the highest-scored pending tile first.
  - `oracle`: Zero-compute upper bound that queues exactly the tiles with `is_valuable=1` as `RAW` in capture order.
- **Dual-Core Compute Budget**:
  - The scorer runs on its own simulated core and the heavy worker runs on a second simulated core.
  - Both share `compute_budget_s`: scaled scorer cost (`cost_seconds * compute_speed_factor`) is deducted as it accrues, and the heavy worker stops before starting any tile whose scaled cost (`heavy_cost_s * heavy_speed_factor`) exceeds the remaining budget. Unprocessed pending tiles are marked `not_processed`.
  - Pending tiles wait in `queue_capacity_bytes`; downlink payloads (`RESULT` + flagged `RAW`) wait in a separate `downlink_buffer_bytes` queue.
- **Replayed Heavy Inference (`ReferenceLookupModel`)**:
  - Heavy model outputs (`label`, `confidence`, `is_valuable`, and optional `heavy_time_s`) come from a replayed `ReferenceTable` CSV rather than live neural network inference; real models can plug in later through `src/capstone/models/registry.py`.

---

## Project Status

### Step 0: Scaffolding (Completed)
- Initial repository layout, packaging, `pyproject.toml`, and Makefile.

### Step 1 & 1.5: Contracts and Tile Sources (Completed)
- `Tile` contract with strict validation, read-only pixel enforcement, and hashing.
- `ScoreResult` contract with documentation on scorer-relative scores.
- `SyntheticTileSource` with 5 decoupled test patterns and `FolderTileSource` with `manifest.csv` / `labels.csv`.

### Step 2 & 2.5: Scorers, Baselines & Timing Harness (Completed)
- `Scorer` Protocol and `timed_score` latency measurement harness.
- `S1VarianceScorer`: Configurable band variance in float64 with `strict` flag.
- `S2EdgeScorer`: True edge density (`mode="density"`, `threshold=0.02`) and mean gradient magnitude (`mode="mean_magnitude"`) with `strict` flag.
- `RandomScorer`: Pure function of `(seed, tile_id)` using blake2b stable hashing independent of call order.
- `FifoScorer`: Capture-order baseline.
- Scorer registry with canonical names (`s1`, `s2`, `s2_mean`, `random`, `fifo`) and alias mapping.
- Two-pass `benchmark_scorer` harness and CLI (`python -m capstone.scorers.timing --scorers ...`).

### Step 3 & 3.5: Priority Queue, Downlink Simulator, Compute Model & Pipeline Runner (Completed)
- `BoundedPriorityQueue`: Byte-constrained priority queue with deterministic tie-breaking (score -> timestamp -> tile_id), eviction tracking, and automatic heap rebuilding when stale entries exceed `2 * live + 16`.
- `DownlinkSimulator`: Non-overlapping pass simulator enforcing atomic tile transfers, head-of-line blocking, bandwidth budgets, and transmission-time-aware `sent_at_s`.
- `run_pipeline`: Discrete-event streaming pipeline orchestrator with single-core compute model (`compute_speed_factor`, bounded FIFO `input_buffer_bytes`, `cost_override`) returning `RunResult` with `remaining_tile_ids` and `dropped_unscored_tile_ids`.
- Full test suite verifying capacity enforcement, heap size bounds, eviction fidelity, pass limits, conservation invariant, and end-to-end determinism.

### Step 4: Configs, Reference Table, Per-Tile Event Log & CLI (Completed)
- `RunConfig`: YAML-backed validated experiment configuration (`configs/example_synthetic.yaml`) with SHA-256 `config_hash()`.
- `ReferenceTable`: Ground truth CSV loader (`tile_id`, `is_valuable`, optional `label`, `confidence`, `heavy_time_s`) with uniqueness and manifest cross-validation, aligned with `FolderTileSource`.
- Per-tile lifecycle telemetry (`TileEvent`) and deterministic `run_log.csv` writer.
- CLI (`python -m capstone run --config ... --out ...` and `make run-example`) emitting `run_log.csv`, `summary.json`, and `config.yaml`.

### Step 5: Heavy Model Slot, Compute Budget & Policies (Completed)
- Generalized `BoundedPriorityQueue` and `DownlinkSimulator` to operate on `QueueItem` (`Tile` as `"raw"`, `ResultItem` as `"result"`).
- Added `src/capstone/models/` with `InferenceResult`, `HeavyModel` Protocol, `ReferenceLookupModel`, `MockHeavyModel`, and model registry.
- Implemented dual-core compute budget simulation (`compute_budget_s`, `heavy_speed_factor`, `downlink_buffer_bytes`, `result_bytes`) and policies `p0`, `p1`, `p2`, `p3`, and `oracle` in `src/capstone/pipeline/policies.py`.
- Extended `run_log.csv` and `summary.json` with heavy processing telemetry and `compute_used` breakdown.

### Not Done / Next Steps (Step 6+)
- Metrics evaluation (cumulative value downlinked, latency distributions, ground truth comparison).
- Multi-run experiment sweeps and Docker packaging.
