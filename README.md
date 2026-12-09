# MATH-LGBM

MATH-LGBM predicts the support schemes for the current TBM excavation cycle and its immediate successor from measurements available in the current cycle. The two experiments use the same cycle dataset and model.

## Installation

Use Python 3.10.

```sh
python -m pip install -r requirements.txt
```

The scripts select CUDA when a compatible PyTorch build and GPU are available. Use `--device cpu` to run on a CPU.

## Training and evaluation

```sh
python train_spatial.py
python train_stratified.py
```

The full runs use ten repetitions of five-fold cross-validation. The spatial protocol assigns entire groups to the outer folds. Each group covers up to 50 consecutive cycle positions within one excavation block. A training cycle is purged when it is within one position of a test cycle in the same block. The inner training and validation subsets use disjoint groups. The shuffled protocol stratifies by current-cycle support class and uses an inner stratified validation split.

Each fold fits preprocessing on the inner training subset and uses the inner validation subset to select the neural-network configuration, the LightGBM configuration and a single probability-fusion weight shared across the two prediction horizons. The Table 7 search considers 135 neural-network configurations, 576 LightGBM configurations and 21 fusion weights from 0 to 1. The score is the mean of the two validation macro-F1 values. Neural-network training runs for up to 80 epochs, with checkpoint selection starting at epoch 20 and a patience of 12 epochs. The encoder is then frozen and the two selected LightGBM models are fitted on all eligible outer training cycles.

Both scripts export the feature-level hybrid and probability-fusion predictions. The spatial script summarizes the feature-level hybrid as the main output, matching the readout of Table 9. The shuffled script summarizes probability fusion as the main output, matching the readout of Supplementary Table S1. Use `--search adopted` to use the adopted network and tree settings in Table 7 while continuing to select the probability-fusion weight within each fold. Every invocation draws a run seed and writes it to `run.json`. The optional `--seed` argument accepts a recorded run seed.

Each run creates a new folder in `results/`, or uses the location set by `--output-dir`. It writes the per-fold search scores and selected settings, split membership, per-repeat out-of-fold predictions, per-repeat metrics and the mean and standard deviation across repetitions. Predictions use the support class numbers in the paper. The full grids and newly drawn partitions can yield different scores from the archived benchmarks.

To check installation and the end-to-end workflow on the supplied dataset, run one short repetition with a reduced network and tree grid.

```sh
python train_spatial.py --smoke
python train_stratified.py --smoke
```

## Cycle dataset

`cycle_data.parquet` contains 3,301 eligible cycle pairs from eight excavation blocks, one row per current cycle. All model inputs on a row belong to the current cycle. The two support labels represent the engineering classes shown as Classes 1–10 in Table 6. The next-cycle label refers to the immediate successor in the source block before filtering. The 20 archived stable-phase inputs used in Table 8 are already selected.

| Columns | Contents |
| --- | --- |
| `cycle_id`, `block` | Original cycle key and excavation block identifier |
| `cycle_index` | Consecutive zero-based index of retained cycles within each block |
| `source_cycle_index` | Original zero-based position within the block, used for spatial grouping and neighbor purging |
| `support_current`, `support_next` | Implemented schemes at the current and next excavation cycle |
| `rising_torque`, `rising_rpm`, `rising_thrust`, `rising_advance`, `rising_tpi`, `rising_fpi` | Six rising-phase channels, each a list of 128 resampled values |
| `paramNNN_mean` | 20 selected mean measurements from the stable phase |
| `rock_mass_class`, `adverse_geology`, `hydrogeology`, `joint_development`, `rock_mass_integrity`, `rqd`, `face_water`, `rock_strength_class`, `joint_aperture_class` | Nine geological descriptors in the order of Table 4 |
| `has_tsp`, `tsp_vs`, `tsp_poisson_ratio` | Availability flag, shear-wave velocity and Poisson’s ratio. 239 cycles have both measurements. |

The stable-phase column names and their source measurements are listed below.

| Column | Measurement |
| --- | --- |
| `param011_mean` | Heat-exchanger outlet flow |
| `param018_mean` | External cooling-water inlet temperature |
| `param030_mean` | Manipulator pump oil-tank temperature |
| `param031_mean` | T1 transformer coolant flow |
| `param033_mean` | T3 transformer coolant flow |
| `param049_mean` | Foam concentrate tank level |
| `param072_mean` | Gear-oil seal tank level |
| `param079_mean` | Central lubrication grease barrel outlet pressure |
| `param107_mean` | No. 1 drive cabinet circuit 202 pressure |
| `param114_mean` | No. 2 drive cabinet circuit 202 pressure |
| `param115_mean` | No. 2 drive cabinet circuit 203 pressure |
| `param195_mean` | Auxiliary hydraulic system pressure |
| `param196_mean` | Control pump pressure |
| `param198_mean` | Recirculating cooling pump pressure |
| `param214_mean` | L2 rock-bolt system oil-tank temperature |
| `param232_mean` | Left shield displacement |
| `param233_mean` | Right shield displacement |
| `param238_mean` | Rear-left towing cylinder displacement |
| `param252_mean` | Oxygen reading at the trailer tail |
| `param253_mean` | Carbon monoxide reading in the main control room |
