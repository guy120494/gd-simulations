
# Thesis Experiments — Gradient Descent Dynamics

This repository contains code for running controlled gradient descent experiments on a 1D two-neuron ReLU network, plus wider two-layer ReLU networks on a disk dataset.

The main CLI (`python main.py`) runs **Experiment 5f**. Trainable-output-weight runs (A–D) and disk experiments are documented below.

---

# Model

We study a 1D ReLU network with two neurons:

[
f(x) = v_1 \mathrm{ReLU}(w_1 x + b_1) + v_2 \mathrm{ReLU}(w_2 x + b_2)
]

For this experiment:

* Number of neurons: `k = 2`
* Output weights: `v = [1, -1]` (fixed during training)
* Initialization:

  * ( w_1, w_2 \sim \mathcal{N}(0,2) )
  * ( b_1 = b_2 = 0 )

Training is performed using full-batch gradient descent with **exponential loss**:

[
L = \frac{1}{n} \sum_i \exp(-y_i f(x_i))
]

---

# Experiment — Description

Each run:

1. Initializes the network randomly.
2. Runs gradient descent.
3. Stops when one of the following occurs:

### Hit Condition

Both:

* ( |w_1 + b_1 + w_2 - b_2| < \text{tol} )
* Loss < `loss_threshold`

### Loss Abort

If after 10,000 iterations the loss is still above the threshold.

### Max Iterations

If `max_iterations` is reached.

The experiment records:

* Hit times
* Final parameters
* Loss values
* A geometric metric:
  [
  \min(|b_2 - b_1|,\ |w_1^{(0)} + w_2^{(0)}|/2)
  ]

---

# How to Run

From the project root directory:

```bash
python main.py
```

By default this runs:

* `num_runs = 10_000`
* `learning_rate = 0.01`
* `max_iterations = 10_000_000`
* `seed = 42`

---

# CLI Arguments

You can override parameters:

```bash
python main.py \
  --runs 10000 \
  --lr 0.05 \
  --max-iterations 1000000 \
  --seed 123
```

### Available Arguments

| Argument                    | Description                                  |
| --------------------------- | -------------------------------------------- |
| `--runs`                    | Number of independent random initializations |
| `--lr` or `--learning-rate` | Learning rate                                |
| `--max-iterations`          | Maximum GD iterations                        |
| `--seed` or `-s`            | Random seed                                  |

---

# Output Files

Running the experiment produces:

* `experiment_5f_runs.csv` — detailed results per run
* `experiment_5f_summary.txt` — overall statistics
* `experiment_5f_hit_time_hist.png`
* `experiment_5f_hit_time_hist.csv`
* `experiment_5f_metric_hist.png`
* `experiment_5f_metric_hist.csv`

---

# Experiment — Trainable Output Weights

Same 1D two-neuron ReLU network and exponential loss as Experiment 5f. Data are the two points ( (-1, -1) ) and ( (1, 1) ). Training is simultaneous full-batch gradient descent in float64, with a constant learning rate and no momentum or regularization.

Each run:

1. Initializes the network from one of the cohorts below.
2. Runs gradient descent in one mode:
   * Fixed: only ( w, b ) are trained. ( v ) stays at its initial value.
   * Trainable: all six parameters are trained with the same learning rate.
3. Stops when one of the following occurs:

### Loss Abort

If at step 10,000 the loss is still at least `0.5`. Status code `1`.

### Nonfinite

If a parameter becomes non-finite. Status code `2`.

### Max Iterations

If the step budget for that run is reached. Status code `0` (completed).

The experiment records, at geometrically spaced checkpoints and at each decade of steps:

* Parameters ( w_1, b_1, w_2, b_2, v_1, v_2 )
* Loss
* Margin: exact distance from the nearest training point to the zero set
* Gap: ( 1 - \text{margin} )
* Status and the step at which the run stopped

### Initialization

Two cohorts. Both start with ( b_1 = b_2 = 0 ) and ( v = (1, -1) ), unless a run overrides ( v ).

* He: ( w_1, w_2 \sim \mathcal{N}(0, 2) ), `default_rng(42)`, the same draws as the paper's main experiment
* Theorem box: 32 draws with ( w_1 \sim U(2.7, 3) ) and ( w_2 \sim -U(0, 0.5) ), `default_rng(42)`

Run C also uses these output-weight initializations (trainable mode only):

* `unit`: ( v = (1, -1) )
* `balanced`: ( |v_j| = \|(w_j, b_j)\| ), signs ( +, - )
* `random`: ( v \sim \mathcal{N}(0, 1) )
* `small`: ( v = (0.1, -0.1) )

### Runs

| Run | What is trained                                                                 | Steps | Learning rate |
| --- | ------------------------------------------------------------------------------- | ----- | ------------- |
| A   | 10,000 He + 32 box, fixed and trainable                                        | 10^7  | 0.05          |
| B   | 200 He seeds that completed both modes in A (seed 2026) + 32 box, both modes   | 10^9  | 0.05          |
| C   | first 2,000 He + 32 box, trainable only, four ( v ) initializations            | 10^7  | 0.05          |
| D   | first 2,000 He + 32 box, fixed and trainable                                   | 10^7  | 0.01 and 0.1  |
| E   | B's 200 He seeds + 32 box, both modes, data ( (-r, -1), (r, 1) ) for each r in `--radii` | 10^9  | 0.05          |

Runs B and E use the 200 He seeds listed in `configs/rate_seeds.json`. They were drawn (seed 2026) from the He seeds whose fixed and trainable runs both completed in run A, so neither run needs `results_A` to start.

Run E repeats run B with the data moved to ( (-r, -1) ) and ( (r, 1) ). The largest possible margin is then ( r ), so gap = ( r - \text{margin} ), and the analysis compares gap / ( r ). It uses the same He seeds as B (`configs/rate_seeds.json`); at ( r \ne 1 ) some of them can fail the loss filter. Pairs are formed per ( r ). Run E has no ( r = 1 ) runs by default: `analyze.py` takes ( r = 1 ) from run B when the checkpoints match. With ( r = 1 ) the kernel reproduces run B bit for bit.

Run F (`run_wide.py`, kernel `wide_kernel.cpp`) asks the same question for a wide network on high-dimensional data: ( f(x) = \sum_j v_j \mathrm{ReLU}(W_j \cdot x + b_j) ) with ( k = 10 ) neurons on the disk dataset of `wide_network_experiments/disk_dataset.py` (( n = 20 ) points in ( \mathbb{R}^5 )) with the first coordinate moved from ( \pm 1 ) to ( \pm r ). Data and He initialisation per seed are those of `experiment_disks.py` (seeds 42, 43, ...; ( b = 0 ), ( v = (+1, \dots, -1, \dots) ), fixed or trained). The hyperplane ( x_1 = 0 ) has margin ( r ) and gap = ( r - \text{margin} ); this is also the largest linear margin of every dataset used (hard SVM, within 0.5%); a network can in principle do better, so the gap can be negative. The margin is the exact distance from the nearest point to the zero set of ( f ): on each activation region ( f ) is linear and the distance to its zero piece is a projection onto a polyhedron, a small QP solved with DAQP (`pip install daqp`) and refined exactly on the active constraints. Every distance is checked against the optimality conditions, and a region is dropped as empty only with a verified bound. (`quadprog`, used first, looped forever on some regions; scipy's NNLS, used next, crashes on others and can return a wrong point. The margins of the finished runs, computed with NNLS, agree with DAQP on 200 random checkpoints to 1e-15.). Runs whose loss is not below ( 1/n ) at step 10,000 are stopped (for ( n = 2 ) this is run E's filter).

`--spread s` multiplies the other ( d - 1 ) coordinates by ( s ), so they lie in the ball of radius ( s\sqrt{d} ) (( s = 1 ) is the dataset above; the largest linear margin stays ( r ), since scaling those coordinates keeps the two classes' projections on them overlapping). The spread sweep asks whether the switch in the convergence rate is set by ( r ) itself, as for two neurons, or by ( r ) relative to the spread of the data: ( s \in \{0.1, 0.3, 1, 3\} ) and ( r \in \{0.1, 0.2, 0.5, 0.9, 1, 1.1, 2, 5\} ) for each optimizer, in `results_F_<optimizer>_s<s>/` (and `results_F_<optimizer>_extra/` for the radii that ( s = 1 ) lacked). GD is not run at ( s = 3 ): with He initialisation, ( |f(x)| ) reaches about 15 at the start, so the loss is about ( e^{12} ) and the first step overflows the exponential for every ( \eta \ge 10^{-4} ) tried (90% or more of the runs); Adam's step is bounded by ( \eta ), so Adam and Adam with ( \varepsilon = 0 ) run there.

```bash
python run_wide.py F --optimizer gd --radii 0.5 0.9 0.95 1 1.05 2      # results_F_gd (50 seeds, 1e9 steps)
sbatch run_F.sbatch --optimizer adam --radii 0.5 0.9 0.95 1 1.05 2   # on the cluster
sbatch run_F.sbatch --optimizer adam0 --spread 0.3 --radii 0.1 0.2 0.5 0.9 1 1.1 2 5   # results_F_adam0_s0.3
sbatch run_F.sbatch --optimizer adam0 --radii 0.1 0.2 1.1 5 --out results_F_adam0_extra   # s = 1, missing radii
```

The width sweep runs the same script on run E's data, the two points ( (\pm r, \pm 1) ) in 1D (`--d 1 --n 2`), with ( k \in \{2, 3, 4, 10, 100\} ) neurons and the radii of run E, in `results_W_k<k>_<optimizer>/`. It asks whether the switch at ( r = 1 ) of the two-neuron network survives width alone, with the data unchanged; the largest margin of any classifier is ( r ) at every ( k ). For ( d = 1 ) the margin is found from the kinks ( -b_j / w_j ): ( f ) is linear between consecutive kinks, so the zero set is each piece's zero or the whole piece where ( f = 0 ) (tested against the pattern enumeration). Seeds per ( k ) (400, 300, 200, 100, 100) give about 100 runs per cell that pass the loss filter, which only about a quarter of the two-neuron initialisations do.

```bash
sbatch -c 32 run_F.sbatch --optimizer gd --k 4 --d 1 --n 2 --seeds 200 --radii 0.5 0.9 0.95 1 1.05 2 --out results_W_k4_gd
```

`python analyze.py --only W` analyses every `results_W*/` folder (or the folders given with `--w-dir`) and replaces only the width-sweep entry `W_width` of `summary.json`. A run is fast when its gap / r falls by at least 0.75 decades over the last two decades of steps (a mean local exponent of 3/8 or more; ( 1/\ln t ) gives about 0.1 decades, ( t^{-1/2} ) gives 1), or ends below ( 10^{-10} ). A threshold on the gap alone misclassifies two kinds of run: slow runs whose constant is small, and runs at the intermediate rate that trainable output weights reach at ( r = 0.5 ), with exponent about 0.25 for two neurons too. An opposite pair is a point and a neuron whose output weight votes against the point's label, ( \operatorname{sign}(v_j) y_i < 0 ). The pattern counts as open when an opposite pair changes sign in the last decade and no opposite pair stays active through it. Sign changes are only seen at the checkpoints. Figures:

- `W_gap_vs_t_<optimizer>`: gap / r against t, one row per width.
- `W_fast_share`, `W_exponent` and `W_pattern`: against r, one line per width. `W_pattern` shows the open-pattern share and the fast share.

`run_unstick.py` tests whether neurons stuck on for points of the other label cause the slow rate. From the networks saved at step 10⁶ it makes the smallest weight change that turns every stuck pair off (`unstick`), or half of that change, which leaves stuck neurons (`half`), and continues GD to the end of the original run, which is the unchanged control. Restarting without a change reproduces the original run exactly. Results go to `results_U_<source>/all.npz`.

```bash
sbatch run_U.sbatch results_W_k3_gd:0.5 results_W_k4_gd:0.5 results_W_k10_gd:0.5 results_F_gd_s0.1:0.5,0.9
```

`run_factors.py` asks what breaks the fast rate of the two-neuron network at ( r < 1 ), changing one property of the data at a time: asymmetric points, more points in 1D, two points in ( \mathbb{R}^5 ), 20 points in ( \mathbb{R}^5 ), and one extra point at a chosen distance (`python run_factors.py list` describes the cases). GD, fixed output weights, about 100 runs per case and radius; results in `results_T/<case>_r<r>.npz`.

```bash
sbatch run_factors.sbatch sym1d asym1d sym5d two5d extra1.2 extra1.5 extra2 extra3
sbatch run_factors.sbatch many1d disk
```

`python analyze.py --only T` reads `results_T/` (or `--t-dir`) and replaces only the entry `T_factors` of `summary.json`: per case and radius the share of fast runs (same rule as the width sweep), the decades the gap falls over each of the last two decades, the final gap / best margin, and the hand prediction where there is one. Figures: `T_factors` (median gap against steps at r = 0.5 and 1.1, one column per property changed, the paper's data dashed in each) and `T_factors_vs_r` (fast share and decay against r).

`python paper_figures.py` draws the paper's summary figures from `summary.json` alone: `paper_width_fast_share` (fast share against r, one line per width; GD, fixed output weights) and `paper_wide_fast_share` (10 neurons, 20 points in R^5: fast share against r per optimizer, one line per scale of the other coordinates), as PNG/PDF and as pgfplots in `figures/tikz/`.

It also draws the two main-body figures, at printed size in a Times-like font and as PDF only: `paper_rate_two_neurons` (gap / r against steps for two neurons at each radius: geometric mean ± ½ std of the log over the fast runs below r = 1, over all runs from r = 1 up; needs `results_compact/results_W_k2_gd.npz`) `paper_rate_histogram` (for two neurons at each radius, a histogram of the decades each run's gap falls from 10^7 to 10^9 updates, split at the fast cut; r = 1.05 is left out as it looks like r = 1) and `paper_factors_fast_share` (fast share against r, one panel per departure from the theory's setting: asymmetry, more points, width, dimension, trainable output layer).

`python run_wide.py test` runs its self-tests: the kernel against numpy for all optimizers, ( k = 2, d = 1 ) against run E's kernel, and the distance against run E's exact 1-D margin, the 1-D kink path against the pattern enumeration, a 2-D ray search, and rotation invariance.

---

# How to Run — Trainable Output Weights

From the directory that contains `run_experiment.py` (needs Python 3 with numpy, and a C++17 compiler for `train_kernel.cpp`):

```bash
python run_experiment.py A
```

Then, in order:

```bash
python run_experiment.py B
python run_experiment.py C
python run_experiment.py D
python run_experiment.py E --radii 0.5 2
python run_experiment.py E --optimizer adam --radii 0.5 1 2 --out results_E_adam
python run_experiment.py E --optimizer adam0 --radii 0.5 1 2 --out results_E_adam0
python analyze.py
```

Run E with a smaller step budget and its own output directory, for a quick look:

```bash
python run_experiment.py E --radii 0.5 0.9 1 2 --steps 1e7 --out results_E_pilot
python analyze.py --e-dir results_E_pilot
```

`python run_experiment.py test` builds the kernel and runs the self-tests only.

---

# CLI Arguments — Trainable Output Weights

```bash
python run_experiment.py A --workers 12
```

| Argument   | Description                                                                 |
| ---------- | --------------------------------------------------------------------------- |
| `exp`      | `test`, `A`, `B`, `C`, `D`, `E`, or `calibrate`                             |
| `--workers`| Thread pool size for training. Default: `os.cpu_count()`                    |
| `--radii`  | Run E: data radii ( r ). Default: `0.5 2`                                    |
| `--optimizer` | Run E: `gd` (default) or `adam` (β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸, learning rate 0.05, as in `wide_network_experiments/core.py`) or `adam0` (the same with ε = 0: the kernel keeps the gradient and the moments relative to a running scale, so the run stays finite after the loss underflows; Adam's update does not change when all gradients are scaled by a constant) |
| `--steps`  | Override the step budget, for example `1e7`                                 |
| `--out`    | Output directory. Default: `results_<exp>`                                  |

`calibrate` times a single run of ( 10^8 ) steps and prints steps per second.

---

# Output Files — Trainable Output Weights

Each run writes a directory `results_A`, `results_B`, `results_C`, `results_D`, or `results_E`:

* `trajectories.npz` — checkpoints, parameters, loss, margin, gap, status, stop step, and the run config (including the data radius `radius`)
* `runs.csv` — one row per run: config, status, initial and final parameters, final loss and margin, gap at each decade from ( 10^3 ) onward
* `checkpoints_decades.csv` — completed runs at ( t = 0 ) and at each decade
* `meta.json` — step budget, run counts, timings, machine, and validation checks

`python analyze.py` reads those directories and writes `summary.json` and the figures under `figures/`.

Run E and run F gap curves (log–log) come in two statistics: the median with an interquartile band (no suffix) and the geometric mean with ± ½ std of the log (suffix `_meanlog`; runs whose gap is ≤ 0 at a checkpoint are left out there). `F_spread_stuck` shows the share of runs in which a neuron stays on, through the last decade, for a point of the other label (any point: in the 1-D sweep the stuck neuron is never at the point that sets the margin). Run F is read from every `results_F*/` folder (one per optimizer) and gives `F_gap_vs_t_<optimizer>`, `F_fast_share_vs_radius` (share of fast runs, by the same rate rule as the width sweep; runs whose margin exceeds r are not fast and are counted in `frac_margin_above_r`, since r is only the largest linear margin) and `F_fast_slow_<optimizer>` (fast and slow runs apart, drawn when at least 10% of some cell is fast). Folders with the same optimizer and spread are merged (`results_F_<optimizer>_extra/` into ( s = 1 )); other spreads give `F_gap_vs_t_<optimizer>_s<s>` and `F_fast_slow_<optimizer>_s<s>`, and the sweep gives `F_spread_fast_share` and `F_spread_exponent` (share of fast runs and median local exponent over the last decade, against ( r ) and against ( r / (s\sqrt{d}) ), one line per spread).

`python analyze.py --tex` additionally converts each figure to editable pgfplots/TikZ code with `matplot2tikz` (the same library as `plot_dist_comparison.py`), `figures/tikz/<name>.tex`, and writes a standalone `figures/figures.tex` that inputs them all (`cd figures; pdflatex figures.tex`). The TikZ files need `pgfplots` with the `groupplots` library. The curve plots (A, B, C) show the mean with a ± ½ std band with a logarithmic x-axis and a linear y-axis (the y-axis is linear in `plot_dist_comparison.py` too).

---

# Wide Network Experiments

`main_disks.py` trains a 2-layer with 10 neurons ReLU network on the 2-disk dataset (`wide_network_experiments/experiment_disks.py`).

The commands used to run the disk experiments (200 runs, lr=0.1, number of neurons=10, input's dimension=5, training set size=20):

```bash
# Adam
python main_disks.py --optimizer adam --max-iterations 1000001 --k 10 --d 5 --n 20 --lr 0.1 --num-runs 200 --report-every 100000

# GD
python main_disks.py --optimizer gd --max-iterations 1000001 --k 10 --d 5 --n 20 --lr 0.1 --num-runs 200 --report-every 100000
```

See `python main_disks.py --help` for the full list of arguments (dataset size, network width, optimizer, output paths, etc.).

---

# Project Structure

```
core.py           # Network, gradients, GD
experiments.py    # Experiment 5f implementation
datasets.py       # Dataset generation
init_utils.py     # Parameter initialization
cli.py            # Command-line interface
main.py           # Entry point

wide_network_experiments/disk_*.py    # Disk experiment code (dataset, network, trainer, CLI)
main_disks.py                   # Entry point — run this to run the disk experiments
run_experiment.py / analyze.py  # Trainable-output-weight runs A–D (see section above)
```

---

# Notes

* Output weights `v` are fixed.
