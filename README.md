# Compressible Neural Particle Method (cNPM)
[![DOI](https://zenodo.org/badge/1024126343.svg)](https://doi.org/10.5281/zenodo.16310223)

This repository contains the code for the paper:
M. Shibukawa, N. Ozaki, M. Berthet, "Weakly compressible neural particle method for fluid flows simulation via physics-informed neural networks", *Results in Engineering* 33 (2027) 114726. https://doi.org/10.1016/j.rineng.2026.114726

## Overview
A PyTorch implementation of Neural Particle Methods for fluid dynamics simulations, including both incompressible (NPM) and compressible (cNPM) formulations for dam break scenarios.
The code supports:

- **NPM**: Standard incompressible Neural Particle Methods
- **cNPM**: Compressible Neural Particle Methods with density evolution
- **Dam break simulation**: Classical fluid dynamics benchmark problem
- **Dam break with wall impact** (`--test_case damBreak_wall`): the collapsing water column hits a vertical wall and runs up it
- **Hydrostatic tank** (`--test_case hydrostatic`): a closed tank used to check that the hydrostatic equilibrium is kept without spurious pressure oscillations
- **Alpha-shape free surface** (`--free_surface_mode alpha`): the free surface is re-detected at every time step
- **Weight reuse and inference only** (`--init_weights_dir`, `--predict_only`): start training from, or predict with, previously trained weights

All new features are switched on by flags. With the default values, the original dam break case behaves exactly as before.



## Installation and Setup

### Prerequisites
- Python 3.7+
- PyTorch with CUDA support
- NumPy, SciPy, Matplotlib

### Setup Instructions
1. Clone the repository
2. Install required Python packages
3. Create the database directory: `mkdir -p ./database`
4. Ensure IRK coefficient files are present in the `src/IRK/` directory

## IRK Coefficient Files

The `src/IRK/` directory contains Implicit Runge-Kutta coefficient files:

- **Butcher_IRK4.txt**: 4th-order IRK coefficients (used when `--q 4`)
- **Butcher_IRK20.txt**: 20th-order IRK coefficients (used when `--q 20`)

These files contain the Butcher tableau coefficients for implicit Runge-Kutta time integration. Additional IRK coefficient files can be obtained from the folder 'Utilities' must be downloaded from https://github.com/maziarraissi/PINNs/



## Command Line Arguments
### Model Configuration
- `--model`: Model type (`NPM`, `cNPM`) - Default: `NPM`
- `--hidden_layers`: Network architecture (e.g., `50 50 50 50`) - Default: `[60, 60]`

### Domain and Particles
- `--L`: Domain length [m]
- `--H`: Domain height [m]
- `--dl`: Particle spacing [m]
- `--particle_distribution`: Particle arrangement (`grid`, `random`) - Default: `grid`
- `--refine_times`: Particle refinement iterations - Default: `10`

### Physical Properties
- `--rho_init`: Initial density [kg/m³] - Default: `997`
- `--mu`: Dynamic viscosity [Ns/m²] - Default: `0.001016`
- `--eta`: Compressibility parameter (cNPM only) - Default: `0.01`

### Time Integration
- `--q`: Runge-Kutta order (4 or 20) - Default: `4`
- `--dt`: Time increment [s] - Default: `0.01`
- `--t_max`: Number of time steps - Default: `20`
- `--t_start`: Start time [s] - Default: `0`

### Training Parameters
- `--epoch`: Training epochs - Default: `20000`
- `--learning_rate`: Adam learning rate - Default: `1e-4`
- `--early_stopping_flg`: Enable early stopping (0/1) - Default: `0`
- `--early_stopping_patience`: Early stopping patience - Default: `1000`
- `--lbfgs_flg`: Use L-BFGS optimizer (0/1) - Default: `0`
- `--tl_flg`: Enable transfer learning (0/1) - Default: `0`

### Test Case and Walls
- `--test_case`: `damBreak` (right side x=L is open), `hydrostatic` (right side is also a wall), `damBreak_wall` (dam break in a tank with a vertical wall at x=`tank_width`) - Default: `damBreak`
- `--tank_width`: Position of the right wall for `damBreak_wall` [m]. A value of 0 or less uses `4*L` - Default: `0.0`
- `--wall_contact_dist`: For `damBreak_wall`, particles closer than this to the right wall are treated as touching it and released from the free-surface constraint p=0 [m]. A value of 0 or less uses `dl` - Default: `0.0`
- `--init_hydrostatic`: For `hydrostatic`, start from the hydrostatic pressure and density (1), or from p=0 (0) - Default: `1`

### Free Surface Detection
- `--free_surface_mode`: `static` (surface tagged at t=0 and kept fixed), `alpha` (re-detected every step with an alpha shape; `damBreak_wall` only) - Default: `static`
- `--alpha_coef`: Upper limit of the alpha-shape circumradius, as a multiple of `dl` - Default: `1.3`
- `--alpha_isolated`: Isolated particles counted as surface: `all`, or `off_wall` (exclude those within `wall_contact_dist` of a wall) - Default: `all`
- `--alpha_constrain`: Particles that get p=0: `training` (surface training points only) or `all` (all surface particles) - Default: `training`
- `--collocation_resample`: Re-draw the training points from all particles every this many epochs; 0 keeps them fixed (cNPM only) - Default: `0`

### Weight Reuse and Inference
- `--init_weights_dir`: Folder whose `weights_t{n}.pth` is used as the initial weights of step n. Empty keeps the usual behaviour - Default: `''`
- `--predict_only`: 1 skips training and only predicts with the weights in `init_weights_dir` (cNPM only) - Default: `0`
- `--best_param_warmup`: The best weights are chosen only after this epoch. Set 0 for short training runs - Default: `2000`

### Output Configuration
- `--database_path`: Output directory path - Default: `./database`
- `--result_directory_name`: Result subdirectory name - Default: `result`
- `--debug`: Enable debug mode

## Usage Examples

### NPM (Incompressible) Example
```bash
python main.py \
    --model NPM \
    --dt 0.01 \
    --t_max 30 \
    --L 0.146 \
    --H 0.292 \
    --dl 0.0073 \
    --epoch 12000 \
    --hidden_layers 50 50 50 50 \
    --database_path ./database \
    --result_directory_name NPM_result
```

### cNPM (Compressible) Example
```bash
python main.py \
    --model cNPM \
    --dt 0.01 \
    --t_max 20 \
    --L 0.1 \
    --H 0.2 \
    --dl 0.005 \
    --epoch 12000 \
    --hidden_layers 50 50 50 50 \
    --eta 0.01 \
    --database_path ./database \
    --result_directory_name cNPM_result \
    --tl_flg 1
```

### cNPM Dam Break with Wall Impact Example
```bash
python main.py \
    --model cNPM \
    --test_case damBreak_wall \
    --tank_width 0.4 \
    --wall_contact_dist 0.005 \
    --dt 0.005 \
    --t_max 100 \
    --L 0.1 \
    --H 0.2 \
    --dl 0.005 \
    --epoch 12000 \
    --hidden_layers 50 50 50 50 \
    --eta 0.01 \
    --tl_flg 1 \
    --database_path ./database \
    --result_directory_name cNPM_damBreak_wall
```
Add `--free_surface_mode alpha` to re-detect the free surface at every step.

SLURM job scripts are in `src/bash/` (for example `hydrostatic_tank.sh`). They assume a Singularity image and a database folder under `$HOME/1_NPM/`; change these paths for your environment.

## Tests
```bash
python3 -m pytest tests -q
```
The tests cover the free-surface detection, the training-point resampling, the analysis tools and a regression check that the default initial conditions are unchanged. Tests that compare with existing runs read the database given by the environment variable `WCNPM_DATABASE` and are skipped when it does not exist.

## Analysis Tools
Tools in `src/analysis/` read a finished run folder (`database_path/project_name/result_directory_name/`) and never write to it. Settings such as `dt`, `H` and `eta` are read from the run's `train_log.log`. Run them from `src/`:

```bash
cd src
# List every run under a database folder with its settings and saved steps
python3 -m analysis.inventory ../database runs.csv
# Compare runs step by step; with --ref, also particle-wise errors against a reference run
python3 -m analysis.compare_runs out/ fine_tune=../database/p/ft --ref ../database/p/ref
# Track the sharp pressure front on the initial grid and compare it with a physical shock (grid runs only)
python3 -m analysis.pressure_front ../database/p/cNPM_damBreak_wall front.csv --steps 41 52
# Evaluate the governing-equation residual at every particle with saved weights (cNPM only)
python3 -m analysis.residual ../database/p/cNPM_damBreak_wall out/ --steps 40 44
```

`src/benchmark/` contains `inference_time.py` (time of one forward pass of the network) and `pysph_dam_break_wall.py` (a PySPH reference solution of the wall-impact case; needs [PySPH](https://github.com/pypr/pysph)).

Each script explains its inputs and outputs at the top of the file.

## Repository Layout
- `src/`: Simulation code (`main.py`, `simulator.py`, `model/`, `tool/`, `IRK/`, `bash/`)
- `src/analysis/`, `src/benchmark/`: Analysis and benchmark tools for finished runs
- `tests/`: Unit and regression tests

## Output Structure

Results are saved to `database_path/project_name/result_directory_name/`:
- `ic_bc/`: Initial conditions and boundary condition data
- `figure/`: Visualization plots (pressure, velocity, density fields)
- `weights/`: Trained neural network parameters
- `loss/`: Training loss histories

## Model Selection Guide
- **NPM**: Use for incompressible flow scenarios, faster computation, established validation
- **cNPM**: Use when density variations are important, compressible effects are significant, or pressure-density coupling is required


## Citation
If you use this code, please cite the paper:

```bibtex
@article{Shibukawa2027wcNPM,
  author  = {Shibukawa, Masato and Ozaki, Naoya and Berthet, Maximilien},
  title   = {Weakly compressible neural particle method for fluid flows simulation via physics-informed neural networks},
  journal = {Results in Engineering},
  volume  = {33},
  pages   = {114726},
  year    = {2027},
  doi     = {10.1016/j.rineng.2026.114726}
}
```

The software itself is archived on Zenodo: https://doi.org/10.5281/zenodo.16310223

## Credits and Citations
This project extends the Physics-Informed Neural Networks (PINNs) framework by Maziar Raissi et al. to Neural Particle Methods (NPM) in PyTorch, focusing on compressible fluid dynamics.

We gratefully acknowledge the following resources:
- Original PINNs implementation and theory: https://github.com/maziarraissi/PINNs
- Original NPM implementation : https://gitlab.com/henningwessels/npm

These contributions were invaluable to this work, and we sincerely appreciate the authors’ kind support and guidance.
