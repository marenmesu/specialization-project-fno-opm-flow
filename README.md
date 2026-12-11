# Specialization Project: FNO Surrogate for OPM Flow

Code for a specialization project in Petroleum Engineering (Reservoir Technology) at NTNU, by Maren Melting Sunde.

The project trains a Fourier Neural Operator (FNO) as a surrogate for the reservoir simulator OPM Flow. The FNO takes a permeability field (and, for the faulted model, a fault transmissibility multiplier) and predicts the production curves of the wells. A ridge regression model is used as a baseline.

## Folders

- `shoebox/`: the simple shoebox model.
  - `SHOEBOX.DATA`: OPM Flow input deck.
  - `ensemble.py`: generates, runs and collects an ensemble where only the permeability varies.
  - `train_fno.py`: trains the FNO and the ridge baseline.
  - `plot_check.py`: quality check plots of the ensemble.
  - `plot_representative.py`: the same script as in `faulted/`. Use `--module train_fno --model fno_model.pt --prefix shoebox`.
  - `results/`: the error of the test runs and the figures of the best, the median and the worst test run.
- `faulted/`: the faulted model with five wells and 15 years of simulation.
  - `COMPART_V3.DATA`: OPM Flow input deck.
  - `ensemble_fault.py`: generates, runs and collects an ensemble where the permeability field and the fault multiplier vary.
  - `train_fno_fault.py`: trains the FNO and the ridge baseline on 17 well curves.
  - `plot_fault.py`: check plots of the ensemble.
  - `ridge_only.py`: the ridge baseline and the breakthrough time error, without PyTorch.
  - `learning_curve_fno.py`: test error for 50, 100, 200, 400 and 800 training runs.
  - `learning_curve_seeds.py`: repeats the training size experiment with other seeds and gives the mean and the standard deviation.
  - `plot_representative.py`: the error of every test run, and plots of the best, the median and the worst test run.
  - `results/`: figures of the ensemble and the learning curve, the ridge results (`ridge_metrics.json`), the learning curve with three seeds, the error of the test runs, and the figures of the best, the median and the worst test run.

Run the scripts from inside the folder they are in. The scripts with command line options print them with `--help`.

## Workflow (faulted model)

1. `python ensemble_fault.py all --n 1000 --jobs 4` makes and runs the simulations and writes `dataset_fault.npz`. This needs OPM Flow and `pip install resdata`.
2. `python plot_fault.py --data dataset_fault.npz` makes check plots.
3. `python train_fno_fault.py --data dataset_fault.npz` trains the FNO and compares it with the ridge baseline.
4. `python learning_curve_fno.py --data dataset_fault.npz` runs the training size experiment.
5. `python learning_curve_seeds.py --data dataset_fault.npz --seeds 1 2` repeats it with two more seeds.
6. `python plot_representative.py --data dataset_fault.npz --module train_fno_fault --model fno_fault_model.pt` shows the best, the median and the worst test run.

The datasets and trained models are not included in the repository, because of their size. They can be recreated with the scripts above.

## Requirements

Python 3 with `numpy`, `scipy`, `matplotlib`, `torch` and `resdata`, and OPM Flow to run the simulations.
