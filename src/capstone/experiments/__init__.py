"""Experiment execution and benchmarking harnesses (E1-E4)."""

from capstone.experiments.data import (
    ExperimentDataset,
    build_synthetic_dataset,
    load_folder_dataset,
)
from capstone.experiments.plots import plot_e2e4_sweeps, plot_e3_main
from capstone.experiments.suite import run_e1, run_e2, run_e3, run_e4, write_csv

__all__ = [
    "ExperimentDataset",
    "build_synthetic_dataset",
    "load_folder_dataset",
    "plot_e2e4_sweeps",
    "plot_e3_main",
    "run_e1",
    "run_e2",
    "run_e3",
    "run_e4",
    "write_csv",
]
