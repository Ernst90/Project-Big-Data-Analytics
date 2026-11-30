# Stochastic Optimization Algorithms from Scratch for Linear Regression

Implementation and empirical evaluation of 7 gradient-based optimization algorithms written from scratch in R for linear regression, completed as part of **Big Data Analytics (STATS 5016)** at the **University of Glasgow**.

## Overview
This project implements and benchmarks batch and stochastic optimization methods without relying on built-in solver packages, comparing convergence behavior, parameter estimation accuracy, and computational efficiency across two datasets:
1. **Experiment 1 (`simulated_data.csv`, $n = 1,000$):** Controlled synthetic regression benchmark.
2. **Experiment 2 (`weather_data.csv`, $n = 96,453$):** Real-world empirical weather dataset evaluation.

### Implemented Optimizers (`optimizers.r`)
* **GD** (`gd`) — Batch Gradient Descent
* **SGD** (`sgd`) — Stochastic Gradient Descent
* **MSGD** (`msgd`) — Momentum Stochastic Gradient Descent
* **NAG-SGD** (`nagsgd`) — Nesterov Accelerated Gradient SGD
* **AdaGrad** (`adagrad`) — Adaptive Gradient Algorithm
* **RMSProp** (`rmsprop`) — Root Mean Square Propagation
* **Adam** (`adam`) — Adaptive Moment Estimation

## Repository Structure
* **`optimizers.r`** — Core implementations of the 7 optimization algorithms (`gd`, `sgd`, `msgd`, `nagsgd`, `adagrad`, `rmsprop`, `adam`).
* **`cost.r`** — Objective (`lmf`) and gradient (`lmgrad`) functions for linear regression.
* **`experiment1.R` & `experiment2.R`** — End-to-end experiment scripts (automatically load `optimizers.r` and `cost.r`, run all 7 optimizers, and export results and plots).
* **`simulated_data.csv` & `weather_data.csv`** — Input datasets used in Experiments 1 and 2.
* **`design_matrix_*.csv`, `cost_iterations_*.csv`, `parameter_estimates_*.csv`, `final_cost_*.csv`** — Saved design matrices, convergence histories, parameter estimates, and final objective values.
* **`exp1_overview_1x2.pdf` & `exp2_overview_2x2.pdf`** — Convergence and diagnostic plots from both experiments.
* **`report.pdf` (`report.tex`, `references.bib`)** — Full technical report detailing methodology, theoretical background, and experimental findings.

## How to Run
1. **Clone the repository:**
   ```bash
   git clone https://github.com
   ```
2. **Install required R packages** (if not already installed):
   ```r
   install.packages(c("ggplot2", "gtable"))
   ```
   *(Note: `grid` is included with base R.)*
3. **Run the experiments** from the repository root directory (`optimizers.r` and `cost.r` are sourced automatically inside each script):
   ```r
   source("experiment1.R")
   source("experiment2.R")
   ```
