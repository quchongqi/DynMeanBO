# DynMeanBO

Official implementation of **DynMeanBO**, proposed in the ICLR 2026 paper:

**Incorporating Expert Priors into Bayesian Optimization via Dynamic Mean Decay**

## Overview

Bayesian Optimization (BO) is widely used for optimizing expensive black-box functions.  
In many real-world scenarios, domain experts possess prior knowledge about promising regions of the search space. However, existing prior-informed BO methods are often complex, tied to specific acquisition functions, or sensitive to inaccurate priors.

We propose **DynMeanBO**, a simple and general framework that incorporates expert priors into the **Gaussian Process mean function** with a **dynamic decay mechanism**.

Key idea:

- Use expert prior distribution $\pi(\mathbf{x})$ to construct the GP mean function
- Gradually decay the influence of the prior during optimization
- Allow BO to benefit from expert knowledge early while remaining robust to incorrect priors

The prior mean is defined as $m_\text{prior}(\mathbf{x}) = A \cdot \pi(\mathbf{x}) + B$, and its influence decays dynamically as more observations are collected.

---

## Key Features

- Simple integration of expert prior knowledge
- Compatible with **any acquisition function**
- Negligible computational overhead
- Robust to inaccurate priors
- Theoretical convergence guarantees (for EI and UCB)

---

## Installation

### 1 Clone the repository

```bash
git clone https://github.com/quchongqi/DynMeanBO.git
cd DynMeanBO
```

### 2 Create environment

**Option 1: Using conda environment file (recommended)**

```bash
conda env create -f env.yaml
conda activate dynmeanbo
```
**Option 2: Manual installation**

```bash
conda create -n dynmeanbo python=3.9
conda activate dynmeanbo
pip install -r requirements.txt
```

### 3 Add paths

```bash
source add_paths.sh
```

## Running Experiments

First, navigate to the directory:

```bash
cd botorch
```

### 1 Run experiments with good expert priors

To reproduce the experiments with **good expert priors**, run:

```bash
bash botorch/benchmarking/all_experiments.sh
```

### 2 Run experiments with bad expert priors

To run experiments with bad expert priors, first modify the configuration file:
```bash
botorch/configs/conf.yaml
```
Change  ```prior: default``` to ```prior: bad_prior```

Then run the same script again:

```bash
bash botorch/benchmarking/all_experiments.sh
```

## Generating Figures
After all experiments are finished, you can reproduce the figures in the paper using the following scripts.

First, navigate to the directory.

```bash
cd .. 
```

### Experiment 1
Generate the performance plots:

```bash
python plot_good_test1.py
```
Generate the running time plots:

```bash
python plot_test1_time.py
```
### Experiment 2

For good expert priors:

```bash
python plot_good_test2.py
python plot_test2_good_time.py
```

For bad expert priors:

```bash
python plot_bad_test2.py
python plot_test2_bad_time.py
```

### Plot Legends
To generate the legends used in the figures:

```bash
jupyter notebook plot_legend.ipynb
```

and

```bash
jupyter notebook plot_legend_time.ipynb
```

## PD1 Benchmarks

The **PD1 benchmarks** require datasets from the
[mf-prior-bench](https://github.com/automl/mf-prior-bench) repository.

Due to their large size, these datasets are **not included** in this repository.

### Download PD1 datasets

First clone the benchmark repository:

```bash
git clone https://github.com/automl/mf-prior-bench.git
cd mf-prior-bench
```

Then download the datasets:

```bash
python -m mfpbench.download
```

After downloading, the surrogate models (two JSON files per task) should be located in:

```
mf-prior-bench/data/surrogates
```

The PD1 tasks used in our experiments are:

```
wmt
lm1b
cifar
```

For more details, please refer to the official repository:
https://github.com/automl/mf-prior-bench

## Citation

If you find this work useful, please consider citing:

```
@inproceedings{qu2026dynmeanbo,
  title={Incorporating Expert Priors into Bayesian Optimization via Dynamic Mean Decay},
  author={Qu, Chongqi and Liu, Meiqin and Lan, Jian and Dong, Shanling and Liu, Zhunga},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```
