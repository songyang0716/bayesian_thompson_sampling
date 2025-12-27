# Bayesian Thompson Sampling for Linear Contextual Bandits

This project implements Thompson Sampling using Bayesian inference with Normal-Inverse-Gamma conjugate priors for solving linear contextual bandit problems.

## Project Structure

### Files

- **`thompson_sampling.py`**: Core implementation module containing:
  - `BayesianLinearModel`: Bayesian linear regression model with Normal-Inverse-Gamma priors
  - `ContextualBandit`: Multi-armed bandit environment with Thompson Sampling
  - `BanditSimulation`: Simulation environment for generating synthetic data
  - `run_bandit_experiment()`: Function to run a complete experiment
  - `plot_results()`: Visualization utilities

- **`thompson_sampling_demo.ipynb`**: Jupyter notebook for:
  - Running experiments
  - Visualizing results
  - Analyzing posterior distributions
  - Comparing learned vs true weights

## Setup

### Create and Activate Virtual Environment

```bash
cd /Users/yang/Desktop/Projects/bayesian_thompson_sampling
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install --upgrade pip numpy scipy matplotlib scikit-learn pandas jupyter ipykernel
```

### Register Jupyter Kernel

```bash
source venv/bin/activate
python -m ipykernel install --user --name bayesian-ts --display-name "Python (bayesian-ts)"
```

## Usage

### Run as Script

```bash
source venv/bin/activate
python thompson_sampling.py
```

This will:
1. Run 1000 rounds of bandit learning
2. Print performance metrics
3. Generate plots saved to `bandit_results.png`

### Run in Jupyter Notebook

```bash
source venv/bin/activate
jupyter notebook
```

Then open `thompson_sampling_demo.ipynb` and:
1. Make sure the kernel is set to "Python (bayesian-ts)"
2. Run cells sequentially to execute the experiment
3. View interactive visualizations and analysis

## Key Features

### Bayesian Model

The implementation uses a **Normal-Inverse-Gamma conjugate prior**:

- **Prior**: 
  - Weights: $w \sim \mathcal{N}(\mu_0, \lambda_0^{-1} I)$
  - Noise variance: $\sigma^2 \sim \text{InvGamma}(\alpha_0, \beta_0)$

- **Likelihood**: $y = x^T w + \epsilon$, where $\epsilon \sim \mathcal{N}(0, \sigma^2)$

- **Posterior**: Updated analytically using conjugate prior properties
  - $\mu_n = \lambda_n^{-1}(\lambda_0 \mu_0 + X^T y)$
  - $\lambda_n = \lambda_0 I + X^T X$
  - $\alpha_n = \alpha_0 + n/2$
  - $\beta_n = \beta_0 + \frac{1}{2}(y^T y + \mu_0^T \lambda_0 \mu_0 - \mu_n^T \lambda_n \mu_n)$

### Thompson Sampling

For each round:
1. Sample weights from posterior distribution of each arm
2. Select arm with highest expected reward under sampled weights
3. Observe reward and update posterior

This balances **exploration** (via posterior sampling uncertainty) and **exploitation** (selecting best arm).

## Configuration Parameters

In the main block of `thompson_sampling.py` or in the notebook cells:

- `N_ROUNDS`: Number of decision rounds (default: 1000)
- `N_ARMS`: Number of available arms (default: 3)
- `DIM`: Feature dimension (default: 5)
- `NOISE_STD`: Standard deviation of observation noise (default: 0.1)
- `SEED`: Random seed for reproducibility (default: 42)

Prior hyperparameters:
- `lambda_0`: Prior precision for weights (default: 1.0)
- `alpha_0`: Inverse-Gamma shape parameter (default: 2.0, must be > 1)
- `beta_0`: Inverse-Gamma scale parameter (default: 1.0, must be > 0)

## Results

The experiment tracks:
- **Cumulative Regret**: Total opportunity cost vs optimal arm
- **Instantaneous Regret**: Per-round regret
- **Rewards**: Observed rewards per round
- **Arm Selection Frequency**: How often each arm is selected
- **Optimal Arm Selection Rate**: Percentage of times optimal arm is selected

## Example Output

```
Bayesian Thompson Sampling for Linear Contextual Bandits
======================================================================

Configuration:
  Number of rounds: 1000
  Number of arms: 3
  Feature dimension: 5
  Noise std dev: 0.1
  Random seed: 42

...

Results Summary
======================================================================
Final Cumulative Regret: 45.23
Average Regret per Round: 0.0452

Arm Selection Frequency:
  Arm 0:  315 times ( 31.5%)
  Arm 1:  206 times ( 20.6%)
  Arm 2:  479 times ( 47.9%)

Optimal Arm Selection Rate: 92.34%
```

## Mathematical Background

### Normal-Inverse-Gamma Prior

This conjugate prior is ideal for linear regression with unknown noise variance:

$$p(w, \sigma^2) = \mathcal{N}(w | \mu_0, \sigma^2 \lambda_0^{-1}) \times \text{InvGamma}(\sigma^2 | \alpha_0, \beta_0)$$

### Posterior Predictive Distribution

The posterior predictive distribution is **Student-t**:

$$p(y | x, \text{data}) = \text{Student-t}\left(\mu_n^T x, \frac{\beta_n}{alpha_n}(1 + x^T \lambda_n^{-1} x), 2\alpha_n\right)$$

This captures both epistemic uncertainty (via learned weights) and aleatoric uncertainty (noise).

## References

- Chapelle, O., & Li, L. (2011). "An Empirical Evaluation of Thompson Sampling"
- Agrawal, S., & Goyal, N. (2013). "Thompson Sampling for 1-Dimensional Bandits"
- Russo, D., Van Roy, B., Kazerouni, A., Osband, I., & Wen, Z. (2018). "A Tutorial on Thompson Sampling"

## Notes

- The posterior updates are **analytical** (closed-form), making the algorithm efficient
- No approximation methods (e.g., variational inference) are needed
- The algorithm naturally explores uncertain arms and exploits promising ones
- Regret scales logarithmically with time under certain conditions
