"""
Bayesian Thompson Sampling for Linear Contextual Bandits

This module implements Thompson Sampling using Bayesian inference with
Normal-Inverse-Gamma conjugate priors for linear contextual bandits.

The model assumes:
- Linear relationship: y = x^T * w + noise
- Prior: Normal-Inverse-Gamma conjugate prior for (w, sigma^2)
- Likelihood: Normal with unknown mean and variance
- Posterior: Updated analytically using conjugate prior properties
"""

import numpy as np
from scipy.stats import norm, invgamma
from typing import Tuple, Dict, List
import matplotlib.pyplot as plt


class BayesianLinearModel:
    """
    Bayesian linear model with Normal-Inverse-Gamma conjugate priors.
    
    Parameters for Normal-Inverse-Gamma prior:
    - mu_0: Prior mean for weights (d,)
    - lambda_0: Precision parameter for weights prior
    - alpha_0: Shape parameter for Inverse-Gamma prior on sigma^2
    - beta_0: Rate parameter for Inverse-Gamma prior on sigma^2
    """
    
    def __init__(self, dim: int, mu_0: np.ndarray = None, lambda_0: float = 1.0,
                 alpha_0: float = 2.0, beta_0: float = 1.0):
        """
        Initialize the Bayesian linear model.
        
        Args:
            dim: Dimension of the feature vector
            mu_0: Prior mean for weights (default: zero vector)
            lambda_0: Precision parameter for weights prior (default: 1.0)
            alpha_0: Shape parameter for Inverse-Gamma prior (default: 2.0, must be > 1)
            beta_0: Scale parameter for Inverse-Gamma prior (default: 1.0, must be > 0)
        """
        self.dim = dim
        
        # Prior hyperparameters
        self.mu_0 = mu_0 if mu_0 is not None else np.zeros(dim)
        self.lambda_0_scalar = lambda_0  # Store scalar lambda_0 for reference
        self.lambda_0 = lambda_0 * np.eye(dim)  # Prior precision matrix
        self.alpha_0 = max(alpha_0, 1.01)  # Ensure alpha > 1 for valid mean
        self.beta_0 = max(beta_0, 1e-6)  # Ensure beta > 0
        
        # Posterior hyperparameters (initialized to prior)
        self.mu = self.mu_0.copy()
        self.lambda_n = self.lambda_0.copy()
        self.alpha_n = self.alpha_0
        self.beta_n = self.beta_0
        
        # Data statistics for efficient updates
        self.X_T_X = np.zeros((dim, dim))
        self.X_T_y = np.zeros(dim)
        self.y_T_y = 0.0
        self.n = 0  # Number of samples seen
    
    def update(self, x: np.ndarray, y: float) -> None:
        """
        Update the posterior distribution with a single observation.
        
        Uses the Normal-Inverse-Gamma conjugate prior update formulas.
        
        Args:
            x: Feature vector (d,)
            y: Scalar target value
        """
        x = np.asarray(x).reshape(-1)
        assert x.shape[0] == self.dim, f"Feature dimension mismatch: expected {self.dim}, got {x.shape[0]}"
        
        # Update sufficient statistics
        self.X_T_X += np.outer(x, x)
        self.X_T_y += x * y
        self.y_T_y += y ** 2
        self.n += 1
        
        # Update posterior hyperparameters analytically
        self._update_posterior()
    
    def _update_posterior(self) -> None:
        """
        Update posterior hyperparameters using conjugate prior update formulas.
        
        For Normal-Inverse-Gamma prior with linear model y = x^T w + noise:
        - lambda_n = lambda_0 + sum(x_i x_i^T) = lambda_0 I + X^T X
        - mu_n = lambda_n^{-1} (lambda_0 mu_0 + X^T y)
        - alpha_n = alpha_0 + n/2
        - beta_n = beta_0 + 0.5 * (y^T y + mu_0^T lambda_0 mu_0 - mu_n^T lambda_n mu_n)
        """
        # Posterior precision matrix (inverse covariance)
        # this corresponds to the Sigma (Σ) in the paper (A hybrid bandit model with visual prior - formula 18)
        self.lambda_n = self.lambda_0 * np.eye(self.dim) + self.X_T_X
        
        # Posterior mean
        # this corresponds to the mu (t) in the paper (A hybrid bandit model with visual prior - formula 18)
        # the parentheses are fine, and np.linalg.solve(A, b) is exactly “take A^{-1} then multiply by b”, but done numerically stably without forming the inverse.
        
        self.mu = np.linalg.solve(self.lambda_n, 
                                   self.lambda_0 @ self.mu_0 + self.X_T_y)
        
        # print(self.mu.shape).     # 5, 5
        # Posterior shape parameter for sigma^2
        self.alpha_n = self.alpha_0 + self.n / 2.0
        
        # Posterior scale parameter for sigma^2
        # Compute quadratic term: mu_0^T lambda_0 mu_0

        prior_quad = float(np.dot(self.mu_0, self.lambda_0 @ self.mu_0).item())
        # Compute quadratic term: mu_n^T lambda_n mu_n
        posterior_quad = float(np.dot(self.mu, self.lambda_n @ self.mu).item())
        
        quadratic_term = float(self.y_T_y) + prior_quad - posterior_quad
        self.beta_n = self.beta_0 + 0.5 * max(quadratic_term, 1e-6)
    
    def sample_weights(self, n_samples: int = 1) -> np.ndarray:
        """
        Sample weights from the posterior distribution using Thompson Sampling.
        
        Samples sigma^2 ~ Inverse-Gamma(alpha_n, beta_n)
        Then samples w | sigma^2 ~ N(mu_n, sigma^2 * lambda_n^{-1})
        
        Args:
            n_samples: Number of samples to draw
            
        Returns:
            Samples of shape (n_samples, dim)
        """
        samples = np.zeros((n_samples, self.dim))
        
        for i in range(n_samples):
            # Ensure parameters are valid scalars
            alpha_safe = max(float(self.alpha_n), 1.01)
            beta_safe = max(float(self.beta_n), 1e-6)
            
            # Sample variance from Inverse-Gamma
            # scipy uses scale parameterization: scale = beta (for shape alpha, scale beta)
            sigma_sq = invgamma.rvs(a=alpha_safe, scale=beta_safe)
            sigma_sq = max(float(sigma_sq), 1e-6)  # Ensure positive
            
            # Sample weights from Normal distribution
            cov = sigma_sq * np.linalg.inv(self.lambda_n)
            samples[i] = np.random.multivariate_normal(self.mu, cov)
        
        return samples
    
    def predict_mean(self, x: np.ndarray) -> float:
        """
        Predict mean response using posterior mean weights.
        
        Args:
            x: Feature vector (d,)
            
        Returns:
            Predicted mean value
        """
        x = np.asarray(x).reshape(-1)
        return np.dot(self.mu, x)
    
    def predict_distribution(self, x: np.ndarray) -> Tuple[float, float]:
        """
        Get the predictive distribution for a feature vector.
        
        The predictive distribution is Student-t:
        p(y | x, data) = Student-t with:
        - mean: mu_n^T x
        - variance: (beta_n(1 + lambda_n^{-1}_{xx})) / alpha_n
        - df: 2 * alpha_n
        
        Args:
            x: Feature vector (d,)
            
        Returns:
            Tuple of (mean, variance)
        """
        x = np.asarray(x).reshape(-1)
        mean = np.dot(self.mu, x)
        
        # Posterior predictive variance
        lambda_n_inv = np.linalg.inv(self.lambda_n)
        x_quad = np.dot(x, lambda_n_inv @ x)
        variance = (self.beta_n / self.alpha_n) * (1 + x_quad)
        
        return float(mean), float(variance)
    
    def get_posterior_params(self) -> Dict:
        """
        Get current posterior hyperparameters.
        
        Returns:
            Dictionary with posterior parameters
        """
        return {
            'mu': self.mu.copy(),
            'lambda_n': self.lambda_n.copy(),
            'alpha_n': self.alpha_n,
            'beta_n': self.beta_n,
            'n_samples': self.n
        }

# Create another dummy Bandit class - where we will select the arms randomly
class RandomBandit:
    """
    Random arm selection bandit for contextual bandit problems.
    
    Selects arms uniformly at random, ignoring context.
    """
    
    def __init__(self, n_arms: int):
        """
        Initialize the random bandit.
        
        Args:
            n_arms: Number of arms
        """
        self.n_arms = n_arms
        self.t = 0  # Time step
        self.history = {
            'contexts': [],
            'arms': [],
            'rewards': [],
            'regrets': []
        }
    
    def select_arm(self, context: np.ndarray) -> int:
        """
        Select an arm uniformly at random.
        
        Args:
            context: Feature vector (dim,) - ignored in this model
            
        Returns:
            Selected arm index
        """
        return np.random.randint(self.n_arms)
    
    def update(self, context: np.ndarray, arm: int, reward: float) -> None:
        """
        Update the history with the selected arm and received reward.
        
        Args:
            context: Feature vector (dim,)
            arm: Selected arm index
            reward: Received reward
        """
        context = np.asarray(context).reshape(-1)
        
        # Record history
        self.history['contexts'].append(context)
        self.history['arms'].append(arm)
        self.history['rewards'].append(reward)
        self.t += 1
    
    def predict(self, context: np.ndarray, arm: int) -> Tuple[float, float]:
        """
        Dummy predictive distribution for a context-arm pair.
        
        Always returns zero mean and infinite variance.
        
        Args:
            context: Feature vector (dim,)
            arm: Arm index
            
        Returns:
            Tuple of (mean, variance)
        """
        return 0.0, float('inf')

class ContextualBandit:
    """
    Contextual bandit problem with Thompson Sampling.
    
    Each arm has a Bayesian linear model that gets updated based on rewards.
    The bandit uses Thompson Sampling to balance exploration and exploitation.
    """
    
    def __init__(self, n_arms: int, dim: int, lambda_0: float = 1.0,
                 alpha_0: float = 1.0, beta_0: float = 1.0):
        """
        Initialize the contextual bandit.
        
        Args:
            n_arms: Number of arms
            dim: Feature dimension
            lambda_0: Prior precision parameter
            alpha_0: Inverse-Gamma shape parameter
            beta_0: Inverse-Gamma rate parameter
        """
        self.n_arms = n_arms
        self.dim = dim
        
        # Initialize a Bayesian model for each arm
        self.models = [BayesianLinearModel(dim, lambda_0=lambda_0, 
                                           alpha_0=alpha_0, beta_0=beta_0)
                      for _ in range(n_arms)]
        
        self.t = 0  # Time step
        self.history = {
            'contexts': [],
            'arms': [],
            'rewards': [],
            'regrets': []
        }
    
    def select_arm(self, context: np.ndarray) -> int:
        """
        Select an arm using Thompson Sampling.
        
        For each arm, sample weights from posterior and compute expected reward.
        Select arm with highest expected reward.
        
        Args:
            context: Feature vector (dim,)
            
        Returns:
            Selected arm index
        """
        context = np.asarray(context).reshape(-1)
        
        # Sample weights from each arm's posterior
        expected_rewards = np.zeros(self.n_arms)
        for arm in range(self.n_arms):
            # Sample one set of weights per arm
            w_sample = self.models[arm].sample_weights(n_samples=1)[0]
            # Compute expected reward with sampled weights
            expected_rewards[arm] = np.dot(w_sample, context)
        
        # Select arm with highest expected reward
        return np.argmax(expected_rewards)
    
    def update(self, context: np.ndarray, arm: int, reward: float) -> None:
        """
        Update the model for the selected arm.
        
        Args:
            context: Feature vector (dim,)
            arm: Selected arm index
            reward: Received reward
        """
        context = np.asarray(context).reshape(-1)
        
        self.models[arm].update(context, reward)
        
        # Record history
        self.history['contexts'].append(context)
        self.history['arms'].append(arm)
        self.history['rewards'].append(reward)
        self.t += 1
    
    def predict(self, context: np.ndarray, arm: int) -> Tuple[float, float]:
        """
        Get predictive distribution for a context-arm pair.
        
        Args:
            context: Feature vector (dim,)
            arm: Arm index
            
        Returns:
            Tuple of (mean, variance)
        """
        return self.models[arm].predict_distribution(context)


class BanditSimulation:
    """
    Simulation environment for contextual bandits.
    
    Creates synthetic data with true weights and simulates the bandit learning process.
    """
    
    def __init__(self, n_arms: int, dim: int, true_weights: np.ndarray = None,
                 noise_std: float = 0.1, seed: int = None):
        """
        Initialize the simulation environment.
        
        Args:
            n_arms: Number of arms
            dim: Feature dimension
            true_weights: True weight vectors for each arm (n_arms, dim)
                         If None, generated randomly
            noise_std: Standard deviation of observation noise
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
        
        self.n_arms = n_arms
        self.dim = dim
        self.noise_std = noise_std
        
        # Generate or set true weights
        if true_weights is None:
            self.true_weights = np.random.randn(n_arms, dim)
        else:
            self.true_weights = np.asarray(true_weights)
            assert self.true_weights.shape == (n_arms, dim)
        
        self.t = 0
    
    def generate_context(self) -> np.ndarray:
        """
        Generate a random context vector.
        
        Returns:
            Context vector (dim,)
        """
        return np.random.randn(self.dim)
    
    def get_reward(self, context: np.ndarray, arm: int) -> float:
        """
        Get reward for a context-arm pair using the true model.
        
        reward = context^T * true_weights[arm] + noise
        
        Args:
            context: Feature vector (dim,)
            arm: Arm index
            
        Returns:
            Noisy reward value
        """
        context = np.asarray(context).reshape(-1)
        mean_reward = np.dot(context, self.true_weights[arm])
        noise = np.random.normal(0, self.noise_std)
        return mean_reward + noise
    
    def get_optimal_arm(self, context: np.ndarray) -> int:
        """
        Get the truly optimal arm for a context (no noise).
        
        Args:
            context: Feature vector (dim,)
            
        Returns:
            Optimal arm index
        """
        context = np.asarray(context).reshape(-1)
        expected_rewards = np.array([np.dot(context, self.true_weights[arm]) 
                                     for arm in range(self.n_arms)])
        return np.argmax(expected_rewards)
    
    def get_optimal_reward(self, context: np.ndarray) -> float:
        """
        Get the optimal (noiseless) reward for a context.
        
        Args:
            context: Feature vector (dim,)
            
        Returns:
            Optimal reward value
        """
        context = np.asarray(context).reshape(-1)
        optimal_arm = self.get_optimal_arm(context)
        return np.dot(context, self.true_weights[optimal_arm])


def run_bandit_experiment(n_rounds: int, n_arms: int = 3, dim: int = 5,
                         noise_std: float = 0.1, seed: int = 42) -> Tuple[ContextualBandit, BanditSimulation, Dict]:
    """
    Run a complete bandit learning experiment.
    
    Args:
        n_rounds: Number of rounds to simulate
        n_arms: Number of arms
        dim: Feature dimension
        noise_std: Standard deviation of observation noise
        seed: Random seed
        
    Returns:
        Tuple of (bandit, simulation, results)
    """
    np.random.seed(seed)
    
    # Create simulation environment
    # Generate the optimal reward, and the actual reward based on the bandit selected arm
    sim = BanditSimulation(n_arms, dim, noise_std=noise_std, seed=seed)
    
    # Create bandit
    # Maintain the bayesian linear models for each arm
    # Update posterior based on observed rewards
    bandit = ContextualBandit(n_arms, dim, lambda_0=1.0, alpha_0=1.0, beta_0=1.0)
    
    # Run experiment
    cumulative_regret = 0.0
    results = {
        'rewards': [],
        'regrets': [],
        'cumulative_regret': [],
        'selected_arms': [],
        'optimal_arms': [],
        'arm_counts': np.zeros(n_arms)
    }
    
    for t in range(n_rounds):
        # Generate context
        context = sim.generate_context()
        
        # Select arm using Thompson Sampling
        arm = bandit.select_arm(context)
        
        # Get reward
        reward = sim.get_reward(context, arm)
        
        # Get optimal reward for regret calculation
        optimal_arm = sim.get_optimal_arm(context)
        optimal_reward = sim.get_optimal_reward(context)
        
        # Calculate regret
        # regret = optimal_reward - np.dot(context, sim.true_weights[arm])
        regret = optimal_reward - reward
        cumulative_regret += regret
        
        # Update bandit
        bandit.update(context, arm, reward)
        
        # Record results
        results['rewards'].append(reward)
        results['regrets'].append(regret)
        results['cumulative_regret'].append(cumulative_regret)
        results['selected_arms'].append(arm)
        results['optimal_arms'].append(optimal_arm)
        results['arm_counts'][arm] += 1
        
        if (t + 1) % max(1, n_rounds // 10) == 0:
            print(f"Round {t+1}/{n_rounds} - Cumulative Regret: {cumulative_regret:.2f}")
    
    return bandit, sim, results


def plot_results(results: Dict, n_arms: int) -> None:
    """
    Plot the results of the bandit experiment.
    
    Args:
        results: Results dictionary from run_bandit_experiment
        n_arms: Number of arms
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Cumulative regret
    axes[0, 0].plot(results['cumulative_regret'], linewidth=2)
    axes[0, 0].set_xlabel('Time Step')
    axes[0, 0].set_ylabel('Cumulative Regret')
    axes[0, 0].set_title('Cumulative Regret Over Time')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Instantaneous regret
    axes[0, 1].plot(results['regrets'], alpha=0.6, linewidth=1)
    axes[0, 1].set_xlabel('Time Step')
    axes[0, 1].set_ylabel('Instantaneous Regret')
    axes[0, 1].set_title('Instantaneous Regret')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Rewards
    axes[1, 0].plot(results['rewards'], alpha=0.6, linewidth=1)
    axes[1, 0].set_xlabel('Time Step')
    axes[1, 0].set_ylabel('Reward')
    axes[1, 0].set_title('Rewards Over Time')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Arm selection counts
    arms = np.arange(n_arms)
    axes[1, 1].bar(arms, results['arm_counts'], alpha=0.7)
    axes[1, 1].set_xlabel('Arm')
    axes[1, 1].set_ylabel('Selection Count')
    axes[1, 1].set_title('Arm Selection Frequency')
    axes[1, 1].set_xticks(arms)
    
    plt.tight_layout()
    plt.savefig('bandit_results.png', dpi=150, bbox_inches='tight')
    print("Results saved to bandit_results.png")
    plt.show()


# if __name__ == "__main__":
#     print("=" * 70)
#     print("Bayesian Thompson Sampling for Linear Contextual Bandits")
#     print("=" * 70)
    
#     # Configuration
#     N_ROUNDS = 1000
#     N_ARMS = 3
#     DIM = 5
#     NOISE_STD = 0.1
#     SEED = 42
    
#     print(f"\nConfiguration:")
#     print(f"  Number of rounds: {N_ROUNDS}")
#     print(f"  Number of arms: {N_ARMS}")
#     print(f"  Feature dimension: {DIM}")
#     print(f"  Noise std dev: {NOISE_STD}")
#     print(f"  Random seed: {SEED}")
#     print()
    
#     # Run experiment
#     print("Running bandit experiment...")
#     bandit, sim, results = run_bandit_experiment(N_ROUNDS, N_ARMS, DIM, NOISE_STD, SEED)
    
#     # Print statistics
#     print("\n" + "=" * 70)
#     print("Results Summary")
#     print("=" * 70)
#     print(f"Final Cumulative Regret: {results['cumulative_regret'][-1]:.2f}")
#     print(f"Average Regret per Round: {results['cumulative_regret'][-1] / N_ROUNDS:.4f}")
#     print(f"\nArm Selection Frequency:")
#     for arm in range(N_ARMS):
#         count = results['arm_counts'][arm]
#         percentage = 100 * count / N_ROUNDS
#         print(f"  Arm {arm}: {count:4d} times ({percentage:5.1f}%)")
    
#     print(f"\nOptimal Arm Selection Rate: {np.mean(np.array(results['selected_arms']) == np.array(results['optimal_arms'])) * 100:.2f}%")
    
#     # Plot results
#     print("\nPlotting results...")
#     plot_results(results, N_ARMS)
    
#     print("\nExperiment completed successfully!")
