import time
import numpy as np


def run_gibbs_gmm(
    x: np.ndarray,
    k: int = 3,
    prior_var: float = 9.0,
    obs_std: float = 1.0,
    n_steps: int = 400,
    burn_in: int = 120,
    seed: int = 42,
) -> dict:
  """Muestreador de Gibbs (MCMC) desde cero para el mismo GMM Bayesiano."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed + 20)
  obs_var = obs_std**2
  n = len(x)

  mu = np.linspace(np.percentile(x, 15), np.percentile(x, 85), k) + rng.normal(0.0, 0.25, size=k)
  samples = []
  z = np.zeros(n, dtype=int)

  for step in range(n_steps):
    # 1. Muestrear asignaciones z_i | x_i, mu
    log_p = -0.5 * ((x[:, None] - mu[None, :]) ** 2) / obs_var
    log_p -= np.max(log_p, axis=1, keepdims=True)
    probs = np.exp(log_p)
    probs /= np.sum(probs, axis=1, keepdims=True)
    cdf = np.cumsum(probs, axis=1)
    u = rng.random(size=(n, 1))
    z = np.sum(u > cdf, axis=1)
    z = np.clip(z, 0, k - 1)

    # 2. Muestrear medias mu_k | x, z
    for j in range(k):
      mask = z == j
      n_j = int(np.sum(mask))
      post_var = 1.0 / (1.0 / prior_var + n_j / obs_var)
      sum_x = float(np.sum(x[mask])) if n_j > 0 else 0.0
      post_mean = post_var * (sum_x / obs_var)
      mu[j] = rng.normal(post_mean, np.sqrt(post_var))

    if step >= burn_in:
      # Ordenar para evitar label switching al promediar posteriores
      samples.append(np.sort(mu.copy()))

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  samples_arr = np.array(samples, dtype=float)
  return {
      "samples": samples_arr,
      "means": np.mean(samples_arr, axis=0),
      "vars": np.var(samples_arr, axis=0),
      "stds": np.std(samples_arr, axis=0),
      "runtime_ms": float(elapsed_ms),
  }
