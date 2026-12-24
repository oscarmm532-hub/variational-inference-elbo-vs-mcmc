import time
import numpy as np


def generate_gmm_data(
    k: int = 3,
    n_samples: int = 360,
    separation: float = 3.2,
    obs_std: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Genera una mezcla Gaussiana 1D con medias separadas uniformemente."""
  rng = np.random.default_rng(seed)
  true_means = np.linspace(-0.5 * separation * (k - 1), 0.5 * separation * (k - 1), k)
  true_z = rng.integers(0, k, size=n_samples)
  x = true_means[true_z] + rng.normal(0.0, obs_std, size=n_samples)
  return x, true_means, true_z


def compute_elbo(
    x: np.ndarray,
    phi: np.ndarray,
    m: np.ndarray,
    s2: np.ndarray,
    prior_var: float,
    obs_var: float,
) -> float:
  """Calcula el Evidence Lower Bound (ELBO) para el GMM Bayesiano Mean-Field."""
  k = len(m)
  # E[log p(mu)]
  e_log_p_mu = -0.5 * np.sum(np.log(2.0 * np.pi * prior_var) + (m**2 + s2) / prior_var)
  # E[log p(z)] (prior uniforme 1/K)
  e_log_p_z = -len(x) * np.log(k)
  # E[log p(x | z, mu)]
  x_col = x[:, None]
  expected_sq = (x_col - m[None, :]) ** 2 + s2[None, :]
  e_log_p_x = -0.5 * np.sum(phi * (np.log(2.0 * np.pi * obs_var) + expected_sq / obs_var))
  # -E[log q(mu)] (entropía diferencial de Gaussianas)
  h_q_mu = 0.5 * np.sum(np.log(2.0 * np.pi * np.e * np.maximum(s2, 1e-12)))
  # -E[log q(z)] (entropía de categóricas)
  phi_safe = np.maximum(phi, 1e-12)
  h_q_z = -np.sum(phi * np.log(phi_safe))
  return float(e_log_p_mu + e_log_p_z + e_log_p_x + h_q_mu + h_q_z)


def run_cavi_gmm(
    x: np.ndarray,
    k: int = 3,
    prior_var: float = 9.0,
    obs_std: float = 1.0,
    max_iter: int = 60,
    tol: float = 1e-4,
    seed: int = 42,
) -> dict:
  """Implementa Coordinate Ascent Variational Inference (CAVI) desde cero."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed + 10)
  obs_var = obs_std**2

  # Inicialización simétrica con pequeña perturbación
  m = np.linspace(np.percentile(x, 15), np.percentile(x, 85), k) + rng.normal(0.0, 0.25, size=k)
  s2 = np.full(k, 1.0, dtype=float)
  phi = np.full((len(x), k), 1.0 / k, dtype=float)
  elbo_history = []

  for _ in range(max_iter):
    # 1. Actualizar responsabilidades phi_ik
    log_phi = (x[:, None] * m[None, :] - 0.5 * (m[None, :] ** 2 + s2[None, :])) / obs_var
    log_phi -= np.max(log_phi, axis=1, keepdims=True)
    phi = np.exp(log_phi)
    phi /= np.sum(phi, axis=1, keepdims=True)

    # 2. Actualizar parámetros variacionales de cada media mu_k ~ N(m_k, s2_k)
    n_k = np.sum(phi, axis=0)
    s2 = 1.0 / (1.0 / prior_var + n_k / obs_var)
    m = s2 * (np.sum(phi * x[:, None], axis=0) / obs_var)

    elbo = compute_elbo(x, phi, m, s2, prior_var=prior_var, obs_var=obs_var)
    elbo_history.append(elbo)
    if len(elbo_history) > 1 and abs(elbo_history[-1] - elbo_history[-2]) < tol:
      break

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  order = np.argsort(m)
  return {
      "means": m[order],
      "vars": s2[order],
      "stds": np.sqrt(s2[order]),
      "phi": phi[:, order],
      "weights": np.mean(phi[:, order], axis=0),
      "elbo_history": np.array(elbo_history, dtype=float),
      "iters": len(elbo_history),
      "runtime_ms": float(elapsed_ms),
  }
