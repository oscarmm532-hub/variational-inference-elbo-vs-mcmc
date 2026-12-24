import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from gmm_cavi import generate_gmm_data, run_cavi_gmm
from gmm_gibbs import run_gibbs_gmm

st.set_page_config(
    page_title="Variational Inference (ELBO) vs MCMC",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Variational Inference (CAVI / ELBO) vs. Gibbs MCMC")
st.markdown(
    "From-scratch **Mean-Field Coordinate Ascent Variational Inference (CAVI)** maximizing the"
    " **ELBO** compared side by side against **Gibbs Sampling (MCMC)** on a Bayesian Gaussian Mixture Model."
)

with st.sidebar:
  st.header("Bayesian GMM Controls")
  k = st.slider("Mixture Components (K)", 2, 5, 3, 1)
  n_samples = st.slider("Observed Data Points (N)", 120, 600, 320, 40)
  separation = st.slider("Cluster Mean Separation", 1.8, 5.0, 3.0, 0.2)
  mcmc_steps = st.slider("Gibbs MCMC Iterations", 200, 900, 450, 50)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

x, true_means, _ = generate_gmm_data(k=k, n_samples=n_samples, separation=separation, obs_std=1.0, seed=int(seed))
cavi_res = run_cavi_gmm(x, k=k, obs_std=1.0, max_iter=60, seed=int(seed))
gibbs_res = run_gibbs_gmm(x, k=k, obs_std=1.0, n_steps=mcmc_steps, burn_in=int(0.25 * mcmc_steps), seed=int(seed))

cavi_err = float(np.mean(np.abs(cavi_res["means"] - true_means)))
gibbs_err = float(np.mean(np.abs(gibbs_res["means"] - true_means)))
speedup = gibbs_res["runtime_ms"] / max(cavi_res["runtime_ms"], 1e-3)
var_ratio = float(np.mean(cavi_res["vars"] / np.maximum(gibbs_res["vars"], 1e-8)))

m1, m2, m3, m4 = st.columns(4)
m1.metric("CAVI Runtime", f"{cavi_res['runtime_ms']:.2f} ms", delta=f"{speedup:.1f}x faster vs Gibbs")
m2.metric("Gibbs Runtime", f"{gibbs_res['runtime_ms']:.2f} ms")
m3.metric("Mean MAE (CAVI / Gibbs)", f"{cavi_err:.3f} / {gibbs_err:.3f}")
m4.metric("CAVI / Gibbs Variance Ratio", f"{var_ratio:.2f}")

col_elbo, col_fit = st.columns([1.0, 1.2])

with col_elbo:
  st.subheader("1. ELBO Convergence (CAVI)")
  fig1, ax1 = plt.subplots(figsize=(6.0, 4.2), dpi=120)
  iters = np.arange(1, len(cavi_res["elbo_history"]) + 1)
  ax1.plot(iters, cavi_res["elbo_history"], marker="o", markersize=4, linewidth=2.2, color="#2563eb", label="ELBO")
  ax1.set_xlabel("CAVI Iteration")
  ax1.set_ylabel("ELBO Value (nats)")
  ax1.set_title(f"Monotonic ELBO Ascent ({cavi_res['iters']} iters)", fontsize=10.1, fontweight="bold")
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.legend(fontsize=8.0, loc="lower right")
  fig1.subplots_adjust(left=0.14, right=0.97, top=0.90, bottom=0.14)
  st.pyplot(fig1)
  plt.close(fig1)

with col_fit:
  st.subheader("2. Data Histogram & Inferred Mixture Density")
  fig2, ax2 = plt.subplots(figsize=(6.6, 4.2), dpi=120)
  ax2.hist(x, bins=32, density=True, color="#cbd5e1", edgecolor="#64748b", alpha=0.65, label="Observed Data")
  xg = np.linspace(np.min(x) - 1.5, np.max(x) + 1.5, 400)
  cavi_pdf = np.zeros_like(xg)
  gibbs_pdf = np.zeros_like(xg)
  for j in range(k):
    cavi_pdf += cavi_res["weights"][j] * norm.pdf(xg, cavi_res["means"][j], 1.0)
    gibbs_pdf += (1.0 / k) * norm.pdf(xg, gibbs_res["means"][j], 1.0)

  ax2.plot(xg, cavi_pdf, color="#2563eb", linewidth=2.3, label="CAVI Mixture Fit")
  ax2.plot(xg, gibbs_pdf, color="#dc2626", linewidth=2.0, linestyle="--", label="Gibbs MCMC Fit")
  ax2.set_xlabel("x")
  ax2.set_ylabel("Density")
  ax2.set_title("Recovered GMM Density (CAVI vs. Gibbs)", fontsize=10.1, fontweight="bold")
  ax2.legend(fontsize=8.0, loc="upper right")
  ax2.grid(True, linestyle="--", alpha=0.35)
  fig2.subplots_adjust(left=0.12, right=0.97, top=0.90, bottom=0.14)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Posterior Comparison per Component Mean (μₖ)")
rows = []
for j in range(k):
  rows.append({
      "Component": f"μ{j + 1}",
      "True Mean": round(float(true_means[j]), 3),
      "CAVI Mean": round(float(cavi_res["means"][j]), 3),
      "Gibbs Mean": round(float(gibbs_res["means"][j]), 3),
      "CAVI Std": round(float(cavi_res["stds"][j]), 4),
      "Gibbs Std": round(float(gibbs_res["stds"][j]), 4),
  })
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
