# Variational Inference (CAVI / ELBO) vs. Gibbs MCMC

A from-scratch Bayesian inference laboratory built with **Python**, **NumPy**, **SciPy**, **Pandas**, **Matplotlib**, and **Streamlit** implementing **Mean-Field Coordinate Ascent Variational Inference (CAVI)** maximizing the **ELBO** and comparing its speed, density recovery, and posterior variance directly against **Gibbs Sampling (MCMC)** on a Bayesian Gaussian Mixture Model.

🚀 **Live Demo:** [Try the Variational Inference vs. MCMC Lab Here](https://oscar-vi-elbo-vs-mcmc.streamlit.app/)

## Modular Bayesian Inference Architecture
```mermaid
flowchart LR
    A["Synthetic Multimodal Data<br/>Known Mixture Means (μ₁...μₖ)"] --> B["Mean-Field CAVI<br/>Coordinate Ascent • ELBO Tracking"]
    A --> C["Gibbs Sampling (MCMC)<br/>Burn-In • Label-Ordered Draws"]
    B & C --> D["Posterior Diagnostics<br/>Runtime Speedup • MAE • Variance Ratio"]
    D --> E["Interactive Visualization<br/>ELBO Curve & Fitted Mixture Densities"]
```

## Project Structure
* `src/gmm_cavi.py` — Generates multimodal 1D mixture datasets and implements **CAVI** from scratch, updating variational responsibilities ($\phi_{ik}$) and component parameters ($m_k, s_k^2$) while tracking the monotonic **ELBO** curve.
* `src/gmm_gibbs.py` — Implements a from-scratch **Gibbs Sampler (MCMC)** for the same conjugate Bayesian GMM with burn-in and order-sorting to mitigate label switching.
* `app.py` — Interactive Streamlit workstation with controls for component count ($K$), sample size ($N$), cluster separation, and MCMC iterations, visualizing ELBO ascent, recovered mixture densities, and component-wise posterior means and standard deviations.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Exact ELBO Computation:** Evaluates expected log-joint terms and variational entropies explicitly at every coordinate ascent step to verify monotonic convergence.
* **Variance Underestimation Analysis:** Quantifies the **CAVI / Gibbs posterior variance ratio** side by side so users can observe classic mean-field overconfidence as cluster separation narrows.
* **Runtime Benchmarking:** Measures wall-clock millisecond speedups of deterministic optimization (CAVI) over stochastic sampling (Gibbs MCMC).
<img width="922" height="388" alt="image" src="https://github.com/user-attachments/assets/4935f0de-1096-45a7-861e-368588179086" />

