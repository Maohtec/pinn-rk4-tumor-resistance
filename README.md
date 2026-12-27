# Tumor Resistance During Treatment: PINN vs. RK4 and RK45

Comparison of a physics-informed neural network (PINN) with the classical fourth-order Runge–Kutta method (RK4) and SciPy's RK45 on a nonlinear two-population model of tumor resistance during continuous treatment.

> **Academic team project** — *Reto PINNs, Entrega final*, course **MA1002B – Modelación de sistemas mediante ecuaciones diferenciales**, Tecnológico de Monterrey, Campus Monterrey. Team 2 (*Equipo 2*), December 2026.

## Problem

The model is a Lotka–Volterra-type competition system, inspired by Strobl et al. (2021), describing two tumor cell populations during 365 days of continuous treatment: treatment-sensitive cells \(s(t)\) and treatment-resistant cells \(r(t)\), both expressed as fractions of the carrying capacity \(K\).

$$
\frac{ds}{dt} = -\tfrac{1}{2}\, r_S\, s\,(1 - s - r) - d_T\, s,
\qquad
\frac{dr}{dt} = r_R\, r\,(1 - s - r) - d_T\, r
$$

| Parameter | Value | Meaning |
|---|---|---|
| \(r_S\) | 0.027 day⁻¹ | growth rate, sensitive cells |
| \(r_R\) | 0.0216 day⁻¹ | growth rate, resistant cells |
| \(d_T\) | 0.0054 day⁻¹ | treatment-induced death rate |
| \(t\) | [0, 365] days | time horizon |
| \(s(0)\) | 0.495 | initial sensitive fraction |
| \(r(0)\) | 0.005 | initial resistant fraction (1 % of the initial cells) |

This is a computational case study of numerical methods, not a clinical prediction for individual patients.

## Methods

### PINN (PyTorch)
- **Input / output:** normalized time \(\tau = t/T\) with \(T = 365\) → two outputs \(a_s(\tau)\), \(a_r(\tau)\).
- **Architecture:** fully connected network, 3 hidden layers of 32 neurons, `tanh` activation (`1 → 32 → 32 → 32 → 2`).
- **Hard initial-condition constraint:** \(\hat s(\tau) = s_0 + \tau\, a_s(\tau)\), \(\hat r(\tau) = r_0 + \tau\, a_r(\tau)\).
- **Loss:** mean squared residuals of both ODEs (derivatives from automatic differentiation) at **200 collocation points**, with weight 100 on the resistant-population residual and weight 1000 on the initial-condition term: \(L = L_s + 100\,L_r + 1000\,L_{\text{initial}}\).
- **Training:** L-BFGS only (`lr=0.5`, `max_iter=1000`, `history_size=50`, `line_search_fn="strong_wolfe"`), fixed seed, double precision (`float64`).

### RK4 (implemented from scratch)
Classic fixed-step RK4 with \(h = 1\) day, repeated with \(h = 5\) days to study step-size sensitivity.

### RK45 (reference)
`scipy.integrate.solve_ivp` with `method="RK45"`, `rtol=1e-9`, `atol=1e-11`, evaluated on a daily grid (366 points).

## Results

Mean squared error (MSE) against the RK45 reference, nonlinear system (from the final Google Colab run stored in the notebook and reported in the PDF):

| Method | \(s(365)\) | \(r(365)\) | Global MSE vs. RK45 |
|---|---|---|---|
| PINN (Colab) | 0.00128 | 0.41041 | 8.88509 × 10⁻⁹ |
| RK4 (\(h = 1\) day) | 0.00127977 | 0.41052691 | 1.41488 × 10⁻²⁰ |
| RK45 (reference) | 0.00127977 | 0.41052691 | 0 (same solution) |

- PINN MSE by population: sensitive 1.48670 × 10⁻⁸, resistant 2.90319 × 10⁻⁹.
- RK4 step-size check on the common grid \(t = 0, 5, \dots, 365\): MSE 3.14894 × 10⁻¹⁵ for \(h = 5\) days vs. 1.58592 × 10⁻²⁰ for \(h = 1\) day, an increase of about 1.98556 × 10⁵ times.
- All three trajectories show the sensitive population decreasing and the resistant population increasing.

**Additional analysis (linearization).** The system was linearized around the resistant equilibrium \(E = (0, 0.75)\), whose Jacobian has eigenvalues −0.008775 and −0.0162 (locally stable). On the linearized system, the PINN vs. RK45 MSE was 1.41313 × 10⁻⁸ (sensitive) and 1.58454 × 10⁻⁸ (resistant) in the notebook output, and RK4 vs. RK45 gave a global MSE of 1.85220 × 10⁻²¹. The linearization only approximates the nonlinear model close to the equilibrium.

PINN results can vary slightly between environments because of the L-BFGS optimization.

## Repository structure

```
.
├── notebooks/
│   └── MA1002B_PINN_RK4_RK45_Final.ipynb   # full analysis (Spanish), with stored outputs
├── report/
│   └── MA1002B_Reporte_Final_RK4_RK45.pdf  # final report written in LaTeX (Spanish)
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
git clone https://github.com/Maohtec/pinn-rk4-tumor-resistance.git
cd pinn-rk4-tumor-resistance
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/MA1002B_PINN_RK4_RK45_Final.ipynb
```

The notebook can also be opened in Google Colab. Run all cells in order. It writes `resultados_pinn_rk45.csv` and the figures `linealizacion_equilibrio.png` and `comparacion_lineal_PINN_RK45.png` to the working directory.

## Tools

Python, PyTorch, NumPy, SciPy, Matplotlib, Jupyter / Google Colab, LaTeX.

## Authors

Team project by **Equipo 2**:

- Miguel Ángel Ortega Hernández
- Jurgi Solari Feria
- Emilio Coalla Toledo
- Saulo Santiago Pola Ríos

Course: MA1002B – Modelación de sistemas mediante ecuaciones diferenciales, Tecnológico de Monterrey, Campus Monterrey. Instructors: Saraí Lucía Romo Ávila and Yadira Isabel Silva Soto.

## References

1. Strobl, M. A. R., et al. (2021). Turnover modulates the need for a cost of resistance in adaptive therapy. *Cancer Research*, 81(4), 1135–1147.
2. Yin, A., et al. (2019). A review of mathematical models for tumor dynamics and treatment resistance evolution of solid tumors. *CPT: Pharmacometrics & Systems Pharmacology*, 8(10), 720–737.
3. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*, 378, 686–707.
4. SciPy documentation: [`scipy.integrate.solve_ivp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html).

## Note

Student ID numbers shown on the original cover pages were removed from the public copies of the notebook and the report.
