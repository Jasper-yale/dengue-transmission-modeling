
# Mathematical Modeling of Dengue Fever Transmission

### A Vector-Borne Disease Modeling Approach with Data-Informed Parameter Estimation

Undergraduate Mathematics Research | Wenzhou-Kean University

## 1. Project Overview

This research investigates dengue fever transmission through a demographic SEIR–SEI compartmental model integrating human–mosquito transmission dynamics and constant vector-control mechanisms.

The project combines mathematical modeling, differential equations, matrix analysis, data-informed parameter estimation, and numerical simulations to investigate disease transmission and evaluate mosquito-control strategies.

The numerical application focuses on Kupang City, Indonesia, using published epidemiological information.

## 2. Mathematical Framework

The model consists of seven compartments:

**Human Population (SEIR)**
- Susceptible (S_h)
- Exposed (E_h)
- Infectious (I_h)
- Recovered (R_h)

**Mosquito Population (SEI)**
- Susceptible (S_v)
- Exposed (E_v)
- Infectious (I_v)

Two constant vector-control mechanisms are incorporated:

- Larval control: reduces mosquito recruitment.
- Adult mosquito control: increases mosquito mortality.

## 3. Research Methodology

- Formulation of a nonlinear system of ordinary differential equations (ODEs).
- Derivation of basic and controlled reproduction numbers using the Next-Generation Matrix method.
- Analytical derivation of disease-free and endemic equilibria.
- Local and global stability analysis of the disease-free equilibrium.
- Jacobian-based local stability analysis of the endemic equilibrium.
- Estimation of effective transmission coefficients using a published early epidemic growth rate.
- Numerical simulations of dengue transmission dynamics.
- Robustness analysis of epidemiological parameters and mosquito-to-human population ratios.
- Evaluation of individual and combined vector-control strategies.

## 4. Key Research Findings

| Research Indicator | Estimated Result |
| --- | --- |
| Basic reproduction number (R₀) | 1.63 |
| Effective transmission coefficient | 3.37 month⁻¹ |
| Larval control threshold | u_L > 0.62 |
| Adult mosquito control threshold | u_A > 0.79 month⁻¹ |

The mathematical analysis establishes local and global asymptotic stability of the disease-free equilibrium under the stated conditions when the controlled reproduction number is below one.

The numerical results illustrate how vector-control interventions can reduce transmission potential under the model assumptions.

## 5. Technical Skills and Research Methods

- Python
- Mathematical and Statistical Modeling
- Ordinary Differential Equations
- Numerical Simulation
- Matrix and Eigenvalue Analysis
- Epidemiological Parameter Estimation
- Stability and Robustness Analysis
- Scientific Data Visualization
- LaTeX

## 6. Research Applications

This project demonstrates the application of mathematical and computational methods to:

- Biostatistics
- Mathematical Epidemiology
- Public Health Analytics
- Infectious Disease Modeling
- Vector-Control Evaluation

## 7. Research Limitations

The model uses published epidemiological estimates and literature-based biological parameters rather than direct calibration to observed case counts.

The numerical results represent scenario-based simulations and should not be interpreted as validated forecasts of reported dengue cases.

## 8. Author

Undergraduate Mathematics Research

Wenzhou-Kean University

Mathematical Sciences — Data Analytics Option

2026
