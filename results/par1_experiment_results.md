# Part 1 Experiment

## Core Research Question & Hypotheses
Can a physics-informed Gaussian process (GP) improve fuel prediction accuracy and calibration, and how much of OpenAP's error comes from model error, mass assumptions, and measurement noise?

| ID | Hypothesis | Experiment(s) |
|---|---|---|
| **H1** | OpenAP has structured errors that a GP residual model can correct. | 3 |
| **H2** | The physics mean improves data efficiency and generalisation to unseen aircraft types. | 5, 6 |
| **H3** | Calibration improves with measurement-aware noise: $\sigma_i^2=\sigma_0^2+q^2/(12F_i^2)$. | 2, 3, 4 |
| **H4** | The GP can absorb errors caused by the assumed aircraft mass. | 7 |

**Shared setup:** A320-family aircraft; up to 2,500 flights (`sample_seed=42`); baseline load fraction $\phi=0.55$ interpolated between $\phi=0.30$ and $\phi=0.85$; quantisation floor $F_\text{floor}=20$ kg; 5-fold flight-grouped CV; SVGP with 500 inducing points and an ARD Matérn-3/2 kernel; 30 epochs, batch size 1,024, learning rate 0.05; training-target trimming at 6 MAD. `Data-GP` omits the OpenAP mean; `Phys-GP` uses it. `Constant` and `quant.` refer to the noise model.

---

## Experiment 1 — Data Extraction & Leak-Free Physics Baseline (§2)

### Aim
Build the A320-family dataset, inspect the legacy dynamic-mass estimate (`pred_dyn_kg`), and measure OpenAP error under different assumed load fractions.

### Method
Merge the fuel and flight tables, retain OpenAP-supported A320-family flights, clean and downsample trajectory data, and interpolate ACARS true airspeed (TAS). Use groundspeed when ACARS TAS coverage is below 80%. Integrate OpenAP fuel flow over valid trajectory intervals using light ($\phi=0.30$), high ($\phi=0.85$), and legacy dynamic-mass assumptions.

### Results
**Modelling dataset**

| Aircraft type | Intervals | Flights |
|---|---:|---:|
| A20N | 7,160 | 639 |
| A21N | 528 | 87 |
| A319 | 15 | 2 |
| A320 | 6,169 | 697 |
| A321 | 464 | 56 |
| **Total** | **14,336** | **1,481** |

A318 had no observations in the modelling set. A20N and A320 account for 93.0% of intervals.

| Flight phase | Intervals | Share |
|---|---:|---:|
| Cruise | 8,641 | 60.3% |
| Descent | 2,983 | 20.8% |
| Climb | 2,341 | 16.3% |
| Transition | 371 | 2.6% |

Intervals have a median duration of 5.01 min (IQR: 4.99–5.08 min; range: 0.19–59.98 min).

**OpenAP error by assumed load fraction**

| Mass assumption | Mean log ratio | Bias (kg/min) | RMSE (kg/min) |
|---|---:|---:|---:|
| $\phi=0.30$ | -0.072 | 0.510 | 14.763 |
| $\phi=0.40$ | -0.113 | -0.832 | 14.708 |
| $\phi=0.50$ | -0.152 | -2.174 | 14.810 |
| $\phi=0.55$ | -0.170 | -2.845 | 14.919 |
| $\phi=0.60$ | -0.189 | -3.516 | 15.066 |
| $\phi=0.70$ | -0.224 | -4.857 | 15.468 |
| $\phi=0.85$ | -0.275 | -6.870 | 16.322 |
| Legacy `dyn` | -0.191 | -3.826 | 15.128 |

The median implied load fraction for `dyn` is 0.62 (IQR: 0.56–0.66).

### Takeaway
- OpenAP over-predicts fuel in log-ratio terms across the tested mass assumptions. At the default $\phi=0.55$, the mean log ratio is -0.170 (about 18.5% high geometrically).
- The legacy `dyn` estimate performs worse than the fixed light-to-mid load assumptions. Its extreme implied load fractions occur where mass sensitivity is close to zero, particularly in idle descent.

---

## Experiment 2 — Fuel Measurement Quantisation Audit (§3)

### Aim
Check whether observed fuel values are quantised, identify the reporting grids, and see how consistently flights follow each convention.

### Method
Inspect 5-minute intervals (4.99–5.01 min). Classify flights with at least six intervals as 10 kg-grid or 10 lb-grid when at least 80% of values fall within 0.06 kg of the relevant grid. Also check for a 100 kg grid within kg-reported flights.

### Results
The 15 most common values account for 4,024 of 4,644 five-minute intervals (86.6%). Selected frequent values are shown below.

| Observed fuel (kg) | Count | Equivalent (lb) |
|---:|---:|---:|
| 200.0 | 1,619 | 440.9 |
| 90.7 | 695 | 200.0 |
| 100.0 | 604 | 220.5 |
| 45.4 | 359 | 100.1 |
| 300.0 | 188 | 661.4 |
| 400.0 | 86 | 881.8 |
| 136.1 | 81 | 300.0 |
| 73.9 | 74 | 162.9 |
| 82.1 | 64 | 181.0 |
| 163.0 | 51 | 359.4 |
| 500.0 | 47 | 1,102.3 |
| 181.4 | 43 | 399.9 |

**Reporting convention by flight**

| Reporting group | Flights | Intervals | Share of intervals |
|---|---:|---:|---:|
| Finer / unclassified | 318 | 4,249 | 32.4% |
| 10 kg grid | 489 | 5,156 | 39.3% |
| 10 lb grid | 323 | 3,709 | 28.3% |

Within kg-grid flights, 99% of intervals also fall on a 100 kg grid.

### Takeaway
- Fuel measurements are strongly quantised: the 15 most common values account for 86.6% of five-minute intervals.
- The main patterns are multiples of 100 kg and 100 lb (about 45.4 kg). This motivates the heteroscedastic quantisation-noise term in the GP.

---

## Experiment 3 — Main 2×2 Model Comparison & Noise Parameter Recovery (§4; H1 & H3)

### Aim
Separate the effect of the mean function (data-only GP or OpenAP-based Phys-GP) from the noise model (constant or quantisation-aware), and check whether the learned quantisation step matches the audit.

### Method
Model log fuel rate, either directly or as a residual relative to OpenAP. Inputs are altitude, speed, vertical speed, log interval duration, flight progress, ACARS TAS availability, and aircraft type. Compare the six baselines/models using 5-fold flight-grouped CV. Use 2,000 flight-clustered paired bootstrap resamples for NLPD differences.

### Results
**Point-prediction performance** (fuel rate in kg/min)

| Model | RMSE | MAE | Bias |
|---|---:|---:|---:|
| OpenAP (physics baseline) | 14.865 | 9.610 | -2.845 |
| OpenAP + global Gaussian residual correction | 14.703 | 8.957 | -0.235 |
| Data-GP (constant noise) | 12.951 | 7.476 | -0.411 |
| Data-GP (quantisation-aware noise) | 12.964 | 7.468 | -0.375 |
| Phys-GP (constant noise) | **12.777** | 7.396 | -0.447 |
| Phys-GP (quantisation-aware noise) | 12.799 | **7.387** | -0.331 |

**Probabilistic performance and calibration** (NLPD and CRPS are in log-rate space)

| Model | NLPD | CRPS | Cov. 50% | Cov. 90% | Cov. 95% | $z_\text{std}$ | 90% width |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenAP + global Gaussian residual correction | 0.577 | 0.233 | 0.601 | 0.900 | 0.942 | 1.000 | 1.417 |
| Data-GP (constant noise) | 0.459 | 0.205 | 0.630 | 0.904 | 0.948 | 0.984 | 1.279 |
| Data-GP (quantisation-aware noise) | **0.442** | 0.204 | 0.636 | 0.896 | 0.951 | 0.989 | 1.274 |
| Phys-GP (constant noise) | 0.457 | 0.204 | 0.622 | 0.886 | 0.939 | 1.033 | 1.215 |
| Phys-GP (quantisation-aware noise) | 0.443 | **0.202** | 0.626 | 0.873 | 0.939 | 1.043 | **1.212** |

*OpenAP alone has no predictive uncertainty, so probabilistic metrics are not defined.*

**Paired bootstrap: difference in NLPD (model a − model b)**

| Contrast | Difference | 95% CI |
|---|---:|---:|
| Physics effect, constant noise: Phys-GP vs Data-GP (constant noise) | -0.0021 | [-0.0076, 0.0036] |
| Quantisation effect, physics mean | -0.0134 | [-0.0232, -0.0036] |
| Quantisation effect, data-only mean | -0.0166 | [-0.0247, -0.0083] |
| Physics effect, quantisation-aware noise | 0.0010 | [-0.0056, 0.0080] |
| Phys-GP (quant.) vs Data-GP (constant noise) | -0.0155 | [-0.0287, -0.0022] |
| Phys-GP (quant.) vs OpenAP + global Gaussian | -0.1334 | [-0.1561, -0.1105] |

Negative differences favour model a.

**Learned noise parameters** (mean across folds)

| Model | $q$ (kg) | $\sigma_0$ |
|---|---:|---:|
| Data-GP (constant noise) | — | 0.383 |
| Data-GP (quantisation-aware noise) | 51.558 | 0.344 |
| Phys-GP (constant noise) | — | 0.365 |
| Phys-GP (quantisation-aware noise) | 53.071 | 0.323 |

### Takeaway
- The best overall probabilistic score comes from Data-GP with quantisation-aware noise (NLPD 0.442); Phys-GP with quantisation-aware noise is very close (0.443) and has lower RMSE than Data-GP.
- Quantisation-aware noise significantly improves NLPD for both mean functions. The physics mean itself does not produce a significant NLPD gain over Data-GP, although it gives a small RMSE improvement.
- The learned $q$ values (51.6–53.1 kg) are consistent with the mix of 100 kg, 100 lb, and finer reporting grids.

---

## Experiment 4 — Calibration by Regime (§5; H3)

### Aim
Check whether overall calibration hides differences across flight phase, aircraft type, altitude, speed, interval duration, and expected fuel.

### Method
Stratify out-of-fold predictions for Phys-GP with constant and quantisation-aware noise. Report NLPD and 90% coverage for bins with at least 30 observations.

### Results
| Regime | n | Phys-GP NLPD | Phys-GP Cov. 90% | Phys-GP + quant NLPD | Phys-GP + quant Cov. 90% |
|---|---:|---:|---:|---:|---:|
| Climb | 2,341 | 0.408 | 0.925 | 0.405 | 0.915 |
| Cruise | 8,641 | 0.376 | 0.892 | 0.368 | 0.850 |
| Descent | 2,983 | 0.694 | 0.841 | 0.660 | 0.907 |
| Transition | 371 | 0.727 | 0.863 | 0.689 | 0.898 |
| A20N | 7,160 | 0.557 | 0.840 | 0.553 | 0.837 |
| A21N | 528 | 0.542 | 0.917 | 0.558 | 0.886 |
| A320 | 6,169 | 0.324 | 0.931 | 0.294 | 0.909 |
| A321 | 464 | 0.582 | 0.948 | 0.607 | 0.948 |
| Altitude Q1 | 3,584 | 0.678 | 0.852 | 0.654 | 0.898 |
| Altitude Q2 | 3,584 | 0.336 | 0.931 | 0.319 | 0.933 |
| Altitude Q3 | 3,584 | 0.330 | 0.910 | 0.315 | 0.881 |
| Altitude Q4 | 3,584 | 0.483 | 0.850 | 0.485 | 0.782 |
| Speed Q1 | 3,584 | 0.720 | 0.843 | 0.710 | 0.880 |
| Speed Q2 | 3,584 | 0.441 | 0.914 | 0.442 | 0.865 |
| Speed Q3 | 3,594 | 0.317 | 0.927 | 0.286 | 0.901 |
| Speed Q4 | 3,574 | 0.349 | 0.859 | 0.335 | 0.848 |
| Duration Q1 | 3,586 | 0.635 | 0.845 | 0.596 | 0.891 |
| Duration Q2 | 3,587 | 0.324 | 0.908 | 0.307 | 0.861 |
| Duration Q3 | 3,579 | 0.393 | 0.871 | 0.381 | 0.837 |
| Duration Q4 | 3,584 | 0.475 | 0.919 | 0.488 | 0.904 |
| Expected fuel Q1 | 3,584 | 0.720 | 0.817 | 0.686 | 0.870 |
| Expected fuel Q2 | 3,584 | 0.494 | 0.828 | 0.506 | 0.793 |
| Expected fuel Q3 | 3,584 | 0.212 | 0.944 | 0.176 | 0.892 |
| Expected fuel Q4 | 3,584 | 0.401 | 0.954 | 0.405 | 0.938 |

### Takeaway
- Quantisation-aware noise improves calibration most in low-fuel, short-duration, descent, and transition regimes. For example, 90% coverage in expected-fuel Q1 rises from 0.817 to 0.870.
- A single global $\sigma_0$ remains a compromise: quantisation-aware noise under-covers in high-altitude and cruise bins, and performance varies by aircraft type. Per-type or regime-dependent noise is a natural next step.

---

## Experiment 5 — Data Efficiency / Learning Curves (§6; H2)

### Aim
Test whether the OpenAP mean helps when training data are limited and identify when the data-only GP catches up.

### Method
Subsample training flights at 2%, 5%, 10%, 25%, and 50% within each CV fold. Reuse Experiment 3 for the 100% result. Compare OpenAP + global Gaussian and the three GP variants shown below.

### Results
**NLPD**

| Training fraction | Data-GP (constant noise) | OpenAP + global Gaussian | Phys-GP (constant) | Phys-GP (quant.) |
|---:|---:|---:|---:|---:|
| 2% | 0.700 | 0.630 | 0.657 | **0.580** |
| 5% | 0.581 | 0.583 | 0.566 | **0.507** |
| 10% | 0.518 | 0.578 | 0.500 | **0.485** |
| 25% | 0.484 | 0.578 | 0.480 | **0.471** |
| 50% | 0.465 | 0.578 | 0.464 | **0.452** |
| 100% | 0.459 | 0.577 | 0.457 | **0.443** |

**RMSE (kg/min)**

| Training fraction | Data-GP (constant noise) | OpenAP + global Gaussian | Phys-GP (constant) | Phys-GP (quant.) |
|---:|---:|---:|---:|---:|
| 2% | 16.872 | 15.080 | 14.725 | **14.570** |
| 5% | 14.688 | 14.737 | **13.712** | 13.793 |
| 10% | 14.219 | 14.767 | **13.518** | 13.691 |
| 25% | 13.612 | 14.719 | **13.249** | 13.340 |
| 50% | 13.054 | 14.707 | 12.843 | 12.853 |
| 100% | 12.951 | 14.703 | **12.777** | 12.799 |

### Takeaway
- With only 2% of training flights (about 24 flights), Phys-GP outperforms Data-GP; the quantisation-aware version gives the best NLPD.
- The NLPD gap between the constant-noise Data-GP and Phys-GP narrows as more data are added. The physics mean is most useful in the low-data setting.

---

## Experiment 6 — Extrapolation to Unseen Aircraft Types (§7; H2)

### Aim
Test generalisation to an aircraft type that is absent from training.

### Method
Run five-fold CV grouped by aircraft type. Unseen types use all-zero centred one-hot inputs. Report results for held-out types with at least 100 observations.

### Results
**NLPD**

| Held-out type | Data-GP (constant noise) | OpenAP + global Gaussian | Phys-GP (constant) | Phys-GP (quant.) |
|---|---:|---:|---:|---:|
| A20N | 3.758 | 0.812 | 1.128 | 1.017 |
| A21N | 0.800 | **0.722** | 0.747 | 0.807 |
| A320 | 0.696 | 0.511 | 0.437 | **0.423** |
| A321 | 0.945 | **0.604** | 0.682 | 0.731 |

**RMSE (kg/min)**

| Held-out type | Data-GP (constant noise) | OpenAP + global Gaussian | Phys-GP (constant) | Phys-GP (quant.) |
|---|---:|---:|---:|---:|
| A20N | 24.51 | 11.78 | **11.60** | 11.70 |
| A21N | 18.28 | **13.81** | 14.07 | 14.18 |
| A320 | 22.08 | 17.90 | 18.04 | 18.23 |
| A321 | 28.94 | 25.03 | **24.25** | 24.58 |

### Takeaway
- The OpenAP mean prevents the large RMSE increase seen with the data-only GP on held-out types. For A20N, RMSE falls from 24.51 to about 11.6–11.7 kg/min.
- OpenAP + global Gaussian has the best NLPD for three of the four held-out types. The GP variants are best only for A320, so the physics mean improves point-prediction robustness more consistently than uncertainty quality.

---

## Experiment 7 — Mass Sensitivity (§8a; H4)

### Aim
Measure how the assumed baseline mass affects raw OpenAP error and the Phys-GP with quantisation-aware noise.

### Method
Repeat five-fold flight-grouped CV for $\phi \in \{0.30, 0.55, 0.85, \text{dyn}\}$. Compare OpenAP bias and RMSE with GP RMSE, NLPD, and 90% coverage.

### Results
| Mass assumption | OpenAP bias (kg/min) | OpenAP RMSE | GP RMSE | GP NLPD | GP Cov. 90% |
|---|---:|---:|---:|---:|---:|
| $\phi=0.30$ | 0.510 | 14.704 | 12.806 | 0.442 | 0.875 |
| $\phi=0.55$ | -2.845 | 14.865 | 12.799 | 0.443 | 0.873 |
| $\phi=0.85$ | -6.870 | 16.284 | 12.776 | 0.445 | 0.876 |
| Legacy `dyn` | -3.826 | 15.082 | 12.765 | 0.442 | 0.874 |

### Takeaway
Changing $\phi$ from 0.30 to 0.85 shifts OpenAP bias by 7.38 kg/min and increases RMSE by 10.7%. GP performance remains almost unchanged across these tested assumptions, suggesting it absorbs much of the baseline mass-related offset.

---

## Experiment 8 — Input Ablation (§8b)

### Aim
Measure the contribution of each input feature to Phys-GP with quantisation-aware noise.

### Method
Remove one feature at a time and repeat five-fold flight-grouped CV. Compute paired flight-level bootstrap 95% confidence intervals for the increase in NLPD. Positive values indicate that the removed feature was useful.

### Results
| Removed feature | Increase in NLPD | 95% CI |
|---|---:|---:|
| `aircraft_type` | **0.0484** | [0.0378, 0.0589] |
| `vs_fpm` | 0.0173 | [0.0135, 0.0209] |
| `used_acars_tas` | 0.0105 | [0.0064, 0.0150] |
| `log_dt` | 0.0101 | [0.0054, 0.0146] |
| `alt_ft` | 0.0060 | [0.0034, 0.0086] |
| `speed_kts` | 0.0039 | [-0.0000, 0.0082] |
| `tau` | 0.0023 | [-0.0004, 0.0050] |

### Takeaway
- Aircraft type has the largest contribution, followed by vertical speed, ACARS TAS availability, and interval duration.
- The confidence intervals for speed and flight progress include zero, so their contributions are less clear in this experiment.

---

## Summary of Conclusions

| Hypothesis | Verdict | Takeaway |
|---|---|---|
| **H1** | **Supported** | Phys-GP with quantisation-aware noise improves on OpenAP + global Gaussian: NLPD decreases by 0.1334, RMSE by 12.9%, and MAE by 17.5%. |
| **H2** | **Partially supported** | The physics mean helps most with limited data and improves held-out-type RMSE, but OpenAP + global Gaussian has better NLPD for three of four held-out types. |
| **H3** | **Partially supported** | Quantisation-aware noise improves NLPD and low-fuel/descent calibration. One global $\sigma_0$ does not calibrate every aircraft and cruise regime equally well. |
| **H4** | **Supported** | GP performance is stable across the tested mass assumptions, while OpenAP bias changes substantially. |
