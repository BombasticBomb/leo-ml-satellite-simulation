# Autonomous LEO Satellite Collision Avoidance on Edge Hardware

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Simulation](https://img.shields.io/badge/Simulation-SatKit%20%7C%20Gymnasium-orange.svg)]()
[![RL](https://img.shields.io/badge/RL-PPO%20(Stable--Baselines3%20%2F%20PyTorch)-green.svg)](https://stable-baselines3.readthedocs.io/)
[![Target](https://img.shields.io/badge/Target-ESP32--S3%20(INT8)-red.svg)](https://www.espressif.com/en/products/socs/esp32-s3)

An onboard autonomous space debris avoidance system for Low Earth Orbit (LEO) CubeSats[cite: 10]. This project trains a lightweight **Graph Attention Network (GAT)** via **Proximal Policy Optimization (PPO)** using a custom GPU-accelerated PyTorch numerical integrator and **SatKit**, quantizing the policy down to **INT8 (~9.7 KB)** to run natively on a 240 MHz **ESP32-S3** microcontroller[cite: 10].

---

## Key Features

- **Custom GPU-Accelerated Propagator:** Combines `SatKit` for SGP4 propagation and baseline validation with a custom CUDA-PyTorch numerical integrator (RK4) capable of parallelizing thousands of debris trajectories.
- **VRAM-Optimized Atmosphere Lookup:** Uses a pre-generated VRAM lookup table sampled via `pymsis` across 5 km altitude bands and 24-hour daily cycles, applying log-linear interpolation at runtime.
- **3-Stage Hoots Filtering & 5-Stage Pipeline:** Efficiently narrows down ~31,000 cataloged debris objects using perigee/apogee sieves, orbital path intersections, and temporal windowing[cite: 10].
- **Ego-Centric Graph Attention Policy:** Uses a 1-layer, 2-head GAT tracking the **15 nearest debris threats** in the spacecraft's Local Vertical, Local Horizontal (LVLH) frame[cite: 10].
- **Realistic 6U CubeSat & Dawn B1 Propulsion:** Models dynamic mass depletion via the Tsiolkovsky equation, sensor noise, and a hybrid action space (discrete axis selection + continuous $\Delta v$)[cite: 10].
- **Ultra-Low Edge Footprint:** Compiles to **9,907 parameters (~9.7 KB in INT8 / ~39.0 KB in FP32)** via `ESP-DL`, leaving >510 KB of SRAM free on the ESP32-S3[cite: 10].

---

## 5-Stage Debris Data & Coordinate Pipeline

1. **Catalog Ingestion & SGP4 Init:** Ingests parquet/CSV TLE datasets (2025 epoch) and performs initial SGP4 propagation via `SatKit`[cite: 10].
2. **3-Stage Hoots Geometric Filtering:** Eliminates non-interacting orbital planes using Apogee-Perigee checks, 10 km path intersection bands, and temporal filtering[cite: 10].
3. **GPU-Accelerated Numerical Propagation (RK4):** Propagates surviving debris via custom CUDA-PyTorch integrators modeling 2-body gravity, $J_2$ oblateness, atmospheric drag (`pymsis` VRAM lookup), and Solar Radiation Pressure (SRP)[cite: 10].
4. **Coordinate Transformations (TEME $\rightarrow$ J2000 $\rightarrow$ ITRF $\rightarrow$ Geodetic $\rightarrow$ LVLH):** Converts SGP4 TEME vectors through J2000 ECI and ITRF frames, extracts geodetic coordinates for atmospheric density, and projects relative states into ego-centric **LVLH** (Radial, Along-Track, Cross-Track) incorporating Coriolis transport corrections[cite: 10].
5. **Sensor Noise & Top-15 Selection:** Adds Gaussian noise simulating LiDAR/sonar tolerances within a 150 km radius, sorting and formatting the **15 closest debris objects** into a `[Batch, 15, 8]` observation tensor[cite: 10].

---

## Spacecraft & Propulsion Model

- **Satellite Bus:** 6U CubeSat initialized in a 550 km near-circular LEO orbit ($53^\circ$ inclination)[cite: 10].
- **Mass Breakdown:** **11.0 kg wet mass**, **9.7 kg dry mass**, and **1.3 kg propellant** stored in a 2U CubeDrive tank[cite: 10].
- **Thruster System:** **Dawn Aerospace B1** dual-mode propulsion[cite: 10]:
  - *Thruster 0 (High-Efficiency):* $I_{\text{sp}} = 285\text{ s}$ (~0.36 g/N·s) for nominal trajectory management[cite: 10].
  - *Thruster 1 (Emergency High-Impulse):* ~4.5$\times$ fuel rate (~161.1 g/s) for rapid collision avoidance[cite: 10].
- **$\Delta v$ Budget & Mass Updates:** Rated for $2,200\text{ N}\cdot\text{s}$ total impulse, yielding **~213 m/s** operational $\Delta v$ (351.5 m/s theoretical). Mass is dynamically decremented in simulation after every burn using the rearranged Tsiolkovsky equation[cite: 10].

---

## Neural Network & Edge Footprint

### Architecture Overview
- **Inputs:** `[Batch, 15, 8]` debris tensor (x, y, z, $v_x$, $v_y$, $v_z$, velocity magnitude, time-to-nearest approach) + `[Batch, 5]` host telemetry ($\Delta v$, velocity, current mass, relative path position, relative path distance)[cite: 10].
- **Pipeline:** Debris Embedding (`8→32`) $\rightarrow$ 1-Layer, 2-Head GAT (`32`) $\rightarrow$ FFN (`32→64→32`) $\rightarrow$ Policy Head (`37→74` hidden layer) split into a discrete action branch (`74→4`: No-Op, Radial, Cross-Track, Along-Track) and a continuous $\Delta v$ regression node (`74→1`)[cite: 10].

### Model Footprint (PPO + INT8 Quantization)
| Layer / Block | Parameters | INT8 Size |
| :--- | :---: | :---: |
| **Debris Embedding Layer** | 288 | 288 B[cite: 10] |
| **Graph Attention (GAT) Layer** | 2,112 | 2,112 B[cite: 10] |
| **Feed-Forward Network (FFN)** | 4,192 | 4,192 B[cite: 10] |
| **Graph Normalization** | 128 | 128 B[cite: 10] |
| **Policy Head Total** | 3,187 | 3,187 B[cite: 10] |
| **Total Footprint** | **9,907** | **~9.7 KB (INT8)** / **~39.0 KB (FP32)**[cite: 10] |

*Leaves **>510 KB of free SRAM** on the ESP32-S3[cite: 10].*

---

## Curriculum Learning & Reward Function

### Curriculum Training Phases
- **Phase 1:** Focuses on collision avoidance across ~5,000 filtered scenarios in a 72-hour window (30-second step size) with high close-encounter penalties and low fuel penalties[cite: 10].
- **Phases 2–4:** Gradually scale up fuel penalties and introduce coasting periods (hours with no collisions) and trajectory deviation penalties to ensure fuel-optimal return paths[cite: 10].

### Reward Function
The agent optimizes a shaped reward balancing continuous survival, quadratic fuel burn penalties, exponential close-encounter penalties, and a hard safety boundary[cite: 10]:

$$R_t = r_{\text{alive}} - \text{Fuel Penalty} - \text{Exponential Proximity Penalty} - \text{Death Penalty} + \text{Reward}$$

- **Asymptotic 1 km Boundary:** An infinite penalty wall is enforced at the 1 km mark to account for real-world LiDAR sensor tolerances[cite: 10].
- **Terminal Bonus (`+1000` to `+2000`):** Awarded upon successfully navigating around a conjunction hazard[cite: 10].
