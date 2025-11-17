# 🦠 Epidemic Spread Simulation on 2D & 3D Lattices

*A computational modelling project exploring immunisation strategies, clustering effects, and percolation-like disease behaviour.*

This project simulates the spread of an infectious disease on **2D and 3D lattice networks**, analysing how different **immunisation strategies**, **transmission probabilities**, and **dimensionalities** affect outbreak size and variability.

It was developed as part of a university module on **Computational physics**, and has since been rewritten into a clean, modular Python script for use as a portfolio project.

---

## 🚀 Key Features

* **2D and 3D lattice simulations**
* **Random vs. Clustered immunisation strategies**
* **Monte-Carlo simulation** of outbreak size
* **Transmission probability sweeps** over β ∈ [0, 1]
* **Mean and standard deviation of infection outcomes**
* **Probability of large outbreaks**
* **Critical-threshold behaviour** similar to percolation models
* **Full visualisation suite**:

  * Lattice snapshots (susceptible, immune, infected)
  * Outbreak size vs. β curves (with error bars)
  * Histograms of outbreak distributions
  * Comparison of random vs. clustered immunisation
  * Outbreak variability vs. β
  * Immunisation sweeps

---

## 📚 Project Motivation

This project investigates questions central to epidemiology and network science:

* How does **clustering** of immune individuals affect disease propagation?
* Does **dimension** (2D vs. 3D) change the critical transmission probability?
* How does **outbreak variability** behave near criticality?
* How robust are random vs. spatially clustered immunisation approaches?

By modelling individuals as lattice sites and transmission as nearest-neighbour spread, the system behaves similarly to **percolation theory**, revealing sharp phase transitions and threshold behaviour.

---

## 🧠 How the Model Works

### 1️⃣ Lattice Construction

A lattice of size `25×25` (2D) or `25×25×25` (3D) is created.
Each site can be:

* **0** = susceptible
* **1** = immune
* **2** = infected

Immunisation can be:

* **Random** — uniform random selection
* **Clustered** — cluster-growing using BFS to form spatial immunity clusters

### 2️⃣ Disease Spread

A single susceptible site is chosen as the infection seed.
Using a **breadth-first propagation model**, the infection spreads to neighbours with probability **β**.

### 3️⃣ Multiple Simulation Trials

For each β value, the model runs **100 Monte-Carlo trials**, recording:

* Fraction infected
* Distribution of outbreak sizes
* Standard deviation
* Outbreak probability (≥ threshold)

### 4️⃣ Statistical Analysis

Code includes utilities for:

* β sweeps
* Immunisation sweeps
* Critical point exploration
* Random vs. clustered comparison
* Variability analysis near thresholds

---

### **Mean Infection Rate - Random vs Clustered**

![meaninfection](random_vs_clustered_dim3.png)


---
### **Example 2D Lattice**

![meaninfection](example_lattice_clustered_dim2.png)

---
## 🎯 Key Results (Summary)

* Clustered immunisation produces **larger outbreaks** at low β but **smaller outbreaks** at high β due to shielding effects.
* The system exhibits **critical phase-transition behaviour**, with sharp increases in outbreak size around β ≈ 0.3–0.7 depending on dimension.
* 3D lattices show **lower outbreak variability** due to higher connectivity.
* Random immunisation performs **more consistently**, but clustered immunisation can be more effective at sufficiently high P.

---

## 🛠️ Technologies Used

* **Python 3**
* **NumPy**
* **Matplotlib**
* **Deque BFS graph traversal**
* **Monte-Carlo statistical methods**

---
