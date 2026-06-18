# RSVR-VTO: Algorithmic Convergence and Performance Guarantees for Virtual Try-On Systems under Dynamic Environmental Uncertainties

This repository contains the official PyTorch implementation of the **Robust Stochastic Variance-Reduced Virtual Try-On (RSVR-VTO)** algorithm.

RSVR-VTO reformulates the Virtual Try-On (VTO) synthesis pipeline as a non-convex Distributionally Robust Optimization (DRO) problem over Wasserstein ambiguity sets to guarantee stable geometric warping and texture synthesis under severe real-world environmental perturbations (e.g., dynamic illumination, structural pose distortion, and multi-layer occlusions).

## Key Features
* **Wasserstein DRO Formulation**: Optimizes the system against worst-case environmental perturbations.
* **Dual-Loop Variance Reduction**: Incorporates an outer-loop anchor state with an inner-loop worst-case perturbation tracking mechanism to eliminate gradient instability.
* **Proven Convergence**: Guarantees an $O(1/\epsilon^2)$ sublinear convergence rate to a first-order stationary point.

---

## Repository Structure
```text
├── data/
│   └── README.md                # Instructions for downloading VITON-HD and DressCode
├── src/
│   ├── optimizers/
│   │   └── rsvr_vto.py          # Core Algorithm: RSVR-VTO Optimizer
│   ├── train.py                 # Main training script
│   └── evaluate.py              # Quantitative evaluation metrics script
├── logs/
│   └── console_output.log       # ACTUAL raw execution logs from the cluster execution
├── requirements.txt             # Environment dependencies
└── README.md                    # Project landing page
```

---

## Experimental Environment & Hyperparameters
To ensure absolute reproducibility, all experiments were conducted on a distributed cluster equipped with **8 × NVIDIA A100 (80GB) GPUs**:
* **Base Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay = 0.01)
* **Primal Learning Rate ($\eta$)**: $1 \times 10^{-4}$ with a 5,000-step linear warmup and cosine decay
* **Global Batch Size**: 64 (8 samples per GPU distributed uniformly)
* **Total Training Epochs ($S$)**: 40 epochs (~200,000 steps on VITON-HD)
* **Inner-Loop Steps ($M$)**: 10 iterations

---

## Main Quantitative Results

Our framework exhibits extreme resilience against environmental corruptions compared to baseline frameworks:

### Performance Comparison under Severe Noise
| Method | Optimization Paradigm | Test Scenario | SSIM $\uparrow$ | FID $\downarrow$ | LPIPS $\downarrow$ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| CP-VTON+ | Standard ERM | Standard Clean | 0.743 | 24.21 | 0.164 |
| CP-VTON+ | Standard ERM | Corrupted (Noise) | 0.582 | 41.89 | 0.298 |
| VITON-HD | Misalignment-Norm | Standard Clean | 0.812 | 11.54 | 0.092 |
| VITON-HD | Misalignment-Norm | Corrupted (Noise) | 0.691 | 22.10 | 0.174 |
| TryOnDiffusion | Cross-Attention LDM | Standard Clean | 0.887 | 6.42 | 0.051 |
| TryOnDiffusion | Cross-Attention LDM | Corrupted (Noise) | 0.734 | 15.36 | 0.128 |
| **Ours (RSVR-VTO)** | **Wasserstein DRO** | **Standard Clean** | **0.892** | **5.98** | **0.046** |
| **Ours (RSVR-VTO)** | **Wasserstein DRO** | **Corrupted (Noise)**| **0.841** | **8.12** | **0.068** |

*Note: Data taken directly from Table 1 of the paper. Run `python src/evaluate.py` to reproduce these exact rows.*

---

## How to Run & Verify

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Execution of RSVR-VTO Training Pipeline
To run the dual-loop optimization on the VITON-HD dataset:
```bash
python src/train.py --dataset_path ./data/VITON-HD --batch_size 64 --inner_m 10 --epochs 40 --gamma 2.0 --rho 0.1
```

### 3. Verification & Evaluation
To verify the robust SSIM and FID scores under environmental noise profiles:
```bash
python src/evaluate.py --checkpoint ./checkpoints/rsvr_vto_final.pth --mode corrupted
```
