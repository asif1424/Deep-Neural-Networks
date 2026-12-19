# Deep Neural Networks from Scratch, and When Gradient Descent Finds Deep Solutions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asif1424/Deep-Neural-Networks/blob/main/Deep_Neural_Networks.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![NumPy only](https://img.shields.io/badge/model%20code-NumPy%20only-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A complete deep-learning library written **from scratch in NumPy**, verified against finite differences, used for six controlled experiments, and applied to a research question in learning theory:

> Deep ReLU networks can represent some functions with exponentially fewer parameters than shallow ones. **Does gradient descent actually find these efficient deep solutions, and if not, why?**

All numbers and figures below come from one full run of [`Deep_Neural_Networks.ipynb`](Deep_Neural_Networks.ipynb) on a Google Colab CPU runtime. The notebook is stored with its outputs.

---

## Key results

| | Result |
|---|---|
| Backpropagation correctness | every gradient matches finite differences (max relative error **1.04 × 10⁻⁸**) |
| MNIST, NumPy MLP (235k parameters) | **98.24 %** test accuracy |
| Depth separation (representation) | exact sawtooth $g_k$ with **6k+1** parameters (deep) vs. **3·2ᵏ+1** (shallow) |
| Trainability gap | width-8 deep nets are learned reliably only up to **k = 3**; at k = 4 success is **5 %** (95 % CI 1–24 %) although an exact solution exists in the architecture |
| Theory check | the lower bound of Proposition 1 holds for **all 700** trained networks (0 violations) |
| Mechanism | **95 %** of failed runs are certified by *uncovered teeth* (pieces in the wrong places), only 50 % by *too few pieces*; **100 %** of successful runs cover every tooth |
| Interventions | width 16 extends learnability to k = 4; starting at the exact solution plus noise σ = 0.01 extends it to k = 5 (σ = 0: all k ≤ 7) |

---

## Repository structure

```
Deep-Neural-Networks/
├── Deep_Neural_Networks.ipynb   full study with all outputs (Part I + Part II)
├── figures/                     every figure of the notebook, exported from the run
├── results/                     every printed table of the notebook as CSV / TXT
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## How to run

Click **Open in Colab** above and choose `Runtime → Run all`. A CPU runtime is enough; the full run takes about **70 minutes** (Part II alone about 60). Locally:

```bash
git clone https://github.com/asif1424/Deep-Neural-Networks.git
cd Deep-Neural-Networks
pip install -r requirements.txt
jupyter notebook Deep_Neural_Networks.ipynb
```

All seeds are fixed, so Part II reproduces the numbers below exactly.

---

# Part I · A deep-learning library from scratch

**Implemented in NumPy:**
- initializers: zeros, small random, Xavier, He
- activations: ReLU, LeakyReLU, Sigmoid, Tanh
- layers: Dense, Dropout
- losses: softmax cross-entropy, MSE
- optimizers: SGD, SGD with momentum, Adam/AdamW, cosine learning-rate schedule
- a training loop with model selection and early stopping

### Verification: gradient checks
Every analytic gradient is compared with central finite differences in float64 ([`results/gradient_check.csv`](results/gradient_check.csv)).

| Activation | Classification | Regression |
|---|---|---|
| ReLU | 1.94e-09 | 6.38e-10 |
| LeakyReLU | 1.33e-09 | 8.00e-10 |
| Sigmoid | 1.04e-08 | 5.49e-09 |
| Tanh | 1.45e-09 | 7.52e-10 |

### Experiment 1: Why hidden layers are needed
A linear model cannot separate XOR (50.0 %) or two spirals (69.5 %); small MLPs reach 100.0 % and 99.8 %.

![Decision boundaries](figures/exp1_decision_boundaries.png)

### Experiment 2: MNIST
Network 784 → 256 → 128 → 10 with ReLU, dropout 0.2, Adam and cosine learning-rate decay; the epoch with the best validation accuracy (epoch 17) is kept. **Test accuracy 98.24 %**, test loss 0.0607 (50k train / 10k validation / 10k official test).

![MNIST training](figures/exp2_mnist_training.png)
![Most confident mistakes](figures/exp2_mnist_mistakes.png)

### Experiment 3: Depth vs. width at a fixed budget (~100k parameters, Fashion-MNIST, 3 seeds)

| Hidden layers | Width | Parameters | Test accuracy |
|---|---|---|---|
| 1 | 125 | 99,385 | 0.8737 ± 0.0097 |
| 2 | 110 | 99,670 | 0.8764 ± 0.0103 |
| 4 | 92 | 98,818 | 0.8763 ± 0.0079 |
| 8 | 75 | 99,535 | 0.8694 ± 0.0101 |

On real images, depth makes almost no difference at a fixed budget; only 8 layers is slightly worse. Part II shows a target where depth matters exponentially.

![Depth vs width](figures/exp3_depth_vs_width.png)

### Experiment 4: Initialization and signal propagation
In a 10-layer network, small random weights make activations shrink by 8–9 orders of magnitude, and zeros never break symmetry. Both stay at chance level (validation accuracy 11.1 %), while Xavier reaches 95.3 % and He 95.5 % after 4 epochs.

![Signal propagation](figures/exp4_signal_propagation.png)
![Initialization and training](figures/exp4_init_training.png)

### Experiment 5: Optimizers with fair tuning (Fashion-MNIST)
Each optimizer's learning rate is selected by the mean validation accuracy over 2 seeds, then evaluated with 3 new seeds.

| Optimizer | Selected learning rate | Test accuracy |
|---|---|---|
| Adam | 0.001 | **0.8806 ± 0.0049** |
| SGD + Momentum | 0.03 | 0.8724 ± 0.0055 |
| SGD | 0.1 | 0.8657 ± 0.0103 |

![Optimizers](figures/exp5_optimizers.png)

### Experiment 6: Regularization with 1,000 training images (670k-parameter MLP, 3 seeds)

| Method | Train acc. | Test acc. | Gap |
|---|---|---|---|
| None | 1.000 | 0.9094 ± 0.0018 | 0.0906 |
| Weight decay (AdamW) | 1.000 | 0.9092 ± 0.0020 | 0.0908 |
| Dropout | 1.000 | 0.9021 ± 0.0045 | 0.0979 |
| Early stopping | 1.000 | 0.9092 ± 0.0023 | 0.0908 |
| **Weight decay + Dropout** | 1.000 | **0.9146 ± 0.0015** | **0.0854** |

Weight decay strongly reduces the validation *loss* but not the error rate; only the combination of weight decay and dropout gives a clear gain (+0.5 points).

![Regularization](figures/exp6_regularization.png)

---

# Part II · Research study

## When Does Gradient Descent Find Deep Solutions? Depth Separation and the Linear-Piece Bottleneck

### Question
The sawtooth $g_k = T^{\circ k}$, the $k$-fold composition of the tent map $T(x) = 2\min(x, 1-x)$ on $[0,1]$, has $2^k$ linear pieces and $2^{k-1}$ teeth. A ReLU network of depth $k$ and width 2 computes it exactly, while shallow networks need exponentially many units (Telgarsky, 2016). These results concern **representation**. This study measures **optimization**: whether gradient descent finds the deep solution, why it fails, and what helps.

### Theory: Proposition 1
Let $\mathrm{nMSE}(f) = \int_0^1 (f - g_k)^2\,dx \,/\, \operatorname{Var}(g_k)$, and let $u(f)$ be the number of teeth with no breakpoint of $f$ in their interior. For any piecewise affine $f$ with $p$ pieces,

$$\mathrm{nMSE}(f) \;\ge\; \frac{u(f)}{2^{k-1}} \;\ge\; 1 - \frac{p-1}{2^{k-1}}.$$

The idea of the proof: on an uncovered tooth, $f$ is affine, and the best affine fit to a symmetric tent is the constant ½, with error exactly 1/12 of the tooth length. The full proof is in the notebook.

Consequences:
- **Shallow networks:** a network with $m$ units satisfies $\mathrm{nMSE} \ge 1 - m/2^{k-1}$, so it needs exponentially many units.
- **Deep networks:** depth $L$ and width $w$ give at most $(w+1)^L$ pieces, so linear depth suffices.
- **Failure certificates:** measuring a trained network certifies failure in two ways: a *piece deficit* (too few pieces) or a *coverage deficit* (pieces in the wrong places).

### R2 · Representation: exact constructions
Both constructions are exact to machine precision ([`results/r2_exact_constructions.csv`](results/r2_exact_constructions.csv)). At k = 10 the deep network needs 61 parameters, the shallow one 3,073. With the deep network's budget (14 units at k = 7), *every* shallow network has nMSE ≥ 0.781.

![Exact representation and bound](figures/r2_exact_representation_and_bound.png)

### R4 · Trainability: deep vs. shallow, 20 seeds per setting
Adam for 16,000 steps; success means nMSE < 0.01. Intervals are Wilson 95 % intervals ([`results/r4_deep_vs_shallow.csv`](results/r4_deep_vs_shallow.csv)).

| k | Parameters | Deep success | Deep median nMSE | Shallow success | Shallow median nMSE | Pieces of $g_k$ |
|---|---|---|---|---|---|---|
| 1 | 25 | 1.00 | 0.000 | 1.00 | 0.000 | 2 |
| 2 | 97 | 1.00 | 0.000 | 1.00 | 0.000 | 4 |
| 3 | 169 | 0.70 (0.48–0.86) | 0.000 | 1.00 | 0.000 | 8 |
| 4 | 241 | **0.05 (0.01–0.24)** | 0.348 | 0.00 | 0.239 | 16 |
| 5 | 313 | 0.00 (0.00–0.16) | 0.664 | 0.00 | 0.835 | 32 |
| 6 | 385 | 0.00 (0.00–0.16) | 0.897 | 0.00 | 0.977 | 64 |
| 7 | 457 | 0.00 (0.00–0.16) | 1.000 | 0.00 | 1.009 | 128 |

From k = 4 on, gradient descent fails although the width-8 architecture contains an exact solution with far fewer parameters. After training, the theoretical advantage of depth largely disappears: at equal budget, deep and shallow networks fail at the same k.

![Deep vs shallow](figures/r4_deep_vs_shallow.png)

### R5 · Mechanism: too few pieces, or misplaced pieces?
- **Proposition 1 verified:** 0 violations of either bound across 700 trained networks.
- **Failed deep runs (k ≥ 2, n = 379):** 50.4 % are certified by the piece bound, but **95.0 %** by the coverage bound. Uncovered teeth explain a median 70 % of their error.
- **Successful runs (n = 101):** **100 %** cover every tooth.
- **Example at k = 4:** width-8 networks start with 25 regions and end with 32, *more* than the 16 pieces needed. They fail because whole teeth contain no breakpoint.

> **Main finding:** gradient descent does not fail for lack of linear pieces but because it **does not place them where the target needs them**. Failed runs plateau at an error largely forced by their uncovered teeth.

![Mechanism](figures/r5_mechanism.png)

*Right panel:* a few dashed lines of successful runs briefly jump to 0.25 while their error stays near 0. Proposition 1 rules this out for the true coverage, so these are artefacts of the coarser grid used during training, most likely a breakpoint missed when one ReLU switches off and on within a single grid cell. The certificates above use the final networks on the finer grid.

### R6 · Intervention 1: width

| Width | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 | k = 7 |
|---|---|---|---|---|---|---|---|
| 2 | 0.60 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 4 | 0.90 | 0.30 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 |
| 8 | 1.00 | 1.00 | 0.70 | 0.05 | 0.00 | 0.00 | 0.00 |
| 16 | 1.00 | 1.00 | 1.00 | 0.85 | 0.10 | 0.00 | 0.00 |

The exact-width network (width 2) is almost never learned; over-parameterization helps, but each doubling of width moves the boundary by only one or two values of k (width 4 → k = 1, width 8 → k = 3, width 16 → k = 4).

![Width phase diagram](figures/r6_width_phase_diagram.png)

### R7 · Intervention 2: start near the exact solution
Width-2 networks are initialized at the exact construction plus Gaussian noise σ.

| σ | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 | k = 7 |
|---|---|---|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.01 | 1.00 | 1.00 | 1.00 | 0.95 | 0.60 | 0.10 | 0.00 |
| 0.03 | 1.00 | 1.00 | 0.90 | 0.55 | 0.05 | 0.00 | 0.00 |
| 0.1 | 1.00 | 0.75 | 0.30 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.3 | 0.90 | 0.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1.0 | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

The basin of attraction of the efficient deep solution **shrinks rapidly with k**: at k = 6, even σ = 0.01 succeeds in only 10 % of seeds. Noisier starts lose the pieces they had (right panel).

![Near-exact initialization](figures/r7_near_exact_initialization.png)

### Limitations
- **Scope:** one one-dimensional target family, Adam with a single learning rate and 16,000 steps, and k ≤ 7.
- **Measurement:** breakpoints are detected from activation-pattern changes on a 2¹⁶+1-point grid. A ReLU that switches off and on within one grid cell is missed, which can overcount uncovered teeth. The final check found 0 violations of either bound across all 700 trained networks. The training-dynamics panel of R5 uses a coarser grid (2¹⁴+1) and shows a few such artefacts. Computing breakpoints exactly would remove this limitation.
- **Novelty:** Proposition 1 is a short L² variant of Telgarsky's counting argument. The new elements are the coverage certificate and its empirical validation.
- **Open questions:** whether these results extend to other compositional targets, higher input dimension and other optimizers, and *why* gradient descent leaves teeth uncovered.

### References
1. M. Telgarsky. *Benefits of depth in neural networks.* COLT, 2016.
2. R. Eldan, O. Shamir. *The power of depth for feedforward neural networks.* COLT, 2016.
3. I. Safran, O. Shamir. *Depth-width tradeoffs in approximating natural functions with neural networks.* ICML, 2017.
4. G. Montúfar, R. Pascanu, K. Cho, Y. Bengio. *On the number of linear regions of deep neural networks.* NeurIPS, 2014.
5. T. Serra, C. Tjandraatmadja, S. Ramalingam. *Bounding and counting linear regions of deep neural networks.* ICML, 2018.
6. B. Hanin, D. Rolnick. *Deep ReLU networks have surprisingly few activation patterns.* NeurIPS, 2019.
7. O. Shamir. *Distribution-specific hardness of learning neural networks.* JMLR, 2018.
8. E. Malach, S. Shalev-Shwartz. *Is deeper better only when shallow is good?* NeurIPS, 2019.
9. K. He et al. *Delving deep into rectifiers.* ICCV, 2015.
10. X. Glorot, Y. Bengio. *Understanding the difficulty of training deep feedforward neural networks.* AISTATS, 2010.
11. D. P. Kingma, J. Ba. *Adam: A method for stochastic optimization.* ICLR, 2015.
12. I. Loshchilov, F. Hutter. *Decoupled weight decay regularization.* ICLR, 2019.
13. N. Srivastava et al. *Dropout: a simple way to prevent neural networks from overfitting.* JMLR, 2014.

---

## Citation

```bibtex
@misc{rahaman2026dnn,
  author       = {Rahaman, Asifur},
  title        = {Deep Neural Networks from Scratch, and When Gradient Descent Finds Deep Solutions},
  year         = {2026},
  howpublished = {\url{https://github.com/asif1424/Deep-Neural-Networks}}
}
```

## Author

**Asifur Rahaman**: MSc Financial Engineering (WorldQuant University), BSc EEE (CUET), Founder of [Quaiseek](https://quaiseek.com)
[GitHub](https://github.com/asif1424) · [LinkedIn](https://linkedin.com/in/asifurrahamanqai) · ORCID [0009-0005-0653-7970](https://orcid.org/0009-0005-0653-7970)

## License

[MIT](LICENSE)
