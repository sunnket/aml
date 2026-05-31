# 🧠 Adversarial Machine Learning Playground (AML)

[![React](https://img.shields.io/badge/React-19.0-61DAFB?style=flat-square&logo=react)](https://react.dev)
[![Vite](https://img.shields.io/badge/Vite-8.0-646CFF?style=flat-square&logo=vite)](https://vite.dev)
[![Aesthetics](https://img.shields.io/badge/Aesthetics-Claymorphism-E67E22?style=flat-square)](#)
[![arXiv](https://img.shields.io/badge/arXiv-2502.05637-B31B1B?style=flat-square)](https://arxiv.org/abs/2502.05637)

> *"How a model loses its mind, one pixel at a time."*

An immersive, claymorphic interactive simulation and study of **Evasion Attacks and Defenses** in deep neural networks. This application models how imperceptible perturbations, calculated along the loss gradient of a neural network, can trigger catastrophic misclassifications in state-of-the-art vision models while remaining entirely invisible to the human eye.

---

## 🎨 The Interactive Experience

This playground is designed around a premium **claymorphic neumorphic design system** with curated earthy tones, rich micro-animations, and dynamic visual state transitions. 

```
┌────────────────────────────────────────────────────────┐
│               Adversarial ML Playground                 │
├──────────────────────────┬─────────────────────────────┤
│ ⚔️ Select Attack          │ 📊 Top-5 Predictions        │
│    ├─ FGSM               │    ├─ Golden Retriever (0%) │
│    ├─ PGD (Iterative)    │    └─ Tabby Cat        (78%)│
│    └─ DeepFool           │                             │
├──────────────────────────┼─────────────────────────────┤
│ 🛡️ Select Defense         │ 🌐 3D Loss Landscape        │
│    ├─ JPEG Compression   │ 📈 Robustness Curves        │
│    └─ Randomized Smooth  │ 🔄 Transferability Panel    │
└──────────────────────────┴─────────────────────────────┘
```

---

## ⚔️ The Mathematical Foundation of Evasion Attacks

The playground implements simulations calibrated against real-world attack behaviors across three primary families of evasion attacks:

### 1. Fast Gradient Sign Method (FGSM)
Introduced by Goodfellow et al. (2014), FGSM is a single-step, computationally efficient white-box attack. It perturbs the input image in the direction of the sign of the loss gradient, effectively maximizing the classification loss.

$$x_{\text{adv}} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}(\theta, x, y))$$

*   **Epsilon ($\epsilon$)**: The perturbation budget.
*   **Intuition**: It treats the neural network's high-dimensional linear boundary as a feature, taking one giant leap in the direction that degrades classification accuracy the fastest.

### 2. Projected Gradient Descent (PGD)
Formulated by Madry et al. (2017), PGD is an iterative refinement of FGSM. It is considered the *de-facto* benchmark for white-box adversarial attacks and robustness.

$$x^{t+1} = \Pi_{x + \mathcal{S}} \left( x^t + \alpha \cdot \text{sign}(\nabla_x \mathcal{L}(\theta, x^t, y)) \right)$$

*   **Projector ($\Pi$)**: Projects the perturbation back into the $\epsilon$-ball (usually $L_\infty$ or $L_2$ norm boundary) if it escapes.
*   **Intuition**: PGD takes multiple smaller steps ($\alpha$) along the gradient, exploring the local loss surface to find the local maxima, resulting in a far more potent and robust adversarial example than FGSM.

### 3. DeepFool
Proposed by Moosavi-Dezfooli et al. (2016), DeepFool is a non-parametric, iterative optimization scheme designed to find the *minimal* perturbation required to cross the decision boundary.

$$\delta^*(x) \approx \min_{\delta} \|\delta\|_2 \quad \text{s.t.} \quad f(x + \delta) \neq f(x)$$

*   **Intuition**: Locally linearizes the model's decision boundaries (hyperplanes) and projects the image orthogonally onto the nearest boundary, pushing it just slightly past to trigger a misclassification.

---

## 🛡️ Defense Architectures

To counter evasion attacks, the playground simulates four input-transformation and statistical defense paradigms:

*   **None (Baseline)**: The network processes the raw adversarial tensor, leaving it fully vulnerable to gradient-exploiting noise.
*   **JPEG Compression**: Pixels are quantized into $8\times8$ DCT blocks. This high-frequency loss destroys the fine-grained, structured patterns of PGD and FGSM noise.
*   **Gaussian Blur**: A low-pass spatial filter that smooths out high-frequency adversarial noise, dampening the gradient direction, though sometimes degrading clean accuracy.
*   **Randomized Smoothing**: A robust statistical defense. The model classifies multiple copies of the input corrupted by random isotropic Gaussian noise ($\mathcal{N}(0, \sigma^2 I)$). The average consensus provides a mathematically certifiable robustness boundary.

---

## 🌐 Isometric Visualizations & Scientific Panels

The playground doesn't just show outputs; it lets you look under the hood with several visualizers:

### 📐 How an Attack Flows (3D Isometric Process Flow)
A step-by-step block diagram displaying how a clean image $x$ goes through model $f_\theta$, computes the loss $\mathcal{L}$, extracts the loss gradient $\nabla_x \mathcal{L}$, translates it into perturbation noise $\delta$, and synthesizes the adversarial example $x_{\text{adv}}$.

### 🌲 Concept & Taxonomy Tree
An interactive directory showing the classification of adversarial machine learning:
```
                     Adversarial ML
                     /            \
              Attacks              Defenses
              /     \              /      \
        Evasion   Poisoning   Empirical   Certified
```

### ⛰️ 3D Loss Landscape Visualizer
An interactive isometric wireframe rendering of the loss surface $\mathcal{L}(\theta, x, y)$. You can watch the trajectory of the clean image $x$ (in a low-loss valley) climb up the steep gradient ridge to become $x_{\text{adv}}$ as you slide the epsilon budget.

### 📈 Robustness & Transferability Analyzers
*   **Robustness Curve**: Plots accuracy as a function of the epsilon budget $\epsilon$. Slide the value in real-time to watch the current model's accuracy slide down the exponential curve.
*   **Multi-Attack Comparison**: Side-by-side performance indicators tracking how FGSM, PGD, and DeepFool success rates scale at the current budget.
*   **Transferability Chart**: Measures black-box vulnerability by demonstrating how an adversarial example crafted on your chosen source model (e.g., ResNet-50) transfers its fooling capability to other architectures (VGG-16, MobileNet-v2).

---

## 🛠️ Technical Stack

*   **Core Framework**: [React 19](https://react.dev) + [Vite](https://vite.dev) (HMR-enabled).
*   **Design System**: Claymorphism, custom-crafted HSL variables, tactile shadows (`inset` + `raised` clay presets), and custom scroll behaviors.
*   **Visualizations**: Dynamic vector SVG maps, custom math equations, and full Canvas-based pixel noise rendering.
*   **Performance**: Pure component state architecture, optimized trigonometric math loops, and Box-Muller Gaussian noise synthesis.

---

## 🚀 Getting Started

### Prerequisites
*   Node.js (v18.0.0 or higher)
*   npm (v9.0.0 or higher)

### Setup & Installation

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/sunnket/aml.git
    cd aml
    ```

2.  **Install Dependencies**:
    ```bash
    npm install
    ```

3.  **Run Development Server**:
    ```bash
    npm run dev
    ```
    Open [http://localhost:5173](http://localhost:5173) in your browser to experience the playground.

4.  **Build for Production**:
    ```bash
    npm run build
    ```

---

## 📖 Primary Literature Reference

*   **Title**: *Adversarial Machine Learning: Attacks, Defenses, and Open Challenges*
*   **Author**: P. K. Jha
*   **Year**: 2025
*   **Reference Code**: `arXiv:2502.05637`
*   **arXiv URL**: [https://arxiv.org/abs/2502.05637](https://arxiv.org/abs/2502.05637)

---

> Crafted with 🧡 as an interactive study of adversarial robustness.
