# VAE vs DDPM: A Comprehensive Comparative Study on MNIST

**Assignment:** GenCV003 — CV Engineer  
**Objective:** Demonstrate a comprehensive understanding of deep generative models by implementing VAE and DDPM architectures from scratch, and rigorously comparing their behavior.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Theoretical Background](#2-theoretical-background)
3. [Implementation Details](#3-implementation-details)
4. [Training](#4-training)
5. [Experimental Results](#5-experimental-results)
6. [The Fundamental Difference Between VAE and DDPM](#6-the-fundamental-difference-between-vae-and-ddpm)
7. [Conclusions](#7-conclusions)
8. [References](#8-references)

---

## 1. Introduction

This report documents the from-scratch implementation, training, and evaluation of two prominent deep generative models: the **Variational Autoencoder (VAE)** and the **Denoising Diffusion Probabilistic Model (DDPM)**. Both models are trained on the MNIST dataset and evaluated using quantitative metrics (FID, Inception Score) and qualitative assessment (diversity, realism, thematic consistency).

The goal is to understand not just *how* to build these models, but *why* they behave differently, what trade-offs they impose, and when each approach is preferable.

---

## 2. Theoretical Background

### 2.1 Variational Autoencoder (VAE)

The VAE (Kingma & Welling, 2013) is a latent variable model that learns a probabilistic mapping between the data space and a latent space. It consists of:

- **Encoder** q_φ(z|x): Approximates the posterior distribution p(z|x) by producing parameters (μ, log σ²) of a Gaussian.
- **Reparameterization Trick**: Instead of sampling z directly from q_φ, we sample ε ~ N(0, I) and compute z = μ + σ ⊙ ε. This makes the sampling differentiable, enabling gradient-based optimization.
- **Decoder** p_θ(x|z): Reconstructs the data from the latent vector.

The loss function is the Evidence Lower Bound (ELBO):

![VAE Loss & KL Divergence Equations](VAE/kld_equations.png)

```
L = Reconstruction Loss + β × KL Divergence
```

- **Reconstruction Loss**: MSE between input and reconstruction, encouraging the decoder to faithfully reproduce the input.
- **KL Divergence**: KL(q_φ(z|x) || N(0, I)) — regularizes the latent space to be close to a standard normal distribution, ensuring smooth interpolation and meaningful latent representations.
- **β (beta)**: A weighting factor (we use β = 0.5) that balances reconstruction quality against latent space regularity (β-VAE formulation).

![VAE Architecture](VAE/vae_model.jpg)

**Key Insight**: VAE is a *single-step* generative model — sampling is a direct decode from a latent vector. This makes it extremely fast at inference but constrains output quality because the model must compress all information into a single forward pass.

### 2.2 Denoising Diffusion Probabilistic Model (DDPM)

The DDPM (Ho et al., 2020) defines a generative process as the reverse of a gradual noising process:

- **Forward Process** (fixed): Gradually adds Gaussian noise to data over T timesteps according to a variance schedule β₁, ..., β_T:

```
q(x_t | x_{t-1}) = N(x_t; √(1-β_t) x_{t-1}, β_t I)
```

Using the reparameterization trick, we can directly sample x_t at any timestep:

```
x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε,   where ε ~ N(0, I)
```

![DDPM Equations](DDPM/ddpm_equations.png)

- **Reverse Process** (learned): A neural network ε_θ(x_t, t) is trained to predict the noise ε added at each timestep. Starting from pure noise x_T ~ N(0, I), we iteratively denoise:

```
x_{t-1} = (1/√α_t)(x_t - (1-α_t)/√(1-ᾱ_t) × ε_θ(x_t, t)) + √β_t × z
```

where z ~ N(0, I) for t > 0 and z = 0 for t = 0.

- **Training Objective**: Simple MSE loss between the true noise ε and the predicted noise ε_θ:

```
L = ||ε - ε_θ(x_t, t)||²
```

![DDPM Architecture](DDPM/ddpm_model.png)

**Key Insight**: DDPM is an *iterative* generative model — it refines the output over T steps. Each step makes a small correction, which is why the model can produce high-quality, sharp images. The trade-off is that generation requires T forward passes through the network.

---

## 3. Implementation Details

### 3.1 VAE Architecture

**File:** `VAE/VAE.py`

The VAE is implemented as a convolutional autoencoder with the following structure:

#### Encoder
| Layer | Type | Input → Output | Kernel | Stride | Padding |
|-------|------|-----------------|--------|--------|---------|
| enc_conv1 | Conv2d | 1 → 32 | 3×3 | 2 | 1 |
| enc_conv2 | Conv2d | 32 → 64 | 3×3 | 2 | 1 |
| enc_conv3 | Conv2d | 64 → 128 | 3×3 | 1 | 1 |
| fc_mu | Linear | 128×7×7 → 128 | — | — | — |
| fc_logvar | Linear | 128×7×7 → 128 | — | — | — |

- Activation: ReLU after each conv layer
- The encoder produces two vectors: μ (mean) and log σ² (log-variance) of the latent distribution

#### Reparameterization
```
z = μ + exp(0.5 × log σ²) ⊙ ε,   where ε ~ N(0, I)
```

#### Decoder
| Layer | Type | Input → Output | Kernel | Stride | Padding | Output Padding |
|-------|------|-----------------|--------|--------|---------|---------------|
| dec_fc | Linear | 128 → 128×7×7 | — | — | — | — |
| dec_conv1 | ConvTranspose2d | 128 → 64 | 3×3 | 1 | 1 | 0 |
| dec_conv2 | ConvTranspose2d | 64 → 32 | 3×3 | 2 | 1 | 1 |
| dec_conv3 | ConvTranspose2d | 32 → 1 | 3×3 | 2 | 1 | 1 |

- Activation: ReLU after each intermediate layer, **Sigmoid** on the final layer (output in [0, 1])

#### Loss Function
```python
L = MSE(recon_x, x) + 0.5 × KL(q(z|x) || N(0, I))
```
- MSE reconstruction loss (sum reduction) encourages pixel-level fidelity
- β = 0.5 downweights the KL term, allowing the model to focus more on reconstruction quality while still maintaining a structured latent space

### 3.2 DDPM Architecture

**File:** `DDPM/DDPM.py`

The DDPM uses a U-Net backbone with time conditioning:

#### Sinusoidal Position Embeddings
Transforms the integer timestep t into a 32-dimensional embedding using sinusoidal encoding (same concept as Transformer positional encoding):
```
PE(t, 2i) = sin(t / 10000^(2i/d))
PE(t, 2i+1) = cos(t / 10000^(2i/d))
```
Followed by a 2-layer MLP: Linear(32→32) → GELU → Linear(32→32)

#### U-Net Structure
| Component | Channels | Details |
|-----------|----------|---------|
| conv0 | 1 → 64 | Initial convolution |
| DownBlock 1 | 64 → 128 | Conv → GroupNorm → ReLU → TimeEmb → Conv → GroupNorm → ReLU → AvgPool+Conv (skip: 128-ch) |
| DownBlock 2 | 128 → 256 | Same structure (skip: 256-ch) |
| Bottleneck | 256 → 256 | Conv → ReLU → TimeEmb → Conv → ReLU |
| UpBlock 1 | 256+256(skip) → 128 | Upsample → Cat(skip) → Conv → GroupNorm → ReLU → TimeEmb → Conv → GroupNorm → ReLU |
| UpBlock 2 | 128+128(skip) → 64 | Same structure |
| Output | 64 → 1 | 1×1 Convolution |

- **Skip Connections**: Each DownBlock saves a skip connection that is concatenated in the corresponding UpBlock, preserving fine-grained spatial information
- **Time Conditioning**: Injected via additive bias after the first convolution in each block, allowing the network to condition its prediction on the current noise level
- **GroupNorm** (8 groups): Used instead of BatchNorm for stability with small batch sizes and to maintain consistency between training and inference

#### Noise Schedule
```python
β_t = linspace(0.0001, 0.02, T=1000)  # Linear schedule
α_t = 1 - β_t
ᾱ_t = cumulative_product(α_t)
```
- The linear schedule gradually increases noise from near-zero to significant, ensuring the forward process eventually destroys all signal
- T = 1000 diffusion steps provides sufficient granularity for the reverse process

#### Training Objective
```python
# Sample random timestep t for each image in the batch
t = randint(0, T, (B,))
# Forward diffusion: add noise at timestep t
x_noisy = √ᾱ_t × x_0 + √(1-ᾱ_t) × ε
# Predict the noise
ε_pred = model(x_noisy, t)
# MSE loss between true and predicted noise
loss = MSE(ε_pred, ε)
```
- Gradient clipping (max_norm=1.0) is applied for training stability

### 3.3 Shared Dataset Pipeline

**File:** `datasets.py`

Both models use the same MNIST loading pipeline with different normalization:
- **VAE**: Normalized to [0, 1] (matches Sigmoid decoder output)
- **DDPM**: Normalized to [-1, 1] (standard for diffusion models, matches the noise scale)

---

## 4. Training

### 4.1 VAE Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 100 |
| Batch Size | 256 |
| Learning Rate | 1e-3 |
| Optimizer | Adam |
| Latent Dimension | 128 |
| β (KL weight) | 0.5 |
| Normalization | [0, 1] |

**Training Results:**
- Final Train Loss: 19.2526
- Final Val Loss: 19.4814
- Final Reconstruction Loss: 9.6022
- Final KL Divergence: 19.3009

The model converges quickly within the first 20-30 epochs, with gradual improvement thereafter. The KL divergence stabilizes early, indicating the latent space settles into a structured distribution. The gap between train and validation loss remains small, indicating no significant overfitting.

### 4.2 DDPM Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 50 |
| Batch Size | 256 |
| Learning Rate | 2e-4 |
| Optimizer | Adam |
| Diffusion Steps (T) | 1000 |
| β Schedule | Linear (0.0001 → 0.02) |
| Gradient Clipping | max_norm=1.0 |
| Normalization | [-1, 1] |

**Training Results:**
- Final Train Loss: 0.0222
- Final Val Loss: 0.0225

The noise prediction loss decreases steadily. The very low final loss indicates the U-Net has learned to accurately predict the noise at each timestep. The close train/val gap confirms good generalization.

### 4.3 Training Comparison

| Aspect | VAE | DDPM |
|--------|-----|------|
| Epochs | 100 | 50 |
| Time per Epoch | ~30s | ~2-3min |
| Total Training Time | ~50min | ~2-3h |
| Convergence Speed | Fast (per epoch) | Slower (per epoch) |
| Loss Type | Reconstruction + KL | Noise Prediction MSE |
| Loss Scale | ~19 | ~0.02 |

---

## 5. Experimental Results

### 5.1 Quantitative Metrics

Both models are evaluated using **Fréchet Inception Distance (FID)** and **Inception Score (IS)** against the MNIST test set.

| Metric | VAE | DDPM |
|--------|-----|------|
| **FID Score** (↓ better) | 257.57 | **217.46** |
| **Inception Score** (↑ better) | **1.87 ± 0.39** | 1.74 ± 0.41 |

**Interpretation:**

- **FID**: DDPM achieves a lower FID (217.46 vs 257.57), meaning its generated images are statistically closer to the real MNIST distribution. This aligns with the visual observation that DDPM produces sharper, more realistic digits.

- **Inception Score**: VAE achieves a marginally higher IS (1.87 vs 1.74). However, both scores are very low in absolute terms.

> **Important Caveat**: Both FID and IS rely on InceptionV3, which was trained on ImageNet (1000 RGB classes at 299×299). MNIST digits are grayscale 28×28 images with only 10 classes. The Inception network is fundamentally mismatched to this domain, producing near-uniform predictions regardless of input quality. Therefore, the **absolute values are not meaningful** — only the **relative comparison** between models is informative. For MNIST-specific evaluation, metrics like FID with a LeNet classifier or class-conditional IS would be more appropriate.

### 5.2 Qualitative Analysis

#### 5.2.1 Diversity

- **VAE**: Generates recognizable digits but with limited variation. The latent space bottleneck (128 dimensions) and the KL regularization encourage the model to capture the main modes of the data distribution but can lead to mode averaging. Different digits are produced, but samples within the same class tend to look similar.

- **DDPM**: Produces more diverse samples. The stochastic iterative denoising process introduces variation at each step, leading to greater diversity even within the same digit class. The model better covers the full data distribution.

#### 5.2.2 Realism

- **VAE**: Reconstructions and generated images are characteristically **blurry**. This is a well-known limitation of VAEs using MSE reconstruction loss — the model learns to output the *average* of all plausible reconstructions, which results in soft, unfocused edges. Digits are recognizable but lack sharp boundaries.

- **DDPM**: Generated images are notably **sharper** with well-defined edges. The iterative refinement process allows the model to progressively add fine details. Each denoising step corrects small imperfections, resulting in crisp, realistic digits that closely resemble real MNIST samples.

#### 5.2.3 Thematic Consistency

- **VAE**: All generated images are consistent with the MNIST distribution — they look like handwritten digits. The latent space structure ensures that sampled vectors decode into valid digit shapes.

- **DDPM**: Similarly consistent. The denoising process naturally converges toward the data manifold, producing images that are thematically aligned with MNIST. Occasionally, at intermediate training stages, some samples may show partial digit formation, but the final model produces clean, consistent digits.

---

## 6. The Fundamental Difference Between VAE and DDPM

This is the core question of the assignment, and the answer can be understood at multiple levels:

### 6.1 Generative Paradigm: Direct vs Iterative

| | VAE | DDPM |
|---|-----|------|
| **Generation** | Single-step: z → Decoder → x | Iterative: x_T → x_{T-1} → ... → x_0 |
| **Latent Space** | Explicit, low-dimensional (128-d) | Implicit, same dimension as data |
| **Inference** | O(1) forward pass | O(T) forward passes (T=1000) |

**VAE** compresses data into a compact latent code and decodes it in one shot. The entire burden of generation rests on a single decoder pass.

**DDPM** starts from noise and makes T small corrections. Each step is simple (predict noise, subtract it), but the cumulative effect produces high-quality output.

### 6.2 Why DDPM Produces Better Images

The VAE decoder must map a single latent vector to a full image in one pass. With MSE loss, the optimal strategy is to output the **conditional mean** E[x|z], which averages over all plausible outputs — this is why VAE images are blurry.

DDPM faces an easier per-step task: at each timestep, it only needs to predict the noise component. The residual noise is small and well-defined, making the learning problem simpler. Over T steps, these small corrections accumulate into a sharp, detailed image.

### 6.3 Why VAE is Faster

VAE's single-step generation makes it ~1000× faster than DDPM at inference. This is the fundamental trade-off: **quality vs. speed**. VAE sacrifices output sharpness for instantaneous generation; DDPM sacrifices speed for quality.

### 6.4 Latent Space: Structured vs Unstructured

VAE provides an explicit, interpretable latent space where:
- Similar digits cluster together
- Interpolation between latent vectors produces smooth morphing between digits
- Arithmetic operations (e.g., z_"3" - z_"0" + z_"6") can yield meaningful results

DDPM has no such structured latent space. The "latent" is the noisy image itself (same dimension as data), and there is no straightforward way to interpolate or manipulate the generation process. Techniques like DDIM inversion or classifier-free guidance are needed to gain similar control.

### 6.5 Summary: The Core Trade-off

```
VAE:  Speed ✓  |  Quality ✗  |  Controllability ✓  |  Diversity ✗
DDPM: Speed ✗  |  Quality ✓  |  Controllability ✗  |  Diversity ✓
```

The fundamental difference is that **VAE is a compromise model** — it trades generation quality for speed and interpretability — while **DDPM is a quality-first model** — it invests computational cost to achieve superior output fidelity.

---

## 7. Conclusions

1. **Both models successfully learn the MNIST distribution**, producing recognizable handwritten digits from random noise/latent vectors.

2. **DDPM produces higher-quality images** (lower FID, visually sharper) at the cost of significantly slower inference (1000 forward passes vs 1).

3. **VAE provides a structured latent space** enabling interpolation and controlled generation, while DDPM offers no direct latent manipulation.

4. **The blurry VAE output** is an inherent consequence of MSE reconstruction loss (averaging over possible outputs), not a training failure. Switching to a perceptual loss or adversarial component (as in VQ-VAE-2 or NVAE) can mitigate this.

5. **The slow DDPM inference** can be improved with accelerated sampling methods (DDIM, DPM-Solver) that reduce the number of steps from 1000 to 20-50 with minimal quality loss.

6. **FID and IS metrics on MNIST must be interpreted with caution** due to the domain mismatch with InceptionV3. Relative comparisons between models are valid; absolute values are not meaningful for this dataset.

7. **Neither model is universally superior** — the choice depends on the application:
   - **VAE** for real-time generation, latent space exploration, and reconstruction tasks
   - **DDPM** for high-fidelity generation where inference time is not critical

---

## 8. References

1. Kingma, D.P. & Welling, M. (2013). *Auto-Encoding Variational Bayes*. arXiv:1312.6114
2. Ho, J., Jain, A. & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS 2020. arXiv:2006.11239
3. Higgins, I. et al. (2017). *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework*. ICLR 2017
4. Song, J., Meng, C. & Ermon, S. (2020). *Denoising Diffusion Implicit Models*. ICLR 2021. arXiv:2010.02502
5. Heusel, M. et al. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*. NeurIPS 2017 (FID metric)
6. Salimans, T. et al. (2016). *Improved Techniques for Training GANs*. NeurIPS 2016 (Inception Score)
