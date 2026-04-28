# MNIST Generative Models

This repository implements the GenCV003 assignment: build both a `Variational Autoencoder (VAE)` and a `Denoising Diffusion Probabilistic Model (DDPM)` from scratch, train them on a public dataset, and compare their behavior.

The current project uses `MNIST` as the public dataset. It includes separate implementations for the VAE and DDPM, a shared dataset loader, and a simple evaluation helper.

## Project Structure

- `VAE/`
  - `train_vae.py`: training script for the VAE
  - `VAE.py`: encoder/decoder architecture and VAE loss function
  - `inference_vae.py`: inference script for generating images from the trained VAE
- `DDPM/`
  - `train_ddpm.py`: training script for the DDPM
  - `DDPM.py`: simple U-Net architecture and diffusion schedule
  - `inference_ddpm.py`: inference script for generating images from the trained DDPM
  - `denoising_demo.py`: demo script for the denoising process visualization
- `datasets.py`: shared MNIST dataloader utilities
- `evaluate.py`: summary helper for saved outputs
- `REPORT.md`: detailed academic report (Deliverable a)
- `GenCV003.pdf`: assignment brief and task description

## What this project does

- Implements a convolutional VAE with:
  - encoder conv layers
  - latent dimension `128`
  - decoder conv-transpose layers
  - reconstruction loss + KL divergence (`beta = 0.5`)
- Implements a DDPM with:
  - simple U-Net backbone
  - time embeddings
  - linear beta noise schedule (`1000` diffusion steps)
- Trains both models on MNIST using torchvision's download pipeline.

## MNIST preprocessing

- Input shape: `1 x 28 x 28`
- `VAE` uses `MNIST` normalized to `[0, 1]`
- `DDPM` uses `MNIST` normalized to `[-1, 1]`
- The dataset is downloaded automatically into the `data/` folder when training starts

## Requirements

```bash
pip install -r requirements.txt
```

**Or manually:**
```bash
pip install torch torchvision matplotlib tqdm scipy numpy Pillow
```

## How to run

### Train the VAE:
```bash
python3 VAE/train_vae.py
```

### Train the DDPM:
```bash
python3 DDPM/train_ddpm.py
```

### Run Comprehensive Evaluation:
After both models have been trained, generate a detailed benchmarking report:

```bash
python3 evaluate.py
```

This will:
- 📊 Extract training metrics from both models
- 🔍 Compute Inception Score and FID metrics
- 📝 Generate `BENCHMARKING_REPORT.txt` with comprehensive analysis
- 📈 Compare both models across multiple dimensions
- 💡 Provide conclusions and recommendations

## Output locations

- `VAE/output/checkpoints/`: VAE model checkpoints
- `VAE/output/images/`: VAE reconstruction and generated image grids
- `VAE/output/VAE_training.log`: VAE training log file
- `DDPM/output/checkpoints/`: DDPM model checkpoints
- `DDPM/output/images/`: DDPM sample grids
- `DDPM/output/DDPM_training.log`: DDPM training log file
- **`BENCHMARKING_REPORT.txt`**: Comprehensive comparison and analysis report

## Output Files

### VAE Outputs

**Generated Image:**
![VAE Generated Image](VAE/output/generated_image_vae.png)

**Training Curves:**
![VAE Training Curves](VAE/output/VAE%20Training%20Curves.png)

**Training Log:** `VAE/output/VAE_training.log`

### DDPM Outputs

**Generated Image:**
![DDPM Generated Image](DDPM/output/generated_image_ddpm.png)

**Training Curves:**
![DDPM Training Curves](DDPM/output/DDPM%20Training%20Curves.png)

**Denoising Process:**

<img src="DDPM/output/denoising_demo.gif" width="800"/>

**Training Log:** `DDPM/output/DDPM_training.log`

## How to Run Inference

### VAE Inference

Generate new images from random latent vectors (run from the `VAE/` directory):

```bash
cd VAE && python3 inference_vae.py
```

Or use the model programmatically from the project root:

```python
import torch
from VAE.VAE import SimpleVAE

# Load the trained model
model = SimpleVAE(latent_dim=128)
model.load_state_dict(torch.load('VAE/output/checkpoints/best_vae_model.pth'))
model.eval()

# Generate new images from random latent vectors
num_samples = 10
latent_dim = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Sample random latent vectors
z = torch.randn(num_samples, latent_dim, device=device)

# Decode to generate images
with torch.no_grad():
    generated_images = model.decode(z)

# The generated_images are in range [0, 1]
# You can save them using torchvision.utils.save_image
from torchvision.utils import save_image
save_image(generated_images, 'vae_generated.png', nrow=5)
```

**Reconstruct existing images:**

```python
from torchvision import transforms
from PIL import Image

# Load and preprocess an image
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

image = Image.open('your_image.png')
img_tensor = transform(image).unsqueeze(0).to(device)

# Encode and decode
with torch.no_grad():
    mu, logvar = model.encode(img_tensor)
    reconstructed = model.decode(model.reparameterize(mu, logvar))

save_image(reconstructed, 'vae_reconstructed.png')
```

### DDPM Inference

Generate new images using the diffusion sampling process (run from the `DDPM/` directory):

```bash
cd DDPM && python3 inference_ddpm.py
```

Or use the model programmatically from the project root:

```python
import torch
from DDPM.DDPM import SimpleUnet, linear_beta_schedule

# Load the trained model
model = SimpleUnet()
model.load_state_dict(torch.load('DDPM/output/checkpoints/best_ddpm_model.pth'))
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Diffusion parameters
T = 1000
betas = linear_beta_schedule(T).to(device)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, axis=0)

def get_val(vals, t, x_shape):
    batch_size = t.shape[0]
    out = vals.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

# Sample function (iterative denoising)
@torch.no_grad()
def sample_images(num_samples):
    model.eval()
    # Start from pure noise
    x = torch.randn((num_samples, 1, 28, 28), device=device)
    
    # Iteratively denoise from T to 0
    for i in reversed(range(0, T)):
        t = torch.full((num_samples,), i, dtype=torch.long, device=device)
        predicted_noise = model(x, t)
        alpha_t = get_val(alphas, t, x.shape)
        alpha_cumprod_t = get_val(alphas_cumprod, t, x.shape)
        beta_t = get_val(betas, t, x.shape)
        noise = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
        x = (1 / torch.sqrt(alpha_t)) * (
            x - ((1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise
        ) + torch.sqrt(beta_t) * noise
    
    return x

# Generate images
num_samples = 10
with torch.no_grad():
    generated_images = sample_images(num_samples)

# Normalize from [-1, 1] to [0, 1] for saving
generated_images = (generated_images + 1) / 2
generated_images = torch.clamp(generated_images, 0, 1)

from torchvision.utils import save_image
save_image(generated_images, 'ddpm_generated.png', nrow=5)
```

**Note:** DDPM inference is much slower than VAE because it requires 1000 denoising steps per image.

## Sample Generated Images

### VAE Sample Images (Random Selection)

![VAE Sample 1](samples/vae_epoch_10.png)
![VAE Sample 2](samples/vae_epoch_25.png)
![VAE Sample 3](samples/vae_epoch_50.png)
![VAE Sample 4](samples/vae_epoch_75.png)
![VAE Sample 5](samples/vae_epoch_100.png)

### DDPM Sample Images (Random Selection)

![DDPM Sample 1](samples/ddpm_epoch_10.png)
![DDPM Sample 2](samples/ddpm_epoch_25.png)
![DDPM Sample 3](samples/ddpm_epoch_35.png)
![DDPM Sample 4](samples/ddpm_epoch_45.png)
![DDPM Sample 5](samples/ddpm_epoch_50.png)

## Evaluation Features

The `evaluate.py` script provides:

### 📊 **Quantitative Metrics**
- **Inception Score (IS)**: Measures both quality and diversity of generated images
- **Fréchet Inception Distance (FID)**: Compares distribution of real vs generated images

### 📈 **Training Analysis**
- Extracts and plots training curves from log files
- Analyzes convergence behavior
- Compares training efficiency

### 🎨 **Qualitative Comparison**
- Diversity: Mode coverage and variation in outputs
- Realism: Sharpness and visual quality
- Consistency: Alignment with training distribution

### 💡 **Comparative Insights**
- Architectural differences
- Computational cost analysis
- Speed trade-offs
- Use case recommendations

## Comprehensive Report

After running `python3 evaluate.py`, check `BENCHMARKING_REPORT.txt` for:

1. **VAE Analysis** - Architecture, training metrics, performance
2. **DDPM Analysis** - Architecture, training metrics, performance  
3. **Comparative Analysis** - Side-by-side comparison
4. **Quantitative Metrics** - FID, IS, and other numerical scores
5. **Qualitative Assessment** - Visual quality evaluation
6. **Conclusions** - Key findings and recommendations

For a detailed guide, see [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)

## Key Differences

| Aspect | VAE | DDPM |
|--------|-----|------|
| **Training Speed** | ⚡⚡⚡ Fast | ⚡ Slower |
| **Inference Speed** | ⚡⚡⚡ Very Fast | 🐢 Very Slow |
| **Image Quality** | 🎨 Good | 🎨 Excellent |
| **Diversity** | 📊 Moderate | 📊 High |
| **Interpolation** | ✅ Native | ❌ Not Direct |
| **Computational Cost** | 💰 Low | 💰 High |

## Architecture Overview

### VAE (Variational Autoencoder)

![VAE Architecture](VAE/vae_model.jpg)

![VAE Loss & KL Divergence Equations](VAE/kld_equations.png)

- **Encoder**: 3 Conv layers (1→32→64→128)
- **Bottleneck**: Latent space (128 dimensions)
- **Decoder**: 3 ConvTranspose layers
- **Loss**: Reconstruction (MSE) + KL Divergence (β=0.5)
- **Inference**: Direct decoding from latent vector

### DDPM (Denoising Diffusion Probabilistic Model)

![DDPM Architecture](DDPM/ddpm_model.png)

![DDPM Equations](DDPM/ddpm_equations.png)

- **Architecture**: U-Net with skip connections
- **Time Embedding**: Sinusoidal positional encoding
- **Down path**: 2 DownBlocks (64→128→256) + initial Conv (1→64)
- **Up path**: 2 UpBlocks (256→128→64) + output Conv
- **Diffusion Steps**: 1000 with linear beta schedule
- **Inference**: Iterative denoising from pure noise

## Detailed Report

The full academic report documenting implementation steps, theoretical explanations, experimental results, and the fundamental difference between VAE and DDPM is available in [REPORT.md](REPORT.md).

This report satisfies Deliverable (a) of the GenCV003 assignment.

## Notes

- `datasets.py` is a shared helper used by both training scripts.
- `evaluate.py` generates `BENCHMARKING_REPORT.txt` with quantitative metrics.
- `REPORT.md` is the detailed academic report required by the assignment.
- The repository is aligned with the assignment in `GenCV003.pdf` and reflects the current code structure.
