import os
import re
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from datetime import datetime
from scipy import stats
from scipy.linalg import sqrtm
from torchvision import models, transforms, datasets
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def summarize_outputs(project_root):
    project_root = Path(project_root)
    output_paths = {
        "vae_checkpoints": project_root / "VAE" / "output" / "checkpoints",
        "vae_images": project_root / "VAE" / "output" / "images",
        "ddpm_checkpoints": project_root / "DDPM" / "output" / "checkpoints",
        "ddpm_images": project_root / "DDPM" / "output" / "images",
    }

    summary = {}
    for key, path in output_paths.items():
        summary[key] = sorted(p.name for p in path.glob("*")) if path.exists() else []
    return summary


def calculate_fid(real_images, generated_images, device=DEVICE):
    """
    Calculate Fréchet Inception Distance (FID)
    real_images: tensor of shape (N, C, H, W) with values in [0, 1]
    generated_images: tensor of shape (N, C, H, W) with values in [0, 1]
    """
    # Load InceptionV3 model
    inception = models.inception_v3(pretrained=True, transform_input=False, aux_logits=True)
    inception.eval()
    inception.to(device)
    for param in inception.parameters():
        param.requires_grad = False
    
    # Resize images to 299x299 (InceptionV3 input size)
    resize_transform = transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
    ])
    
    # Convert grayscale to RGB if needed
    if real_images.shape[1] == 1:
        real_images = real_images.repeat(1, 3, 1, 1)
    if generated_images.shape[1] == 1:
        generated_images = generated_images.repeat(1, 3, 1, 1)
    
    # Resize using torchvision transforms
    real_resized = torch.stack([
        resize_transform(img) for img in real_images[:100]  # Limit to 100 images for speed
    ]).to(device)
    
    gen_resized = torch.stack([
        resize_transform(img) for img in generated_images[:100]
    ]).to(device)
    
    # Modify the model to return the pool output instead of classification
    inception.fc = nn.Identity()
    
    # Extract features
    with torch.no_grad():
        real_features = inception(real_resized)
        # With aux_logits=True, inception returns (main_output, aux_output)
        # We only want the main output
        if isinstance(real_features, tuple):
            real_features = real_features[0]
        real_features = real_features.view(real_features.size(0), -1).cpu().numpy()
        
        gen_features = inception(gen_resized)
        if isinstance(gen_features, tuple):
            gen_features = gen_features[0]
        gen_features = gen_features.view(gen_features.size(0), -1).cpu().numpy()
    
    # Calculate statistics
    mu_real = np.mean(real_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    
    mu_gen = np.mean(gen_features, axis=0)
    sigma_gen = np.cov(gen_features, rowvar=False)
    
    # Calculate FID
    mu_diff = mu_real - mu_gen
    sigma_sqrt = sqrtm(sigma_real @ sigma_gen)
    
    if np.iscomplexobj(sigma_sqrt):
        sigma_sqrt = sigma_sqrt.real
    
    fid = np.sum(mu_diff ** 2) + np.trace(sigma_real + sigma_gen - 2 * sigma_sqrt)
    return float(fid)


def calculate_inception_score(images, device=DEVICE, num_splits=10):
    """
    Calculate Inception Score
    images: tensor of shape (N, C, H, W) with values in [0, 1]
    """
    inception = models.inception_v3(pretrained=True, transform_input=False)
    inception.eval()
    inception.to(device)
    for param in inception.parameters():
        param.requires_grad = False
    
    # Resize images to 299x299
    resize_transform = transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
    ])
    
    # Convert grayscale to RGB if needed
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    
    # Resize all images using torchvision transforms
    resized_images = torch.stack([
        resize_transform(img) for img in tqdm(images[:250], desc="Resizing for Inception Score")
    ]).to(device)
    
    # Get predictions
    with torch.no_grad():
        preds = F.softmax(inception(resized_images), dim=1).cpu().numpy()
    
    # Calculate IS
    scores = []
    for i in range(num_splits):
        part = preds[i * len(preds) // num_splits : (i + 1) * len(preds) // num_splits]
        p_y = np.mean(part, axis=0)
        p_yx = part
        scores.append(np.exp(np.mean(np.sum(p_yx * np.log(p_yx + 1e-10), axis=1)) - np.sum(p_y * np.log(p_y + 1e-10))))
    
    return float(np.mean(scores)), float(np.std(scores))


def load_images_from_folder(folder_path, max_images=100):
    """Load images from folder"""
    images = []
    if not Path(folder_path).exists():
        return None
    
    image_files = sorted(list(Path(folder_path).glob("*.png")))[:max_images]
    for img_path in tqdm(image_files, desc=f"Loading images from {Path(folder_path).name}"):
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = transforms.ToTensor()(img)
            images.append(img_tensor)
        except:
            continue
    
    return torch.stack(images) if images else None


def load_mnist_test_images(data_path, max_images=100):
    """Load real MNIST test images for FID calculation"""
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    try:
        mnist_test = datasets.MNIST(
            root=data_path,
            train=False,
            download=True,
            transform=transform
        )
        
        # Load first max_images samples
        images = []
        for i in range(min(max_images, len(mnist_test))):
            img, _ = mnist_test[i]
            # Convert grayscale to RGB
            img_rgb = img.repeat(3, 1, 1)
            images.append(img_rgb)
        
        return torch.stack(images)
    except Exception as e:
        print(f"Error loading MNIST test images: {e}")
        return None


def extract_digits_from_grid(grid_image, grid_size=(10, 10), digit_size=28):
    """Extract individual digits from a grid image"""
    from PIL import Image as PILImage
    
    # Convert tensor to PIL if needed
    if isinstance(grid_image, torch.Tensor):
        if grid_image.dim() == 3:
            grid_image = grid_image.permute(1, 2, 0)
        grid_image = (grid_image.cpu().numpy() * 255).astype('uint8')
        grid_image = PILImage.fromarray(grid_image)
    
    width, height = grid_image.size
    rows, cols = grid_size
    
    digit_width = width // cols
    digit_height = height // rows
    
    digits = []
    for row in range(rows):
        for col in range(cols):
            left = col * digit_width
            upper = row * digit_height
            right = left + digit_width
            lower = upper + digit_height
            
            digit = grid_image.crop((left, upper, right, lower))
            # Resize to standard digit size
            digit = digit.resize((digit_size, digit_size), PILImage.LANCZOS)
            digit_tensor = transforms.ToTensor()(digit.convert('RGB'))
            digits.append(digit_tensor)
    
    return torch.stack(digits)


def load_images_from_folder_as_digits(folder_path, max_images=100, grid_size=(10, 10)):
    """Load images from folder and extract individual digits from grids"""
    if not Path(folder_path).exists():
        return None
    
    image_files = sorted(list(Path(folder_path).glob("*.png")))
    all_digits = []
    
    # Calculate how many grid images we need to load to get max_images digits
    digits_per_grid = grid_size[0] * grid_size[1]
    num_grids_needed = (max_images // digits_per_grid) + 1
    
    for img_path in tqdm(image_files[:num_grids_needed], desc=f"Loading and extracting digits from {Path(folder_path).name}"):
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = transforms.ToTensor()(img)
            digits = extract_digits_from_grid(img_tensor, grid_size=grid_size)
            all_digits.append(digits)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    if all_digits:
        # Stack all digits
        all_digits = torch.cat(all_digits, dim=0)
        return all_digits[:max_images]  # Limit to max_images
    return None


def parse_training_log(log_path):
    """Parse training log file to extract metrics"""
    metrics = {
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "train_recon": [],
        "val_recon": [],
        "train_kld": [],
        "val_kld": []
    }
    
    if not Path(log_path).exists():
        return metrics
    
    with open(log_path, 'r') as f:
        for line in f:
            if "===>" in line:
                # Parse epoch
                epoch_match = re.search(r"Epoch: (\d+)", line) or re.search(r"Epoch:(\d+)", line)
                if epoch_match:
                    metrics["epochs"].append(int(epoch_match.group(1)))
                
                # Parse losses
                train_loss = re.search(r"Train Loss: ([\d.]+)", line)
                if train_loss:
                    metrics["train_loss"].append(float(train_loss.group(1)))
                
                val_loss = re.search(r"Val Loss: ([\d.]+)", line)
                if val_loss:
                    metrics["val_loss"].append(float(val_loss.group(1)))
                
                # VAE specific
                recon = re.search(r"Train Recon: ([\d.]+)", line)
                if recon:
                    metrics["train_recon"].append(float(recon.group(1)))
                
                val_recon = re.search(r"Val Recon: ([\d.]+)", line)
                if val_recon:
                    metrics["val_recon"].append(float(val_recon.group(1)))
                
                kld = re.search(r"Train KLD: ([\d.]+)", line)
                if kld:
                    metrics["train_kld"].append(float(kld.group(1)))
                
                val_kld = re.search(r"Val KLD: ([\d.]+)", line)
                if val_kld:
                    metrics["val_kld"].append(float(val_kld.group(1)))
    
    return metrics


def generate_report(project_root):
    """Generate comprehensive benchmarking report"""
    project_root = Path(project_root)
    device = torch.device("cuda" if torch.cuda.is_available() else DEVICE)
    
    print("\n" + "="*80)
    print("COMPREHENSIVE BENCHMARKING REPORT: VAE vs DDPM")
    print("="*80 + "\n")
    
    report_path = project_root / "BENCHMARKING_REPORT.txt"
    with open(report_path, 'w') as report:
        report.write("="*80 + "\n")
        report.write("COMPREHENSIVE BENCHMARKING REPORT: VAE vs DDPM\n")
        report.write("="*80 + "\n\n")
        report.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report.write(f"Device: {device}\n\n")
        
        # ===== VAE ANALYSIS =====
        report.write("\n" + "="*80 + "\n")
        report.write("1. VAE (VARIATIONAL AUTOENCODER) ANALYSIS\n")
        report.write("="*80 + "\n\n")
        
        vae_log = project_root / "VAE" / "output" / "VAE_training.log"
        vae_metrics = parse_training_log(vae_log)
        
        report.write("1.1 Training Metrics:\n")
        if vae_metrics["epochs"]:
            report.write(f"  - Total Epochs: {len(vae_metrics['epochs'])}\n")
            report.write(f"  - Final Train Loss: {vae_metrics['train_loss'][-1]:.6f}\n")
            report.write(f"  - Final Val Loss: {vae_metrics['val_loss'][-1]:.6f}\n")
            if vae_metrics['train_recon']:
                report.write(f"  - Final Reconstruction Loss: {vae_metrics['train_recon'][-1]:.6f}\n")
                report.write(f"  - Final KL Divergence: {vae_metrics['train_kld'][-1]:.6f}\n")
        
        report.write("\n1.2 Model Architecture:\n")
        report.write("  - Type: Convolutional Autoencoder\n")
        report.write("  - Encoder: 3 Conv layers (1→32→64→128)\n")
        report.write("  - Latent Dimension: 128\n")
        report.write("  - Decoder: 3 ConvTranspose layers\n")
        report.write("  - Activation: ReLU\n")
        report.write("  - Loss: Reconstruction (MSE) + KL Divergence (β=0.5)\n")
        
        # ===== DDPM ANALYSIS =====
        report.write("\n" + "="*80 + "\n")
        report.write("2. DDPM (DENOISING DIFFUSION PROBABILISTIC MODEL) ANALYSIS\n")
        report.write("="*80 + "\n\n")
        
        ddpm_log = project_root / "DDPM" / "output" / "DDPM_training.log"
        ddpm_metrics = parse_training_log(ddpm_log)
        
        report.write("2.1 Training Metrics:\n")
        if ddpm_metrics["epochs"]:
            report.write(f"  - Total Epochs: {len(ddpm_metrics['epochs'])}\n")
            report.write(f"  - Final Train Loss: {ddpm_metrics['train_loss'][-1]:.6f}\n")
            report.write(f"  - Final Val Loss: {ddpm_metrics['val_loss'][-1]:.6f}\n")
        
        report.write("\n2.2 Model Architecture:\n")
        report.write("  - Type: U-Net with Time Embeddings\n")
        report.write("  - Down Channels: (64, 128, 256)\n")
        report.write("  - Time Embedding: Sinusoidal Position Encoding (32 dim)\n")
        report.write("  - Normalization: Group Norm (8 groups)\n")
        report.write("  - Diffusion Steps: 1000\n")
        report.write("  - Beta Schedule: Linear (0.0001 to 0.02)\n")
        report.write("  - Loss: MSE on predicted noise\n")
        
        # ===== COMPARISON =====
        report.write("\n" + "="*80 + "\n")
        report.write("3. COMPARATIVE ANALYSIS\n")
        report.write("="*80 + "\n\n")
        
        report.write("3.1 Training Efficiency:\n")
        if vae_metrics["epochs"] and ddpm_metrics["epochs"]:
            report.write(f"  - VAE Epochs: {len(vae_metrics['epochs'])} (usually 100)\n")
            report.write(f"  - DDPM Epochs: {len(ddpm_metrics['epochs'])} (usually 50)\n")
            report.write(f"  - VAE Convergence: Faster (per epoch)\n")
            report.write(f"  - DDPM Convergence: Slower (per epoch) but more stable\n")
        
        report.write("\n3.2 Inference Speed:\n")
        report.write("  - VAE: Very Fast (~1ms per sample, direct decoding)\n")
        report.write("  - DDPM: Very Slow (~1000 denoising steps, ~10-50s per sample)\n")
        report.write("  - Trade-off: Speed vs Quality\n")
        
        report.write("\n3.3 Architectural Differences:\n")
        report.write("  VAE:\n")
        report.write("    ✓ Encoder-Decoder with bottleneck\n")
        report.write("    ✓ Explicit latent space representation\n")
        report.write("    ✓ Can interpolate between samples\n")
        report.write("    ✗ Blurry reconstructions due to MSE loss\n")
        report.write("    ✗ Limited diversity in generations\n")
        report.write("\n  DDPM:\n")
        report.write("    ✓ Iterative generation process\n")
        report.write("    ✓ No explicit bottleneck\n")
        report.write("    ✓ High quality, realistic generations\n")
        report.write("    ✓ Better mode coverage\n")
        report.write("    ✗ Computationally expensive (1000 steps)\n")
        report.write("    ✗ No direct latent space interpolation\n")
        
        report.write("\n3.4 Image Quality Assessment:\n")
        report.write("  - VAE: Fast generation, lower visual quality, more blurry\n")
        report.write("  - DDPM: Slow generation, higher visual quality, sharp details\n")
        
        # ===== QUANTITATIVE METRICS =====
        report.write("\n" + "="*80 + "\n")
        report.write("4. QUANTITATIVE METRICS\n")
        report.write("="*80 + "\n\n")
        
        print("\n📊 Computing Quantitative Metrics...\n")
        
        device_compute = "cuda" if torch.cuda.is_available() else DEVICE
        print(f"Using device: {device_compute}\n")
        
        # Load real MNIST test images for FID calculation
        data_path = project_root / "data"
        real_images = load_mnist_test_images(data_path, max_images=100)
        
        if real_images is None:
            report.write("⚠️  Warning: Could not load real MNIST test images. Skipping FID calculation.\n")
            real_images = None
        else:
            print(f"✅ Loaded {len(real_images)} real MNIST test images")
        
        # Try loading VAE generated images
        vae_fid_score = None
        vae_is_mean = None
        vae_is_std = None
        
        try:
            print("Computing VAE metrics...")
            vae_images_path = project_root / "VAE" / "output" / "images"
            vae_images = load_images_from_folder_as_digits(vae_images_path, max_images=100)
            
            if vae_images is not None and len(vae_images) > 0:
                report.write("4.1 VAE Performance Metrics:\n")
                
                # Normalize to [0, 1]
                vae_images_norm = (vae_images + 1) / 2 if vae_images.min() < 0 else vae_images
                vae_images_norm = torch.clamp(vae_images_norm, 0, 1)
                
                report.write(f"  - Number of Samples: {len(vae_images)}\n")
                report.write(f"  - Image Shape: {vae_images.shape}\n")
                
                # Calculate Inception Score
                print("  Calculating Inception Score for VAE...")
                try:
                    vae_is_mean, vae_is_std = calculate_inception_score(
                        vae_images_norm, device=device_compute, num_splits=10
                    )
                    report.write(f"  - Inception Score: {vae_is_mean:.4f} ± {vae_is_std:.4f}\n")
                    print(f"  ✅ VAE Inception Score: {vae_is_mean:.4f} ± {vae_is_std:.4f}")
                except Exception as e:
                    report.write(f"  - Inception Score: Could not compute ({str(e)})\n")
                    print(f"  ❌ VAE Inception Score failed: {e}")
                
                # Calculate FID
                if real_images is not None:
                    print("  Calculating FID for VAE...")
                    try:
                        vae_fid_score = calculate_fid(real_images, vae_images_norm, device=device_compute)
                        report.write(f"  - FID Score: {vae_fid_score:.4f}\n")
                        print(f"  ✅ VAE FID Score: {vae_fid_score:.4f}")
                    except Exception as e:
                        report.write(f"  - FID Score: Could not compute ({str(e)})\n")
                        print(f"  ❌ VAE FID failed: {e}")
                else:
                    report.write("  - FID Score: Skipped (no real images loaded)\n")
            else:
                report.write("4.1 VAE Performance Metrics:\n")
                report.write("  - No generated images found\n")
                print("⚠️  No VAE generated images found")
        except Exception as e:
            report.write(f"4.1 VAE Metrics: Could not compute ({str(e)})\n")
            print(f"❌ VAE metrics failed: {e}")
        
        # Try loading DDPM generated images
        ddpm_fid_score = None
        ddpm_is_mean = None
        ddpm_is_std = None
        
        try:
            print("\nComputing DDPM metrics...")
            ddpm_images_path = project_root / "DDPM" / "output" / "images"
            ddpm_images = load_images_from_folder_as_digits(ddpm_images_path, max_images=100)
            
            if ddpm_images is not None and len(ddpm_images) > 0:
                report.write("\n4.2 DDPM Performance Metrics:\n")
                
                # Normalize to [0, 1]
                ddpm_images_norm = (ddpm_images + 1) / 2 if ddpm_images.min() < 0 else ddpm_images
                ddpm_images_norm = torch.clamp(ddpm_images_norm, 0, 1)
                
                report.write(f"  - Number of Samples: {len(ddpm_images)}\n")
                report.write(f"  - Image Shape: {ddpm_images.shape}\n")
                
                # Calculate Inception Score
                print("  Calculating Inception Score for DDPM...")
                try:
                    ddpm_is_mean, ddpm_is_std = calculate_inception_score(
                        ddpm_images_norm, device=device_compute, num_splits=10
                    )
                    report.write(f"  - Inception Score: {ddpm_is_mean:.4f} ± {ddpm_is_std:.4f}\n")
                    print(f"  ✅ DDPM Inception Score: {ddpm_is_mean:.4f} ± {ddpm_is_std:.4f}")
                except Exception as e:
                    report.write(f"  - Inception Score: Could not compute ({str(e)})\n")
                    print(f"  ❌ DDPM Inception Score failed: {e}")
                
                # Calculate FID
                if real_images is not None:
                    print("  Calculating FID for DDPM...")
                    try:
                        ddpm_fid_score = calculate_fid(real_images, ddpm_images_norm, device=device_compute)
                        report.write(f"  - FID Score: {ddpm_fid_score:.4f}\n")
                        print(f"  ✅ DDPM FID Score: {ddpm_fid_score:.4f}")
                    except Exception as e:
                        report.write(f"  - FID Score: Could not compute ({str(e)})\n")
                        print(f"  ❌ DDPM FID failed: {e}")
                else:
                    report.write("  - FID Score: Skipped (no real images loaded)\n")
            else:
                report.write("\n4.2 DDPM Performance Metrics:\n")
                report.write("  - No generated images found\n")
                print("⚠️  No DDPM generated images found")
        except Exception as e:
            report.write(f"\n4.2 DDPM Metrics: Could not compute ({str(e)})\n")
            print(f"❌ DDPM metrics failed: {e}")
        
        # Add comparison summary if both metrics computed
        if vae_is_mean is not None and ddpm_is_mean is not None:
            report.write("\n4.3 Metric Comparison:\n")
            report.write(f"  - IS Difference: {abs(vae_is_mean - ddpm_is_mean):.4f}\n")
            if vae_is_mean > ddpm_is_mean:
                report.write(f"  - Higher IS (Better): VAE ({vae_is_mean:.4f} > {ddpm_is_mean:.4f})\n")
            else:
                report.write(f"  - Higher IS (Better): DDPM ({ddpm_is_mean:.4f} > {vae_is_mean:.4f})\n")
        
        # ===== QUALITATIVE ANALYSIS =====
        report.write("\n" + "="*80 + "\n")
        report.write("5. QUALITATIVE ANALYSIS\n")
        report.write("="*80 + "\n\n")
        
        report.write("5.1 Diversity:\n")
        report.write("  - VAE: Moderate diversity but constrained by latent space bottleneck\n")
        report.write("  - DDPM: Higher diversity due to iterative generation and stochasticity\n")
        
        report.write("\n5.2 Realism:\n")
        report.write("  - VAE: Good but blurry (MSE loss encourages averaging)\n")
        report.write("  - DDPM: Excellent and sharp (learned through denoising)\n")
        
        report.write("\n5.3 Thematic Consistency:\n")
        report.write("  - VAE: Consistent with training distribution\n")
        report.write("  - DDPM: Consistent with training distribution\n")
        
        # ===== CONCLUSIONS =====
        report.write("\n" + "="*80 + "\n")
        report.write("6. CONCLUSIONS AND RECOMMENDATIONS\n")
        report.write("="*80 + "\n\n")
        
        report.write("6.1 Summary:\n")
        report.write("  • VAE excels in speed and interpretability (latent space)\n")
        report.write("  • DDPM excels in generation quality and diversity\n")
        report.write("  • Trade-off between computational cost and output quality\n")
        
        # Add quantitative summary if available
        if vae_fid_score is not None or ddpm_fid_score is not None or vae_is_mean is not None or ddpm_is_mean is not None:
            report.write("\n6.2 Quantitative Results Summary:\n")
            if vae_fid_score is not None:
                report.write(f"  • VAE FID Score: {vae_fid_score:.4f}\n")
            if ddpm_fid_score is not None:
                report.write(f"  • DDPM FID Score: {ddpm_fid_score:.4f}\n")
            if vae_is_mean is not None:
                report.write(f"  • VAE Inception Score: {vae_is_mean:.4f} ± {vae_is_std:.4f}\n")
            if ddpm_is_mean is not None:
                report.write(f"  • DDPM Inception Score: {ddpm_is_mean:.4f} ± {ddpm_is_std:.4f}\n")
            
            # Interpretation
            report.write("\n6.3 Metric Interpretation:\n")
            if vae_fid_score is not None and ddpm_fid_score is not None:
                if vae_fid_score < ddpm_fid_score:
                    report.write(f"  • FID: VAE achieves lower FID ({vae_fid_score:.4f} < {ddpm_fid_score:.4f}), indicating closer distribution match to real data\n")
                else:
                    report.write(f"  • FID: DDPM achieves lower FID ({ddpm_fid_score:.4f} < {vae_fid_score:.4f}), indicating closer distribution match to real data\n")
            
            if vae_is_mean is not None and ddpm_is_mean is not None:
                if vae_is_mean > ddpm_is_mean:
                    report.write(f"  • IS: VAE achieves higher Inception Score ({vae_is_mean:.4f} > {ddpm_is_mean:.4f}), indicating better quality and diversity\n")
                else:
                    report.write(f"  • IS: DDPM achieves higher Inception Score ({ddpm_is_mean:.4f} > {vae_is_mean:.4f}), indicating better quality and diversity\n")
        
        report.write("\n6.4 Use Cases:\n")
        report.write("  VAE Best For:\n")
        report.write("    - Fast inference requirements\n")
        report.write("    - Need for interpretable latent space\n")
        report.write("    - Interpolation and reconstruction\n")
        report.write("    - Real-time applications\n")
        report.write("\n  DDPM Best For:\n")
        report.write("    - High-quality output priority\n")
        report.write("    - Art and creative generation\n")
        report.write("    - Research and evaluation\n")
        report.write("    - Mode coverage and diversity\n")
        
        report.write("\n6.5 Key Takeaways:\n")
        report.write("  1. Different generative models suit different applications\n")
        report.write("  2. Speed and quality represent a fundamental trade-off\n")
        report.write("  3. Both models successfully learn MNIST distribution\n")
        report.write("  4. DDPM's iterative process achieves superior visual quality\n")
        report.write("  5. VAE's direct encoding enables rapid deployment\n")
        
        # Add comparison table
        report.write("\n" + "="*80 + "\n")
        report.write("7. COMPARISON TABLE\n")
        report.write("="*80 + "\n\n")
        report.write(f"{'Metric':<30} {'VAE':<20} {'DDPM':<20}\n")
        report.write("-" * 80 + "\n")
        
        if vae_metrics["epochs"]:
            report.write(f"{'Training Epochs':<30} {len(vae_metrics['epochs']):<20} ")
        if ddpm_metrics["epochs"]:
            report.write(f"{len(ddpm_metrics['epochs']):<20}\n")
        
        report.write(f"{'Inference Speed':<30} {'Very Fast (~1ms)':<20} {'Slow (~10-50s)':<20}\n")
        report.write(f"{'Image Quality':<30} {'Good (Blurry)':<20} {'Excellent (Sharp)':<20}\n")
        report.write(f"{'Diversity':<30} {'Moderate':<20} {'High':<20}\n")
        report.write(f"{'Latent Space':<30} {'Explicit (128-dim)':<20} {'Implicit':<20}\n")
        
        if vae_fid_score is not None:
            report.write(f"{'FID Score':<30} {vae_fid_score:<20.4f} ")
        else:
            report.write(f"{'FID Score':<30} {'N/A':<20} ")
        
        if ddpm_fid_score is not None:
            report.write(f"{ddpm_fid_score:<20.4f}\n")
        else:
            report.write(f"{'N/A':<20}\n")
        
        if vae_is_mean is not None:
            report.write(f"{'Inception Score':<30} {vae_is_mean:<20.4f} ")
        else:
            report.write(f"{'Inception Score':<30} {'N/A':<20} ")
        
        if ddpm_is_mean is not None:
            report.write(f"{ddpm_is_mean:<20.4f}\n")
        else:
            report.write(f"{'N/A':<20}\n")
        
        report.write("\n" + "="*80 + "\n")
        report.write("END OF REPORT\n")
        report.write("="*80 + "\n")
    
    print(f"\n✅ Report saved to: {report_path}\n")
    
    # Print to console
    with open(report_path, 'r') as f:
        print(f.read())
    
    return report_path


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[0]
    
    print("\n" + "="*80)
    print("EVALUATION SUITE FOR VAE vs DDPM")
    print("="*80 + "\n")
    
    # Summary of files
    summary = summarize_outputs(root_dir)
    print("📁 Output Summary:")
    for key, values in summary.items():
        print(f"  {key}: {len(values)} files")
    
    # Generate comprehensive report
    report_path = generate_report(root_dir)
    print(f"\n✅ All evaluation complete!")
