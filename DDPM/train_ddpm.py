import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision.utils import make_grid
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from DDPM.DDPM import SimpleUnet, linear_beta_schedule
from datasets import create_mnist_dataloaders


torch.backends.cudnn.benchmark = True

BATCH_SIZE = 256
EPOCHS = 50
LEARNING_RATE = 2e-4
T = 1000
NUM_WORKERS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = os.path.join(CURRENT_DIR, "output")
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_PATH = os.path.join(OUTPUT_DIR, "DDPM_training.log")
DATA_DIR = os.path.join(ROOT_DIR, "data")


def save_ddpm_grid(real_imgs, gen_imgs, denoising_imgs, epoch, num_images=10):
    all_imgs = torch.cat([real_imgs[:num_images], denoising_imgs[:num_images], gen_imgs[:num_images]], dim=0)
    all_imgs = (all_imgs + 1) / 2.0
    all_imgs = torch.clamp(all_imgs, 0.0, 1.0)
    grid = make_grid(all_imgs, nrow=num_images)
    grid_np = grid.permute(1, 2, 0).cpu().numpy()

    plt.figure(figsize=(num_images * 2, 6))
    plt.imshow(grid_np)
    plt.axis("off")
    plt.title(f"DDPM Epoch {epoch} | Top: Real | Middle: Denoised | Bottom: Generated")
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, f"epoch_{epoch}.png"))
    plt.close()


def main():
    print(f"Using device: {DEVICE}")

    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    logging.basicConfig(
        filename=LOG_PATH,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logging.info("Started DDPM Training")

    train_loader, test_loader = create_mnist_dataloaders(
        data_root=DATA_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        normalize_to_neg_one=True,
        persistent_workers=True,
    )

    model = SimpleUnet().to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"DDPM Model Parameters: {total_params:,}")
    logging.info("DDPM Model Parameters: %s", f"{total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    betas = linear_beta_schedule(T).to(DEVICE)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    def get_val(vals, t, x_shape):
        batch_size = t.shape[0]
        out = vals.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def forward_diffusion_sample(x_0, t):
        noise = torch.randn_like(x_0)
        sqrt_alphas_cumprod_t = get_val(sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alphas_cumprod_t = get_val(sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise, noise

    @torch.no_grad()
    def sample_images(num_samples):
        model.eval()
        x = torch.randn((num_samples, 1, 28, 28), device=DEVICE)
        for i in reversed(range(0, T)):
            t = torch.full((num_samples,), i, dtype=torch.long, device=DEVICE)
            predicted_noise = model(x, t)
            alpha_t = get_val(alphas, t, x.shape)
            alpha_cumprod_t = get_val(alphas_cumprod, t, x.shape)
            beta_t = get_val(betas, t, x.shape)
            noise = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            x = (1 / torch.sqrt(alpha_t)) * (
                x - ((1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise
            ) + torch.sqrt(beta_t) * noise
        model.train()
        return x

    @torch.no_grad()
    def denoise_images(real_imgs, t_start=500):
        model.eval()
        x = real_imgs.clone()
        # Add noise at t_start
        t = torch.full((x.size(0),), t_start, dtype=torch.long, device=DEVICE)
        noise = torch.randn_like(x)
        sqrt_alphas_cumprod_t = get_val(sqrt_alphas_cumprod, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = get_val(sqrt_one_minus_alphas_cumprod, t, x.shape)
        x = sqrt_alphas_cumprod_t * x + sqrt_one_minus_alphas_cumprod_t * noise
        # Denoise from t_start to 0
        for i in reversed(range(0, t_start)):
            t = torch.full((x.size(0),), i, dtype=torch.long, device=DEVICE)
            predicted_noise = model(x, t)
            alpha_t = get_val(alphas, t, x.shape)
            alpha_cumprod_t = get_val(alphas_cumprod, t, x.shape)
            beta_t = get_val(betas, t, x.shape)
            noise = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            x = (1 / torch.sqrt(alpha_t)) * (
                x - ((1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise
            ) + torch.sqrt(beta_t) * noise
        model.train()
        return x

    best_loss = float("inf")
    start_epoch = 1
    checkpoint_path = os.path.join(CHECKPOINTS_DIR, "best_ddpm_model.pth")

    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint {checkpoint_path}...")
        try:
            try:
                checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
            except TypeError:
                checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
            model.load_state_dict(checkpoint)
            if os.path.exists(LOG_PATH):
                with open(LOG_PATH, "r", encoding="utf-8") as file:
                    lines = file.readlines()
                for line in reversed(lines):
                    if "New best model saved with Val loss" in line:
                        best_loss = float(line.strip().split()[-1])
                        break
                for line in reversed(lines):
                    if "====> DDPM Epoch:" in line:
                        last_epoch_str = line.split("====> DDPM Epoch:")[1].split("Train Loss:")[0].strip()
                        start_epoch = int(last_epoch_str) + 1
                        break
            print(f"Resuming from epoch {start_epoch} with best loss {best_loss:.4f}")
            logging.info("Resuming from epoch %s with best loss %.4f", start_epoch, best_loss)
        except Exception as exc:
            print(f"Failed to resume from checkpoint: {exc}")

    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"DDPM Epoch {epoch}/{EPOCHS}")

        for data, _ in pbar:
            data = data.to(DEVICE)
            t = torch.randint(0, T, (data.size(0),), device=DEVICE).long()
            x_noisy, noise = forward_diffusion_sample(data, t)
            optimizer.zero_grad(set_to_none=True)
            noise_pred = model(x_noisy, t)
            loss = F.mse_loss(noise_pred, noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        avg_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data, _ in test_loader:
                data = data.to(DEVICE)
                t = torch.randint(0, T, (data.size(0),), device=DEVICE).long()
                x_noisy, noise = forward_diffusion_sample(data, t)
                noise_pred = model(x_noisy, t)
                val_loss += F.mse_loss(noise_pred, noise).item()
        avg_val_loss = val_loss / len(test_loader)
        model.train()

        log_msg = f"====> DDPM Epoch: {epoch} Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f}"
        print(log_msg)
        logging.info(log_msg)

        sampled_imgs = sample_images(10)
        real_data, _ = next(iter(test_loader))
        real_data = real_data.to(DEVICE)
        denoising_imgs = denoise_images(real_data[:10])
        save_ddpm_grid(real_data.cpu(), denoising_imgs.cpu(), sampled_imgs.cpu(), epoch)

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), checkpoint_path)
            logging.info("New best model saved with Val loss %.4f", best_loss)

        if epoch % 10 == 0:
            torch.save(model.state_dict(), os.path.join(CHECKPOINTS_DIR, f"epoch_{epoch}.pth"))

    print("Training finished!")
    logging.info("Training finished!")

    # Plot training curves from log
    import re
    epochs = []
    train_losses = []
    val_losses = []

    with open(LOG_PATH, 'r') as f:
        for line in f:
            if "====> DDPM Epoch:" in line:
                epoch_match = re.search(r"====> DDPM Epoch: (\d+)", line)
                if epoch_match:
                    epoch = int(epoch_match.group(1))
                    epochs.append(epoch)
                
                train_match = re.search(r"Train Loss: ([\d.]+)", line)
                val_match = re.search(r"Val Loss: ([\d.]+)", line)
                
                if train_match:
                    train_losses.append(float(train_match.group(1)))
                if val_match:
                    val_losses.append(float(val_match.group(1)))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, train_losses, label='Train', color='blue')
    ax.plot(epochs, val_losses, label='Val', color='red')
    ax.set_title('DDPM Total Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "DDPM Training Curves.png")
    plt.savefig(plot_path, dpi=300)
    print(f"Training curves saved to {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()
