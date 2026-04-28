import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torchvision.utils import make_grid
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from datasets import create_mnist_dataloaders
from VAE.VAE import SimpleVAE, loss_function


BATCH_SIZE = 256
EPOCHS = 100
LEARNING_RATE = 1e-3
LATENT_DIM = 128
NUM_WORKERS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = os.path.join(CURRENT_DIR, "output")
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_PATH = os.path.join(OUTPUT_DIR, "VAE_training.log")
DATA_DIR = os.path.join(ROOT_DIR, "data")


def save_image_grid(real_imgs, recon_imgs, gen_imgs, epoch, num_images=10):
    all_imgs = torch.cat(
        [real_imgs[:num_images], recon_imgs[:num_images], gen_imgs[:num_images]], dim=0
    )
    grid = make_grid(all_imgs, nrow=num_images, normalize=False)
    grid_np = grid.permute(1, 2, 0).cpu().numpy()

    plt.figure(figsize=(num_images * 2, 6))
    plt.imshow(grid_np)
    plt.axis("off")
    plt.title(f"Epoch {epoch} | Top: Real | Middle: Reconstructed | Bottom: Generated")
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
    logging.info("Started VAE Training")

    train_loader, test_loader = create_mnist_dataloaders(
        data_root=DATA_DIR,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        normalize_to_neg_one=False,
    )

    model = SimpleVAE(latent_dim=LATENT_DIM).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"VAE Model Parameters: {total_params:,}")
    logging.info("VAE Model Parameters: %s", f"{total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_loss = float("inf")
    start_epoch = 1
    checkpoint_path = os.path.join(CHECKPOINTS_DIR, "best_vae_model.pth")

    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint {checkpoint_path}...")
        try:
            model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
            if os.path.exists(LOG_PATH):
                with open(LOG_PATH, "r", encoding="utf-8") as file:
                    lines = file.readlines()
                for line in reversed(lines):
                    if "New best model saved with Val loss" in line:
                        best_loss = float(line.strip().split()[-1])
                        break
                for line in reversed(lines):
                    if "====> VAE Epoch:" in line:
                        last_epoch_str = line.split("====> VAE Epoch:")[1].split("Train Loss:")[0].strip()
                        start_epoch = int(last_epoch_str) + 1
                        break
            print(f"Resuming from epoch {start_epoch} with best loss {best_loss:.4f}")
            logging.info("Resuming from epoch %s with best loss %.4f", start_epoch, best_loss)
        except Exception as exc:
            print(f"Failed to resume from checkpoint: {exc}")

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_recon_loss = 0.0
        train_kld = 0.0
        pbar = tqdm(train_loader, desc=f"VAE Epoch {epoch}/{EPOCHS}")

        for data, _ in pbar:
            data = data.to(DEVICE)
            optimizer.zero_grad()
            recon_batch, mu, logvar = model(data)
            loss, recon_loss, kld = loss_function(recon_batch, data, mu, logvar)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_recon_loss += recon_loss.item()
            train_kld += kld.item()
            pbar.set_postfix({"Loss": f"{loss.item() / len(data):.4f}"})

        avg_loss = train_loss / len(train_loader.dataset)
        avg_recon_loss = train_recon_loss / len(train_loader.dataset)
        avg_kld = train_kld / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_recon_loss = 0.0
        val_kld = 0.0
        with torch.no_grad():
            for data, _ in test_loader:
                data = data.to(DEVICE)
                recon_batch, mu, logvar = model(data)
                loss, recon_loss, kld = loss_function(recon_batch, data, mu, logvar)
                val_loss += loss.item()
                val_recon_loss += recon_loss.item()
                val_kld += kld.item()

        avg_val_loss = val_loss / len(test_loader.dataset)
        avg_val_recon_loss = val_recon_loss / len(test_loader.dataset)
        avg_val_kld = val_kld / len(test_loader.dataset)
        log_msg = f"====> VAE Epoch: {epoch} Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Train Recon: {avg_recon_loss:.4f} | Val Recon: {avg_val_recon_loss:.4f} | Train KLD: {avg_kld:.4f} | Val KLD: {avg_val_kld:.4f}"
        print(log_msg)
        logging.info(log_msg)

        with torch.no_grad():
            data, _ = next(iter(test_loader))
            data = data.to(DEVICE)
            recon_data, _, _ = model(data)
            sample_z = torch.randn(BATCH_SIZE, LATENT_DIM, device=DEVICE)
            generated_data = model.decode(sample_z)
            save_image_grid(data.cpu(), recon_data.cpu(), generated_data.cpu(), epoch)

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
    train_total_losses = []
    val_total_losses = []
    train_recon_losses = []
    val_recon_losses = []
    train_klds = []
    val_klds = []

    with open(LOG_PATH, 'r') as f:
        for line in f:
            if "====> VAE Epoch:" in line:
                epoch_match = re.search(r"====> VAE Epoch: (\d+)", line)
                if epoch_match:
                    epoch = int(epoch_match.group(1))
                    epochs.append(epoch)
                
                train_loss_match = re.search(r"Train Loss: ([\d.]+)", line)
                val_loss_match = re.search(r"Val Loss: ([\d.]+)", line)
                train_recon_match = re.search(r"Train Recon: ([\d.]+)", line)
                val_recon_match = re.search(r"Val Recon: ([\d.]+)", line)
                train_kld_match = re.search(r"Train KLD: ([\d.]+)", line)
                val_kld_match = re.search(r"Val KLD: ([\d.]+)", line)
                
                if train_loss_match:
                    train_total_losses.append(float(train_loss_match.group(1)))
                if val_loss_match:
                    val_total_losses.append(float(val_loss_match.group(1)))
                if train_recon_match:
                    train_recon_losses.append(float(train_recon_match.group(1)))
                if val_recon_match:
                    val_recon_losses.append(float(val_recon_match.group(1)))
                if train_kld_match:
                    train_klds.append(float(train_kld_match.group(1)))
                if val_kld_match:
                    val_klds.append(float(val_kld_match.group(1)))

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # Total Loss
    axs[0].plot(epochs, train_total_losses, label='Train', color='blue')
    axs[0].plot(epochs, val_total_losses, label='Val', color='red')
    axs[0].set_title('Total Loss')
    axs[0].set_xlabel('Epoch')
    axs[0].set_ylabel('Loss')
    axs[0].legend()
    axs[0].grid(True)

    # Reconstruction Loss (MSE)
    if train_recon_losses and val_recon_losses:
        axs[1].plot(epochs, train_recon_losses, label='Train', color='blue')
        axs[1].plot(epochs, val_recon_losses, label='Val', color='red')
    else:
        # Estimate from total loss and KLD
        beta = 0.5
        if train_klds and val_klds:
            train_recon_est = [t - beta * k for t, k in zip(train_total_losses, train_klds)]
            val_recon_est = [v - beta * k for v, k in zip(val_total_losses, val_klds)]
            axs[1].plot(epochs, train_recon_est, label='Train (Estimated)', color='blue', linestyle='--')
            axs[1].plot(epochs, val_recon_est, label='Val (Estimated)', color='red', linestyle='--')
    axs[1].set_title('Reconstruction Loss (MSE)')
    axs[1].set_xlabel('Epoch')
    axs[1].set_ylabel('Loss')
    axs[1].legend()
    axs[1].grid(True)

    # KL Divergence
    if train_klds and val_klds:
        axs[2].plot(epochs, train_klds, label='Train', color='blue')
        axs[2].plot(epochs, val_klds, label='Val', color='red')
    else:
        # Estimate KLD from total and recon
        beta = 0.5
        if train_recon_losses and val_recon_losses:
            train_kld_est = [(t - r) / beta for t, r in zip(train_total_losses, train_recon_losses)]
            val_kld_est = [(v - r) / beta for v, r in zip(val_total_losses, val_recon_losses)]
            axs[2].plot(epochs, train_kld_est, label='Train (Estimated)', color='blue', linestyle='--')
            axs[2].plot(epochs, val_kld_est, label='Val (Estimated)', color='red', linestyle='--')
    axs[2].set_title('KL Divergence')
    axs[2].set_xlabel('Epoch')
    axs[2].set_ylabel('Loss')
    axs[2].legend()
    axs[2].grid(True)

    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "VAE Training Curves.png")
    plt.savefig(plot_path, dpi=300)
    print(f"Training curves saved to {plot_path}")
    plt.close()


if __name__ == "__main__":
    main()
