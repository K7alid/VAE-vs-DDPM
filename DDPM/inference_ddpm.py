import os

import torch
from PIL import Image
from tqdm import tqdm
from torchvision.utils import make_grid
from torchvision.transforms.functional import to_pil_image

# Import model and scheduling function from DDPM file
# (Make sure the import path matches your file organization)
from DDPM import SimpleUnet, linear_beta_schedule

def run_ddpm_inference(model_path="output/checkpoints/best_ddpm_model.pth", T=1000):
    image_width, image_height = 1920, 1080  # Full HD
    cols, rows_count = 16, 9
    num_images = cols * rows_count
    # 1. Set device (GPU or CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Initialize model
    model = SimpleUnet().to(device)
    
    # Load weights
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"✅ Model loaded successfully from: {model_path}")
    else:
        print(f"⚠️ Warning: Weight file not found at {model_path}. Using random weights.")
    
    model.eval()

    # 3. Prepare Beta and Alpha calculations for Reverse Diffusion
    betas = linear_beta_schedule(T).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)

    # Helper function to extract appropriate values for each timestep t
    def get_val(vals, t, x_shape):
        batch_size = t.shape[0]
        out = vals.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    print(f"🔄 Generating {num_images} images (will take seconds as it iterates through {T} steps)...")
    
    with torch.no_grad():
        # 4. Start: Generate full Random Noise
        x = torch.randn((num_images, 1, 28, 28), device=device)
        
        # 5. Denoising loop from T-1 to 0
        for i in tqdm(reversed(range(0, T)), total=T, desc="Denoising Steps"):
            t = torch.full((num_images,), i, dtype=torch.long, device=device)
            
            # Model (U-Net) predicts the noise present in the current image
            predicted_noise = model(x, t)
            
            # Extract values from schedules at timestep t
            alpha_t = get_val(alphas, t, x.shape)
            alpha_cumprod_t = get_val(alphas_cumprod, t, x.shape)
            beta_t = get_val(betas, t, x.shape)
            
            # Add small random noise to prevent the image from becoming flat (except at last step)
            noise = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            
            # Reverse step equation to remove part of the noise and update the image
            x = (1 / torch.sqrt(alpha_t)) * (
                x - ((1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise
            ) + torch.sqrt(beta_t) * noise

    # 6. Processing images before saving
    # In your training code, you used normalize_to_neg_one=True (values from -1 to 1)
    # So we need to convert values from 0 to 1 to save them correctly.
    x = (x + 1) / 2.0
    x = torch.clamp(x, 0.0, 1.0)

    # 7. Combine images and save them at Full HD resolution
    grid = make_grid(x, nrow=cols, padding=2)
    grid_image = to_pil_image(grid)
    grid_image = grid_image.resize((image_width, image_height), resample=Image.BICUBIC)

    output_path = "output/generated_image_ddpm.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    grid_image.save(output_path)
    print(f"\n✅ Image generated successfully and saved as '{output_path}'.")

if __name__ == "__main__":
    run_ddpm_inference()