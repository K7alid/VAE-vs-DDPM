import os

import torch
from PIL import Image
from torchvision.utils import make_grid
from torchvision.transforms.functional import to_pil_image

# Call the model class
# (If your file path is different, edit the import to match the Structure)
from VAE import SimpleVAE

def run_vae_inference(model_path="output/checkpoints/best_vae_model.pth", latent_dim=128):
    image_width, image_height = 1920, 1080  # Full HD
    cols, rows_count = 16, 9
    num_images = cols * rows_count
    # 1. Device selection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 2. Model initialization
    model = SimpleVAE(latent_dim=latent_dim).to(device)
    
    # Load the trained weights
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"✅ Model loaded successfully from: {model_path}")
    else:
        print(f"⚠️ Warning: Weight file not found at {model_path}. Random weights will be used.")
    
    # Evaluation mode to disable Dropout or any Layers that work only during training
    model.eval() 

    # 3. Generate Random Noise from Gaussian Distribution
    with torch.no_grad():
        # Dimensions: (number of images we want, size of latent vector)
        z_random = torch.randn(num_images, latent_dim).to(device)
        
        # 4. Pass the Noise to the Decoder
        generated_images = model.decode(z_random)
    
    # 5. Save the final image
    grid = make_grid(generated_images, nrow=cols, padding=2)
    grid_image = to_pil_image(grid)
    grid_image = grid_image.resize((image_width, image_height), resample=Image.BICUBIC)

    output_path = "output/generated_image_vae.png"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    grid_image.save(output_path)
    print(f"🎉 Image generated and saved as '{output_path}' in the same directory.")

if __name__ == "__main__":
    # Make sure the weights path is correct based on your training script
    run_vae_inference()