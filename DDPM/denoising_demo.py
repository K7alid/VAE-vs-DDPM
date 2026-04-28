import torch
import cv2
import numpy as np
from tqdm import tqdm
import os

# Import the model from your file
from DDPM import SimpleUnet, linear_beta_schedule

def create_cinematic_grid_video(model_path="output/checkpoints/best_ddpm_model.pth", T=1000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Model setup
    model = SimpleUnet().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
        print(f"✅ Loaded weights from {model_path}")
    else:
        print(f"⚠️ Warning: Weight file not found at {model_path}")

    # 2. Diffusion settings
    betas = linear_beta_schedule(T).to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)

    def get_val(vals, t, x_shape):
        out = vals.gather(-1, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    # 3. Grid and gap setup
    cols, rows_count = 16, 9
    num_samples = cols * rows_count 
    cell_size = 28
    gap = 2 
    line_color = 0.2 
    
    grid_w = cols * cell_size + (cols + 1) * gap
    grid_h = rows_count * cell_size + (rows_count + 1) * gap
    
    # 4. Video settings as requested
    vid_width, vid_height = 1920, 1080  # Full HD
    fps = 30
    duration = 7 # 10 seconds exactly
    total_frames = fps * duration # Total 300 frames
    
    # *** The magic here (Time-Warping Curve) ***
    # We'll create a list with time moments where we'll save the 300 frames
    # Using power 3 (**3) makes the list focus 70% of frames in the last seconds
    # and speeds up significantly in the first 800 noise steps.
    target_t_list = sorted((np.linspace(0, 1, total_frames) ** 3) * (T - 1), reverse=True)

    out = cv2.VideoWriter('output/denoising_video.mp4', 
                         cv2.VideoWriter_fourcc(*'mp4v'), fps, (vid_width, vid_height))

    x = torch.randn((num_samples, 1, cell_size, cell_size), device=device)

    print(f"🎬 Recording 10-second video at 1080p resolution with time-warping effect...")
    
    with torch.no_grad():
        for i in tqdm(reversed(range(0, T)), total=T, desc="Rendering Frames"):
            t = torch.full((num_samples,), i, dtype=torch.long, device=device)
            
            # Basic Reverse Diffusion process
            predicted_noise = model(x, t)
            alpha_t = get_val(alphas, t, x.shape)
            alpha_cumprod_t = get_val(alphas_cumprod, t, x.shape)
            beta_t = get_val(betas, t, x.shape)
            
            noise = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            x = (1 / torch.sqrt(alpha_t)) * (
                x - ((1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise
            ) + torch.sqrt(beta_t) * noise

            # *** Check: Is the current step scheduled to be rendered for the video? ***
            if target_t_list and i <= target_t_list[0]:
                
                # We only do this processing when saving frames to save processing time
                grid_img = x.clone().cpu()
                grid_img = (grid_img + 1) / 2.0
                grid_img = torch.clamp(grid_img, 0, 1).numpy()

                canvas = np.full((grid_h, grid_w), line_color, dtype=np.float32)
                for r in range(rows_count):
                    for c in range(cols):
                        y_start = gap + r * (cell_size + gap)
                        x_start = gap + c * (cell_size + gap)
                        idx = r * cols + c
                        canvas[y_start:y_start+cell_size, x_start:x_start+cell_size] = grid_img[idx, 0]
                
                canvas = (canvas * 255).astype(np.uint8)
                frame_resized = cv2.resize(canvas, (vid_width, vid_height), interpolation=cv2.INTER_NEAREST)
                frame_bgr = cv2.cvtColor(frame_resized, cv2.COLOR_GRAY2BGR)
                
                # Repeat saving frame if the time moment is dense (creates smooth slow effect at the end)
                while target_t_list and i <= target_t_list[0]:
                    out.write(frame_bgr)
                    target_t_list.pop(0)

    out.release()
    print("\n✅ Saved successfully! Check the file 'denoising_video.mp4'")

if __name__ == "__main__":
    create_cinematic_grid_video()