import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.transform = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(out_ch, out_ch, 3, padding=1)
        )
        self.gnorm1 = nn.GroupNorm(8, out_ch)
        self.gnorm2 = nn.GroupNorm(8, out_ch)
        self.relu = nn.ReLU()

    def forward(self, x, t):
        h = self.gnorm1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(...,) + (None,) * 2]
        h = h + time_emb
        h = self.gnorm2(self.relu(self.conv2(h)))
        return self.transform(h), h  # (after downsample, skip connection)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(in_ch, in_ch, 3, padding=1)
        )
        self.conv1 = nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gnorm1 = nn.GroupNorm(8, out_ch)
        self.gnorm2 = nn.GroupNorm(8, out_ch)
        self.relu = nn.ReLU()

    def forward(self, x, skip_x, t):
        x = self.upsample(x)                   
        x = torch.cat((x, skip_x), dim=1)      
        h = self.gnorm1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(...,) + (None,) * 2]
        h = h + time_emb
        h = self.gnorm2(self.relu(self.conv2(h)))
        return h


class SimpleUnet(nn.Module):
    def __init__(self):
        super().__init__()
        image_channels = 1
        down_channels = (64, 128, 256)
        up_channels = (256, 128, 64)
        out_dim = 1
        time_emb_dim = 32

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)

        self.downs = nn.ModuleList([
            DownBlock(down_channels[0], down_channels[1], time_emb_dim),
            DownBlock(down_channels[1], down_channels[2], time_emb_dim),
        ])

        self.b_conv1 = nn.Conv2d(down_channels[2], down_channels[2], 3, padding=1)
        self.b_conv2 = nn.Conv2d(down_channels[2], down_channels[2], 3, padding=1)
        self.b_time = nn.Linear(time_emb_dim, down_channels[2])

        self.ups = nn.ModuleList([
            UpBlock(down_channels[2], down_channels[2], up_channels[1], time_emb_dim),  # skip=256
            UpBlock(up_channels[1],   down_channels[1], up_channels[2], time_emb_dim),  # skip=128
        ])

        self.output = nn.Conv2d(up_channels[2], out_dim, 1)

    def forward(self, x, timestep):
        t = self.time_mlp(timestep)  

        x = self.conv0(x)
        residual_inputs = []

        for down in self.downs:
            x, skip_x = down(x, t)         
            residual_inputs.append(skip_x) 

        x = F.relu(self.b_conv1(x))
        time_emb = F.relu(self.b_time(t))
        time_emb = time_emb[(...,) + (None,) * 2]
        x = x + time_emb
        x = F.relu(self.b_conv2(x))

        for up in self.ups:
            skip_x = residual_inputs.pop()
            x = up(x, skip_x, t)    

        return self.output(x)


def linear_beta_schedule(timesteps, start=0.0001, end=0.02):
    return torch.linspace(start, end, timesteps)