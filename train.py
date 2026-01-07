"""Minimal DDPM on CIFAR-10 (32x32) - single file, from scratch."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm
import argparse

# ============== Model ==============

def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal timestep embeddings."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, ch, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = torch.einsum('bhdn,bhdm->bhnm', q, k) * (C // self.num_heads) ** -0.5
        attn = attn.softmax(dim=-1)
        h = torch.einsum('bhnm,bhdm->bhdn', attn, v).reshape(B, C, H, W)
        return x + self.proj(h)


class UNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=128, ch_mult=(1, 2, 2, 2), num_res_blocks=2, attn_resolutions=(16,), dropout=0.1):
        super().__init__()
        self.in_ch = in_ch
        time_dim = base_ch * 4

        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(base_ch, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Input
        self.conv_in = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        # Downsampling
        self.downs = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        ch = base_ch
        resolution = 32
        channels = [ch]

        for i, mult in enumerate(ch_mult):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks):
                layers = [ResBlock(ch, out_ch, time_dim, dropout)]
                if resolution in attn_resolutions:
                    layers.append(Attention(out_ch))
                self.downs.append(nn.ModuleList(layers))
                ch = out_ch
                channels.append(ch)
            if i < len(ch_mult) - 1:
                self.down_samples.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                channels.append(ch)
                resolution //= 2

        # Middle
        self.mid_block1 = ResBlock(ch, ch, time_dim, dropout)
        self.mid_attn = Attention(ch)
        self.mid_block2 = ResBlock(ch, ch, time_dim, dropout)

        # Upsampling
        self.ups = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for i, mult in reversed(list(enumerate(ch_mult))):
            out_ch = base_ch * mult
            for j in range(num_res_blocks + 1):
                layers = [ResBlock(ch + channels.pop(), out_ch, time_dim, dropout)]
                if resolution in attn_resolutions:
                    layers.append(Attention(out_ch))
                self.ups.append(nn.ModuleList(layers))
                ch = out_ch
            if i > 0:
                self.up_samples.append(nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1))
                resolution *= 2

        # Output
        self.norm_out = nn.GroupNorm(8, ch)
        self.conv_out = nn.Conv2d(ch, in_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t):
        t_emb = self.time_mlp(timestep_embedding(t, self.conv_in.out_channels))

        h = self.conv_in(x)
        hs = [h]
        ds_idx = 0

        # Down
        for i, layers in enumerate(self.downs):
            for layer in layers:
                h = layer(h, t_emb) if isinstance(layer, ResBlock) else layer(h)
            hs.append(h)
            if (i + 1) % 2 == 0 and ds_idx < len(self.down_samples):
                h = self.down_samples[ds_idx](h)
                hs.append(h)
                ds_idx += 1

        # Middle
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # Up
        us_idx = 0
        for i, layers in enumerate(self.ups):
            h = torch.cat([h, hs.pop()], dim=1)
            for layer in layers:
                h = layer(h, t_emb) if isinstance(layer, ResBlock) else layer(h)
            if (i + 1) % 3 == 0 and us_idx < len(self.up_samples):
                h = self.up_samples[us_idx](h)
                us_idx += 1

        return self.conv_out(F.silu(self.norm_out(h)))


# ============== Diffusion ==============

class GaussianDiffusion:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device='cuda'):
        self.timesteps = timesteps
        self.device = device

        # Linear beta schedule
        betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1 / alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1 / alphas_cumprod - 1)

        # For sampling
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        self.posterior_variance = betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod)
        self.posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1 - alphas_cumprod)
        self.posterior_mean_coef2 = (1 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1 - alphas_cumprod)

    def q_sample(self, x0, t, noise=None):
        """Forward diffusion: add noise to x0."""
        if noise is None:
            noise = torch.randn_like(x0)
        return (self.sqrt_alphas_cumprod[t, None, None, None] * x0 +
                self.sqrt_one_minus_alphas_cumprod[t, None, None, None] * noise)

    def p_mean_variance(self, model, xt, t):
        """Predict mean and variance for reverse step."""
        pred_noise = model(xt, t)
        # Predict x0 from noise prediction
        x0_pred = (self.sqrt_recip_alphas_cumprod[t, None, None, None] * xt -
                   self.sqrt_recipm1_alphas_cumprod[t, None, None, None] * pred_noise)
        x0_pred = x0_pred.clamp(-1, 1)

        mean = (self.posterior_mean_coef1[t, None, None, None] * x0_pred +
                self.posterior_mean_coef2[t, None, None, None] * xt)
        var = self.posterior_variance[t, None, None, None]
        return mean, var

    @torch.no_grad()
    def p_sample(self, model, xt, t):
        """Single reverse diffusion step."""
        mean, var = self.p_mean_variance(model, xt, t)
        noise = torch.randn_like(xt) if t[0].item() > 0 else 0
        return mean + torch.sqrt(var) * noise

    @torch.no_grad()
    def sample(self, model, shape):
        """Full reverse diffusion sampling."""
        device = self.device
        x = torch.randn(shape, device=device)
        for t in tqdm(reversed(range(self.timesteps)), total=self.timesteps, desc='Sampling'):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t_batch)
        return x

    def training_loss(self, model, x0):
        """Simple noise prediction loss."""
        batch_size = x0.shape[0]
        t = torch.randint(0, self.timesteps, (batch_size,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred_noise = model(xt, t)
        return F.mse_loss(pred_noise, noise)


# ============== Training ==============

def get_data(batch_size, single_image=False):
    """Get CIFAR-10 dataloader or single image for overfitting test."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # Scale to [-1, 1]
    ])

    dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)

    if single_image:
        # Take just the first image, repeat it
        img, _ = dataset[0]
        imgs = img.unsqueeze(0).repeat(batch_size, 1, 1, 1)
        dataset = TensorDataset(imgs)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Model
    model = UNet(
        in_ch=3,
        base_ch=128,
        ch_mult=(1, 2, 2, 2),
        num_res_blocks=2,
        attn_resolutions=(16,),
        dropout=0.0 if args.single_image else 0.1,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Multi-GPU
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    # Diffusion
    diffusion = GaussianDiffusion(timesteps=1000, device=device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Data
    dataloader = get_data(args.batch_size, single_image=args.single_image)

    # EMA (with warmup - starts at 0.9, ramps to 0.9999)
    ema_model = None
    if not args.single_image:
        import copy
        ema_model = copy.deepcopy(model)
        ema_decay_base = 0.9999

    # Training loop
    step = 0
    for epoch in range(args.epochs):
        pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
        for batch in pbar:
            if isinstance(batch, (list, tuple)):
                x0 = batch[0].to(device)
            else:
                x0 = batch.to(device)

            loss = diffusion.training_loss(model, x0)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # EMA update with warmup
            if ema_model is not None:
                ema_decay = min(ema_decay_base, (1 + step) / (10 + step))  # warmup
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                        p_ema.data.mul_(ema_decay).add_(p.data, alpha=1 - ema_decay)

            pbar.set_postfix(loss=f'{loss.item():.4f}')
            step += 1

            # Sample periodically
            if step % args.sample_every == 0 or (args.single_image and step % 100 == 0):
                sample_model = ema_model if ema_model is not None else model
                sample_model.eval()
                with torch.no_grad():
                    samples = diffusion.sample(sample_model, (16, 3, 32, 32))
                    samples = (samples + 1) / 2  # Scale to [0, 1]
                    save_image(samples, f'samples/step_{step:06d}.png', nrow=4)
                    print(f"\nSaved samples at step {step}")
                sample_model.train()

            # Checkpoint
            if step % args.save_every == 0 and not args.single_image:
                torch.save({
                    'model': model.state_dict(),
                    'ema_model': ema_model.state_dict() if ema_model else None,
                    'optimizer': optimizer.state_dict(),
                    'step': step,
                }, f'checkpoints/model_{step:06d}.pt')
                print(f"\nSaved checkpoint at step {step}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--single_image', action='store_true', help='Overfit on single image (sanity check)')
    parser.add_argument('--sample_every', type=int, default=5000)
    parser.add_argument('--save_every', type=int, default=10000)
    args = parser.parse_args()

    # Create output dirs
    import os
    os.makedirs('samples', exist_ok=True)
    os.makedirs('checkpoints', exist_ok=True)

    train(args)
