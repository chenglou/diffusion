"""DDPM at 64x64 - FFHQ or Pokemon."""

import math, copy, os, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from datasets import load_dataset
from tqdm import tqdm

# ============== Model (same as 32x32, just bigger) ==============

def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, 3, C, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = (q.transpose(-1, -2) @ k * C ** -0.5).softmax(dim=-1)
        h = (v @ attn.transpose(-1, -2)).reshape(B, C, H, W)
        return x + self.proj(h)


class UNet64(nn.Module):
    def __init__(self, ch=128, ch_mult=(1, 2, 2, 4), attn_res=(16, 8)):
        super().__init__()
        time_dim = ch * 4
        self.time_mlp = nn.Sequential(nn.Linear(ch, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.conv_in = nn.Conv2d(3, ch, 3, padding=1)

        # Down
        self.downs = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        in_ch, res = ch, 64
        self.channels = [in_ch]
        for i, mult in enumerate(ch_mult):
            out_ch = ch * mult
            for _ in range(2):
                block = [ResBlock(in_ch, out_ch, time_dim)]
                if res in attn_res:
                    block.append(Attention(out_ch))
                self.downs.append(nn.ModuleList(block))
                in_ch = out_ch
                self.channels.append(in_ch)
            if i < len(ch_mult) - 1:
                self.down_samples.append(nn.Conv2d(in_ch, in_ch, 3, 2, 1))
                self.channels.append(in_ch)
                res //= 2

        # Mid
        self.mid1 = ResBlock(in_ch, in_ch, time_dim)
        self.mid_attn = Attention(in_ch)
        self.mid2 = ResBlock(in_ch, in_ch, time_dim)

        # Up
        self.ups = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            out_ch = ch * mult
            for j in range(3):
                block = [ResBlock(in_ch + self.channels.pop(), out_ch, time_dim)]
                if res in attn_res:
                    block.append(Attention(out_ch))
                self.ups.append(nn.ModuleList(block))
                in_ch = out_ch
            if i > 0:
                self.up_samples.append(nn.ConvTranspose2d(in_ch, in_ch, 4, 2, 1))
                res *= 2

        self.norm_out = nn.GroupNorm(8, in_ch)
        self.conv_out = nn.Conv2d(in_ch, 3, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, x, t):
        t_emb = self.time_mlp(timestep_embedding(t, self.conv_in.out_channels))
        h = self.conv_in(x)
        hs = [h]

        # Down
        ds_idx = 0
        for i, block in enumerate(self.downs):
            for layer in block:
                h = layer(h, t_emb) if isinstance(layer, ResBlock) else layer(h)
            hs.append(h)
            if (i + 1) % 2 == 0 and ds_idx < len(self.down_samples):
                h = self.down_samples[ds_idx](h)
                hs.append(h)
                ds_idx += 1

        # Mid
        h = self.mid2(self.mid_attn(self.mid1(h, t_emb)), t_emb)

        # Up
        us_idx = 0
        for i, block in enumerate(self.ups):
            h = torch.cat([h, hs.pop()], 1)
            for layer in block:
                h = layer(h, t_emb) if isinstance(layer, ResBlock) else layer(h)
            if (i + 1) % 3 == 0 and us_idx < len(self.up_samples):
                h = self.up_samples[us_idx](h)
                us_idx += 1

        return self.conv_out(F.silu(self.norm_out(h)))


# ============== Diffusion ==============

class Diffusion:
    def __init__(self, T=1000, device='cuda'):
        self.T, self.device = T, device
        beta = torch.linspace(1e-4, 0.02, T, device=device)
        alpha = 1 - beta
        self.alpha_bar = torch.cumprod(alpha, 0)
        self.sqrt_alpha_bar = self.alpha_bar.sqrt()
        self.sqrt_one_minus = (1 - self.alpha_bar).sqrt()

        alpha_bar_prev = F.pad(self.alpha_bar[:-1], (1, 0), value=1.0)
        self.post_var = beta * (1 - alpha_bar_prev) / (1 - self.alpha_bar)
        self.post_coef1 = beta * alpha_bar_prev.sqrt() / (1 - self.alpha_bar)
        self.post_coef2 = (1 - alpha_bar_prev) * alpha.sqrt() / (1 - self.alpha_bar)

    def q_sample(self, x0, t, noise):
        return self.sqrt_alpha_bar[t, None, None, None] * x0 + self.sqrt_one_minus[t, None, None, None] * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    @torch.no_grad()
    def sample(self, model, n):
        x = torch.randn(n, 3, 64, 64, device=self.device)
        for t in tqdm(reversed(range(self.T)), total=self.T):
            tb = torch.full((n,), t, device=self.device, dtype=torch.long)
            pred = model(x, tb)
            x0 = (x - self.sqrt_one_minus[t] * pred) / self.sqrt_alpha_bar[t]
            x0 = x0.clamp(-1, 1)
            mean = self.post_coef1[t] * x0 + self.post_coef2[t] * x
            x = mean + (self.post_var[t].sqrt() * torch.randn_like(x) if t > 0 else 0)
        return x


# ============== Data ==============

def get_data(name, batch_size):
    tf = transforms.Compose([
        transforms.Resize(64),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    datasets_map = {
        'butterflies': 'huggan/smithsonian_butterflies_subset',
        'flowers': 'huggan/flowers-102-categories',
        'celeba': 'nielsr/CelebA-faces',
        'pokemon': 'svjack/pokemon-blip-captions-en-zh',
    }
    ds = load_dataset(datasets_map[name], split='train', trust_remote_code=True)
    img_col = 'image' if 'image' in ds.column_names else ds.column_names[0]
    def process(x): return {'img': tf(x[img_col].convert('RGB'))}
    ds = ds.map(process, remove_columns=ds.column_names)
    ds.set_format('torch')
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)


# ============== Train ==============

def train(args):
    device = 'cuda'
    model = UNet64().to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    diffusion = Diffusion(device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    loader = get_data(args.dataset, args.batch_size)

    os.makedirs('samples64', exist_ok=True)
    os.makedirs('checkpoints64', exist_ok=True)

    step = 0
    for epoch in range(args.epochs):
        pbar = tqdm(loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            x = batch['img'].to(device)
            loss = diffusion.loss(model, x)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            pbar.set_postfix(loss=f'{loss.item():.4f}')
            step += 1

            if step % args.sample_every == 0:
                model.eval()
                samples = (diffusion.sample(model, 16) + 1) / 2
                save_image(samples, f'samples64/{args.dataset}_{step:06d}.png', nrow=4)
                model.train()

            if step % args.save_every == 0:
                torch.save(model.state_dict(), f'checkpoints64/{args.dataset}_{step:06d}.pt')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['butterflies', 'flowers', 'celeba', 'pokemon'], default='pokemon')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--sample_every', type=int, default=500)
    p.add_argument('--save_every', type=int, default=2000)
    train(p.parse_args())
