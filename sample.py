"""Generate images from a trained checkpoint."""

import torch
from train import UNet, GaussianDiffusion
from torchvision.utils import save_image
from tqdm import tqdm
import argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--n', type=int, default=16)
    p.add_argument('--out', type=str, default='generated.png')
    p.add_argument('--steps', type=int, default=1000)
    args = p.parse_args()

    device = 'cuda'

    model = UNet().to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)

    # Handle DataParallel saved weights (use regular model, EMA needs more training)
    state = ckpt.get('model') or ckpt
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()

    diffusion = GaussianDiffusion(timesteps=args.steps, device=device)

    with torch.no_grad():
        x = torch.randn(args.n, 3, 32, 32, device=device)
        for t in tqdm(reversed(range(args.steps)), total=args.steps):
            t_batch = torch.full((args.n,), t, device=device, dtype=torch.long)
            x = diffusion.p_sample(model, x, t_batch)

    save_image((x + 1) / 2, args.out, nrow=int(args.n ** 0.5))
    print(f'Saved to {args.out}')

if __name__ == '__main__':
    main()
