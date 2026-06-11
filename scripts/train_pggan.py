"""
PGGAN 학습 스크립트 - 소아 X-ray 증강용.

해상도를 4x4 → 256x256 까지 점진적으로 늘리며,
각 step 에서 fade-in 구간 → stabilize 구간을 거친다.
WGAN-GP 손실 + drift penalty 사용.
"""

import _bootstrap  # noqa: F401

import argparse
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from src.data import UnlabeledXrayDataset
from src.gan import Discriminator, Generator, gradient_penalty


# step 별 배치 사이즈 (해상도가 커질수록 줄어듦)
BATCH_BY_STEP = [128, 128, 64, 32, 16, 8, 4]
RESOLUTIONS = [4, 8, 16, 32, 64, 128, 256]


def resize_real(real: torch.Tensor, resolution: int) -> torch.Tensor:
    return F.interpolate(real, size=(resolution, resolution), mode="bilinear", align_corners=False)


def train_step(
    gen: Generator,
    disc: Discriminator,
    g_opt: torch.optim.Optimizer,
    d_opt: torch.optim.Optimizer,
    loader: DataLoader,
    step: int,
    alpha_iters: int,
    stabilize_iters: int,
    device: torch.device,
    latent_dim: int,
    sample_dir: str,
):
    """fade-in 후 stabilize 까지 한 step 학습."""
    resolution = RESOLUTIONS[step]
    total_iters = alpha_iters + stabilize_iters
    pbar = tqdm(total=total_iters, desc=f"step={step} res={resolution}")
    data_iter = iter(loader)

    for it in range(total_iters):
        alpha = min(1.0, it / max(1, alpha_iters)) if step > 0 else 1.0

        try:
            real = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            real = next(data_iter)
        real = resize_real(real, resolution).to(device)
        b = real.size(0)

        # --- Discriminator 학습 --- #
        z = torch.randn(b, latent_dim, device=device)
        fake = gen(z, step, alpha).detach()

        d_real = disc(real, step, alpha)
        d_fake = disc(fake, step, alpha)
        gp = gradient_penalty(disc, real, fake, step, alpha)

        drift = 0.001 * (d_real ** 2).mean()
        d_loss = d_fake.mean() - d_real.mean() + 10.0 * gp + drift

        d_opt.zero_grad(set_to_none=True)
        d_loss.backward()
        d_opt.step()

        # --- Generator 학습 --- #
        z = torch.randn(b, latent_dim, device=device)
        fake = gen(z, step, alpha)
        g_loss = -disc(fake, step, alpha).mean()

        g_opt.zero_grad(set_to_none=True)
        g_loss.backward()
        g_opt.step()

        if it % 200 == 0:
            with torch.no_grad():
                z = torch.randn(16, latent_dim, device=device)
                sample = gen(z, step, alpha)
                save_image(
                    sample * 0.5 + 0.5,
                    os.path.join(sample_dir, f"step{step}_iter{it}.png"),
                    nrow=4,
                )
        pbar.set_postfix(d=f"{d_loss.item():.3f}", g=f"{g_loss.item():.3f}", a=f"{alpha:.2f}")
        pbar.update(1)
    pbar.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True, help="X-ray 이미지 폴더")
    parser.add_argument("--out_dir", type=str, default="./outputs/pggan")
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--max_step", type=int, default=6, help="0~6 (4 → 256 해상도)")
    parser.add_argument("--alpha_iters", type=int, default=4000)
    parser.add_argument("--stabilize_iters", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    sample_dir = os.path.join(args.out_dir, "samples")
    ckpt_dir = os.path.join(args.out_dir, "ckpt")
    os.makedirs(sample_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gen = Generator(latent_dim=args.latent_dim).to(device)
    disc = Discriminator().to(device)
    g_opt = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(0.0, 0.99))
    d_opt = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.0, 0.99))

    for step in range(args.max_step + 1):
        resolution = RESOLUTIONS[step]
        batch_size = BATCH_BY_STEP[step]
        dataset = UnlabeledXrayDataset(args.image_dir, image_size=resolution)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            drop_last=True,
            pin_memory=True,
        )
        train_step(
            gen, disc, g_opt, d_opt, loader,
            step=step,
            alpha_iters=args.alpha_iters if step > 0 else 0,
            stabilize_iters=args.stabilize_iters,
            device=device,
            latent_dim=args.latent_dim,
            sample_dir=sample_dir,
        )
        torch.save(
            {"gen": gen.state_dict(), "disc": disc.state_dict(), "step": step},
            os.path.join(ckpt_dir, f"pggan_step{step}.pt"),
        )


if __name__ == "__main__":
    main()
