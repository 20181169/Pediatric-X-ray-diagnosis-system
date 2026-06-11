"""
학습된 PGGAN Generator 로 합성 X-ray 이미지를 대량 생성.
- 데이터 불균형 (희귀 질환) 보완 목적의 증강 샘플 생성.
"""

import _bootstrap  # noqa: F401

import argparse
import os

import torch
from torchvision.utils import save_image

from src.gan import Generator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./outputs/synthetic")
    parser.add_argument("--num_images", type=int, default=1000)
    parser.add_argument("--latent_dim", type=int, default=256)
    parser.add_argument("--step", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gen = Generator(latent_dim=args.latent_dim).to(device).eval()
    ckpt = torch.load(args.ckpt, map_location=device)
    gen.load_state_dict(ckpt["gen"])

    count = 0
    with torch.no_grad():
        while count < args.num_images:
            b = min(args.batch, args.num_images - count)
            z = torch.randn(b, args.latent_dim, device=device)
            imgs = gen(z, step=args.step, alpha=1.0)
            imgs = imgs * 0.5 + 0.5
            for i in range(b):
                save_image(imgs[i], os.path.join(args.out_dir, f"synth_{count + i:06d}.png"))
            count += b
            print(f"{count}/{args.num_images}")


if __name__ == "__main__":
    main()
