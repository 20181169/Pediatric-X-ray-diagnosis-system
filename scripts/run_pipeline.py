"""
전체 파이프라인을 한 번에 시연하기 위한 엔트리 스크립트.

[단계]
  1) PGGAN 학습             : scripts/train_pggan.py
  2) 합성 X-ray 생성         : scripts/generate_synthetic.py
  3) Multi-Label 분류기 학습 : scripts/train_classifier.py
  4) 원격 진단 서버 실행      : scripts/run_server.py
  5) 구급차 클라이언트 송신   : scripts/run_client.py
"""

import _bootstrap  # noqa: F401

import argparse
import os
import subprocess
import sys


SCRIPTS = os.path.dirname(os.path.abspath(__file__))


def run(name, *extra):
    cmd = [sys.executable, os.path.join(SCRIPTS, name), *extra]
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True, help="원본 소아 X-ray 폴더")
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--synth_csv", default=None)
    parser.add_argument("--demo_image", required=True, help="클라이언트가 전송할 테스트 영상")
    parser.add_argument("--skip_train", action="store_true")
    args = parser.parse_args()

    if not args.skip_train:
        run("train_pggan.py",
            "--image_dir", args.image_dir,
            "--max_step", "6",
            "--alpha_iters", "2000",
            "--stabilize_iters", "2000")

        run("generate_synthetic.py",
            "--ckpt", "./outputs/pggan/ckpt/pggan_step6.pt",
            "--out_dir", "./outputs/synthetic",
            "--num_images", "2000")

        cls_args = [
            "--train_csv", args.train_csv,
            "--val_csv", args.val_csv,
            "--image_dir", args.image_dir,
            "--epochs", "20",
        ]
        if args.synth_csv:
            cls_args += ["--synth_csv", args.synth_csv,
                         "--synth_image_dir", "./outputs/synthetic"]
        run("train_classifier.py", *cls_args)

    print("\n[안내] 서버/클라이언트는 별도 터미널에서 실행하세요:")
    print(f"  python scripts/run_server.py --ckpt ./outputs/classifier/best.pt")
    print(f"  python scripts/run_client.py --image {args.demo_image} --cam_for Pneumonia")


if __name__ == "__main__":
    main()
