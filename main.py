import argparse
from pathlib import Path

import torch

import config as cfg
from train import run_predict


def parse_args():
    """单张图片预测脚本。

    不传参数时，默认读取项目根目录下的 test.jpg，并尝试加载
    weights/best_deeplabv3.pth。这个文件只负责预测，不负责训练。
    """
    parser = argparse.ArgumentParser(description="Test DeepLabV3 on one image")
    parser.add_argument("--image", default=str(cfg.PROJECT_ROOT / "test.jpg"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-root", default=str(cfg.DATA_ROOT))
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--image-size", type=int, nargs=2, default=list(cfg.IMAGE_SIZE))
    parser.add_argument("--weights-dir", default=str(cfg.WEIGHTS_DIR))
    parser.add_argument("--out-dir", default=str(cfg.OUT_DIR))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backbone-base-channels", type=int, default=cfg.BACKBONE_BASE_CHANNELS)
    parser.add_argument("--output-stride", type=int, choices=(8, 16), default=cfg.OUTPUT_STRIDE)
    parser.add_argument("--aspp-out-channels", type=int, default=cfg.ASPP_OUT_CHANNELS)
    return parser.parse_args()


def main():
    args = parse_args()
    args.image = str(Path(args.image))

    # 复用 train.py 中的预测流程：
    # 读图 -> resize/normalize -> DeepLabV3 推理 -> 保存 mask 和 overlay。
    run_predict(args)


if __name__ == "__main__":
    main()
