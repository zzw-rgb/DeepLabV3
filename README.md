# DeepLabV3 语义分割学习代码

这个项目可以读取 VOC 格式数据集，完成训练、验证、单张图片预测，并把训练曲线和预测可视化结果保存到本地。

> **使用前请先准备：** 仓库只放代码，不含数据集、测试图片和训练好的权重。
> 请按下面的“数据集格式”放入自己的数据；运行 `main.py` 时用 `--image` 指定图片，或在根目录放一张 `test.jpg`。
> `class_names.txt` 里的 `Dash` 是原来练习用的类别，换数据时请一起修改。

## 项目结构

```text
DeepLabV3/
|-- data/VOCdevkit/VOC2012/        # VOC 格式数据集（自备）
|-- model/deeplabv3.py             # DeepLabV3 模型定义
|-- tools/check_dataset.py         # 数据集检查脚本
|-- utils/dataset.py               # VOC 数据集读取
|-- utils/metrics.py               # Pixel Acc、Mean Pixel Acc、mIoU
|-- utils/visualize.py             # mask 解码和预测样例保存
|-- weights/                       # 训练权重
|-- img_out/                       # 曲线、mask、overlay
|-- config.py                      # 默认配置，已改为中文注释
|-- train.py                       # 训练、验证、预测主入口
|-- main.py                        # 单张图片预测入口
`-- test.jpg                      # 测试图片（自备）
```

## 安装

```bash
pip install -r requirements.txt
```

## 数据集格式

默认读取 VOC 语义分割格式：

```text
VOC2012/
|-- JPEGImages/
|-- SegmentationClass/
|-- ImageSets/Segmentation/train.txt
|-- ImageSets/Segmentation/val.txt
`-- class_names.txt
```

`SegmentationClass` 中的 mask 必须是单通道类别 id 图，背景通常是 `0`，目标类别从 `1` 开始，忽略区域使用 `255`。如果存在 `class_names.txt`，代码会用它的行数自动确定类别数。

## 模型

当前模型是 DeepLabV3：

- `ResNetBackbone`：提取高语义特征；
- `ASPP`：使用多个不同 dilation 的空洞卷积分支融合多尺度上下文；
- `classifier`：输出每个像素属于各类别的 logits；
- 最后双线性上采样回输入图片大小。

输入输出约定：

```text
输入图片: [B, 3, H, W]
输出 logits: [B, num_classes, H, W]
```

## 训练

```bash
python train.py --mode train
```

常用参数：

```bash
python train.py --mode train --epochs 50 --batch-size 4 --image-size 256 256
```

如果显存不够，可以减小骨干网络和 ASPP 通道：

```bash
python train.py --mode train --backbone-base-channels 32 --aspp-out-channels 128
```

训练完成后会保存：

```text
weights/best_deeplabv3.pth
weights/last_deeplabv3.pth
img_out/train_curves.png
img_out/sample_0.png
```

## 继续训练

```bash
python train.py --mode train --resume weights/last_deeplabv3.pth
```

checkpoint 中会保存 DeepLabV3 的结构参数，继续训练或推理时会优先使用 checkpoint 里的配置，避免模型结构不一致。

## 验证

```bash
python train.py --mode eval --checkpoint weights/best_deeplabv3.pth
```

不传 `--checkpoint` 时，默认读取 `weights/best_deeplabv3.pth`。

## 单张图片预测

```bash
python main.py
```

默认预测项目根目录下的 `test.jpg`，输出：

```text
img_out/test_mask.png
img_out/test_overlay.png
```

指定图片和权重：

```bash
python main.py --checkpoint weights/best_deeplabv3.pth --image path/to/image.jpg
```

也可以直接使用 `train.py` 的 predict 模式：

```bash
python train.py --mode predict --checkpoint weights/best_deeplabv3.pth --image path/to/image.jpg
```

## 主要配置

配置都在 `config.py`，并已改为中文注释：

```python
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 2
EPOCHS = 2
LR = 1e-4
BACKBONE_BASE_CHANNELS = 64
OUTPUT_STRIDE = 16
ASPP_OUT_CHANNELS = 256
```

`OUTPUT_STRIDE=16` 速度较快，`OUTPUT_STRIDE=8` 保留更高分辨率特征但更吃显存。

## 许可证

代码使用 [MIT 许可证](LICENSE)。
