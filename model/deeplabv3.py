from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    """卷积 + BatchNorm + ReLU 的基础模块。

    DeepLabV3 中大部分卷积层都会使用这个组合：
    1. Conv2d 负责提取局部特征；
    2. BatchNorm2d 稳定特征分布，让训练更容易收敛；
    3. ReLU 引入非线性表达能力。

    dilation 用来控制空洞卷积的采样间隔。dilation 越大，单个卷积核能看到
    更大的上下文范围，同时不需要额外下采样。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        dilation: int = 1,
    ):
        super().__init__()
        if padding is None:
            padding = dilation if kernel_size == 3 else 0

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        return self.block(x)


class Bottleneck(nn.Module):
    """ResNet bottleneck 残差块。

    一个 bottleneck 由 1x1、3x3、1x1 三个卷积组成：
    - 第一个 1x1 卷积降低通道数，减少计算量；
    - 中间 3x3 卷积负责空间特征提取，可以使用 stride 或 dilation；
    - 最后一个 1x1 卷积把通道数扩展回 out_channels * 4。

    残差连接会把输入直接加到输出上。这样深层网络更容易训练，因为梯度可以
    沿着 shortcut 更顺畅地往前传播。
    """

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dilation: int = 1,
        downsample: nn.Module | None = None,
    ):
        super().__init__()
        self.conv1 = ConvBNReLU(in_channels, out_channels, kernel_size=1)
        self.conv2 = ConvBNReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            dilation=dilation,
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor):
        identity = x

        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        return self.relu(out)


class ResNetBackbone(nn.Module):
    """DeepLabV3 使用的 ResNet 风格特征提取网络。

    普通分类 ResNet 会连续下采样到输入的 1/32。语义分割需要更密集的空间信息，
    所以 DeepLabV3 会把后面几层的 stride 改成 1，并用空洞卷积扩大感受野。

    output_stride:
    - 16：最终特征图约为输入的 1/16，常用且速度较快；
    - 8：最终特征图约为输入的 1/8，细节更密，但计算量更高。
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64, output_stride: int = 16):
        super().__init__()
        if output_stride not in (8, 16):
            raise ValueError("output_stride 只能是 8 或 16")

        if output_stride == 16:
            layer3_stride, layer4_stride = 2, 1
            layer3_dilation, layer4_dilation = 1, 2
        else:
            layer3_stride, layer4_stride = 1, 1
            layer3_dilation, layer4_dilation = 2, 4

        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, base_channels, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.inplanes = base_channels
        self.layer1 = self._make_layer(base_channels, blocks=3, stride=1, dilation=1)
        self.layer2 = self._make_layer(base_channels * 2, blocks=4, stride=2, dilation=1)
        self.layer3 = self._make_layer(
            base_channels * 4,
            blocks=6,
            stride=layer3_stride,
            dilation=layer3_dilation,
        )
        self.layer4 = self._make_layer(
            base_channels * 8,
            blocks=3,
            stride=layer4_stride,
            dilation=layer4_dilation,
        )
        self.out_channels = base_channels * 8 * Bottleneck.expansion

    def _make_layer(self, out_channels: int, blocks: int, stride: int, dilation: int):
        downsample = None
        expanded_channels = out_channels * Bottleneck.expansion
        if stride != 1 or self.inplanes != expanded_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, expanded_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(expanded_channels),
            )

        layers = [
            Bottleneck(
                self.inplanes,
                out_channels,
                stride=stride,
                dilation=dilation,
                downsample=downsample,
            )
        ]
        self.inplanes = expanded_channels

        for _ in range(1, blocks):
            layers.append(Bottleneck(self.inplanes, out_channels, stride=1, dilation=dilation))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class ASPPBranch(nn.Module):
    """ASPP 中的一个空洞卷积分支。"""

    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        super().__init__()
        self.block = ConvBNReLU(
            in_channels,
            out_channels,
            kernel_size=3,
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor):
        return self.block(x)


class ImagePoolingBranch(nn.Module):
    """ASPP 的全局图像池化分支。

    这个分支先把整张特征图池化成 1x1，相当于提取“整张图是什么场景”的全局信息，
    再上采样回原特征图大小，与其他空洞卷积分支拼接。
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        # 池化后特征尺寸是 [B, C, 1, 1]。如果最后一个 batch 只有 1 张图，
        # BatchNorm 在训练模式下无法统计有效方差，所以这里不用 BatchNorm。
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        size = x.shape[-2:]
        pooled = self.pool(x)
        pooled = self.project(pooled)
        return F.interpolate(pooled, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling，DeepLabV3 的核心模块。

    ASPP 会并行使用多个不同 dilation 的卷积分支：
    - dilation 小的分支更关注局部边界；
    - dilation 大的分支能看到更大范围的上下文；
    - 图像池化分支提供全局语义。

    多分支特征拼接后再用 1x1 卷积融合，得到兼顾局部和全局的信息。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 256,
        output_stride: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        if output_stride == 16:
            atrous_rates = (6, 12, 18)
        elif output_stride == 8:
            atrous_rates = (12, 24, 36)
        else:
            raise ValueError("output_stride 只能是 8 或 16")

        self.branches = nn.ModuleList(
            [
                ConvBNReLU(in_channels, out_channels, kernel_size=1),
                ASPPBranch(in_channels, out_channels, dilation=atrous_rates[0]),
                ASPPBranch(in_channels, out_channels, dilation=atrous_rates[1]),
                ASPPBranch(in_channels, out_channels, dilation=atrous_rates[2]),
                ImagePoolingBranch(in_channels, out_channels),
            ]
        )

        self.project = nn.Sequential(
            ConvBNReLU(out_channels * len(self.branches), out_channels, kernel_size=1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        features = [branch(x) for branch in self.branches]
        x = torch.cat(features, dim=1)
        return self.project(x)


class DeepLabV3(nn.Module):
    """DeepLabV3 语义分割模型。

    输入:
        x: [B, 3, H, W]
    输出:
        logits: [B, num_classes, H, W]

    模型流程:
    1. ResNetBackbone 提取低分辨率、高语义的特征；
    2. ASPP 用多尺度空洞卷积融合上下文；
    3. classifier 生成每个类别的像素级分数；
    4. 双线性上采样把 logits 恢复到输入图片大小。

    注意：输出是 logits，不需要手动 softmax。训练时 CrossEntropyLoss 会直接接收
    logits；预测时对 dim=1 做 argmax 得到类别 id。
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        backbone_base_channels: int = 64,
        output_stride: int = 16,
        aspp_out_channels: int = 256,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.backbone_base_channels = backbone_base_channels
        self.output_stride = output_stride
        self.aspp_out_channels = aspp_out_channels

        self.backbone = ResNetBackbone(
            in_channels=in_channels,
            base_channels=backbone_base_channels,
            output_stride=output_stride,
        )
        self.aspp = ASPP(
            in_channels=self.backbone.out_channels,
            out_channels=aspp_out_channels,
            output_stride=output_stride,
        )
        self.classifier = nn.Sequential(
            ConvBNReLU(aspp_out_channels, aspp_out_channels, kernel_size=3),
            nn.Dropout(0.1),
            nn.Conv2d(aspp_out_channels, num_classes, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self):
        """初始化卷积层和 BatchNorm 层。

        这里没有下载 ImageNet 预训练权重，所以所有层都从头训练。Kaiming 初始化
        适合 ReLU 网络，可以让训练初期的梯度更稳定。
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor):
        input_size = x.shape[-2:]
        x = self.backbone(x)
        x = self.aspp(x)
        x = self.classifier(x)
        return F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)


def test_model(
    num_classes: int = 2,
    image_size: tuple[int, int] = (224, 224),
    backbone_base_channels: int = 64,
    output_stride: int = 16,
    aspp_out_channels: int = 256,
    device: str | torch.device | None = None,
):
    """快速检查模型是否能正常前向传播。"""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = DeepLabV3(
        num_classes=num_classes,
        backbone_base_channels=backbone_base_channels,
        output_stride=output_stride,
        aspp_out_channels=aspp_out_channels,
    ).to(device)
    model.eval()

    x = torch.randn(1, 3, image_size[0], image_size[1], device=device)
    with torch.no_grad():
        y = model(x)

    print("DeepLabV3 model test")
    print(f"device: {device}")
    print(f"input shape:  {tuple(x.shape)}")
    print(f"output shape: {tuple(y.shape)}")
    print(f"num classes:  {num_classes}")
    print(f"output stride: {output_stride}")
    return y.shape


if __name__ == "__main__":
    test_model()
