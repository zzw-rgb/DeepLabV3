from pathlib import Path


# 项目根目录，后续所有相对路径都基于这里拼接。
PROJECT_ROOT = Path(__file__).resolve().parent

# 数据集根目录。
# 默认使用 VOC 语义分割格式，目录结构需要类似：
# data/VOCdevkit/VOC2012/
#   JPEGImages/                       原始图片
#   SegmentationClass/                 单通道类别 mask，像素值就是类别 id
#   ImageSets/Segmentation/train.txt   训练集图片 id
#   ImageSets/Segmentation/val.txt     验证集图片 id
DATA_ROOT = PROJECT_ROOT / "data" / "VOCdevkit" / "VOC2012"

# 默认类别数。
# 如果 DATA_ROOT 下存在 class_names.txt，训练脚本会优先读取文件中的类别名，
# 并用类别名数量覆盖这里的 NUM_CLASSES。
NUM_CLASSES = 2

# mask 中像素值为 255 的区域会被忽略，不参与 loss 和指标计算。
IGNORE_INDEX = 255

# 输入图片统一 resize 到这个尺寸，格式为 (高, 宽)。
# DeepLabV3 可以处理不同尺寸，但同一个 batch 内仍建议保持统一大小。
IMAGE_SIZE = (224, 224)

# 训练时每个 batch 的图片数量。显存不足时先调小这个值。
BATCH_SIZE = 2

# 训练总轮数。
EPOCHS = 2

# 学习率，控制每次参数更新的步长。
LR = 1e-4

# DataLoader 子进程数量。Windows 下设为 0 最稳，需要加速时再调大。
NUM_WORKERS = 0

# 随机种子，用来尽量保证每次训练结果可复现。
SEED = 42

# DeepLabV3 骨干网络的基础通道数。
# 32 更省显存，64 更接近标准 ResNet 宽度但计算量更大。
BACKBONE_BASE_CHANNELS = 64

# DeepLabV3 的输出步长。
# 16 表示骨干网络最终特征图约为输入的 1/16，速度较快；
# 8 表示保留更高分辨率特征，边界可能更细，但显存和计算量更大。
OUTPUT_STRIDE = 16

# ASPP 模块每个分支输出的通道数。
# 通道越大表达能力越强，显存占用也越高。
ASPP_OUT_CHANNELS = 256

# 权重和预测结果保存目录。
WEIGHTS_DIR = PROJECT_ROOT / "weights"
OUT_DIR = PROJECT_ROOT / "img_out"

# 训练过程中保存的最佳权重和最后一轮权重文件名。
BEST_WEIGHT_NAME = "best_deeplabv3.pth"
LAST_WEIGHT_NAME = "last_deeplabv3.pth"

# ImageNet 常用归一化均值和标准差。
# 输入图片会先转成 [0, 1]，再按 (image - MEAN) / STD 做归一化。
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
