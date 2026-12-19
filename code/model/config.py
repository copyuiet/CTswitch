"""SRTP 模型的共享配置。导入本模块不创建目录、不读取患者数据。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_MODEL = ROOT / "train_model"
SPLIT = Path(__file__).with_name("split.json")
SPLIT_COUNTS = {"train": 70, "val": 12, "test": 10}
TEST_CASE = "patient_test"
DIFFUSION_SRC = ROOT / "third_party/diffusion-net/src"
DIFFUSION_COMMIT = "b1019b049597711d10259ce28250f7dfc4335a2b"
TEMPLATE = ROOT / "template/template.npz"
TEMPLATE_ID = "patient_055_rim2_quality_v3"
TEMPLATE_HASH = "988e10456e9713d1cab05fc4ef89549f9a336732dc9c0ef1a068c2e6b7179019"
REFERENCE = "patient_019"
ALIGNED = ROOT / "meshdata_aligned"
SIMPLIFIED = ROOT / "meshdata_simplify"
TRANSFORMS = ROOT / "registration_info_v2/transforms.npz"
LABELS = ROOT / "face_spared"
TARGETS = ROOT / "face_aligned"
CACHE = ROOT / "model_data"
CACHE_VERSION = 1


def use_prepared_data():
    """训练和测试入口可读取服务器上的已预处理数据，不影响本地预处理脚本。"""
    global TEMPLATE, LABELS, TARGETS, CACHE
    root = Path(os.environ.get("SRTP_DATA_ROOT", ROOT)).expanduser().resolve()
    TEMPLATE, LABELS = root / "template/template.npz", root / "face_spared"
    TARGETS, CACHE = root / "face_aligned", root / "model_data"


# 全部病例共用同一个坐标变换。位置减原点再除以尺度，位移只除以尺度。
ORIGIN_MM = (0.0, -220.0, -750.0)  # 019 空间，LPS
SCALE_MM = 100.0
K_EIG = 128
KNN_K = 16
KNN_EPS_MM = 1e-6
SPIRAL_LENGTH = 9
SPIRAL_DILATION = 1

# 第一版模型的初始值，尚未经过训练调参。
SEED = 42
IN_CHANNELS = 6
HIDDEN_DIM = 128          # DiffusionNet 内部通道 C_width
OUT_CHANNELS = 128        # 每个头骨顶点的特征维数 C_out，独立于谱阶数 K_EIG
DIFFUSION_BLOCKS = 4
# 训练默认使用实验 C。huber 仅位移，geometry 加入法向、边长，laplacian 再加拉普拉斯坐标。
DEFAULT_LOSS = "laplacian"
NORMAL_WEIGHT = 0.05
EDGE_WEIGHT = 0.10
LAPLACIAN_WEIGHT = 0.05
OVERFIT_LR = 1e-3
LEARNING_RATE = 5e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-4
ENCODER_DROPOUT = 0.3
MAPPING_DROPOUT = 0.1
BATCH_SIZE = 1
ACCUMULATION = 4
CLIP_NORM = 10.0
EPOCHS = 500
LR_FACTOR = 0.5
LR_PATIENCE = 10
LR_COOLDOWN = 2
EARLY_STOP = 40
MIN_DELTA_MM = 0.001
TREND_WINDOW = 10
SAVE_EVERY = 50
# 019 LPS 毫米空间内的固定前脸窗口。与中央窗口、完整表面分别计分。
# 依次为 |x| 上限、y 上限、z 下限和上限。正式比较中各次实验保持不变。
COMMON_WINDOW = (65.0, -180.0, -842.0, -690.0)
EDGE_RATIO_LIMIT = 2.0
DEVICE = "auto"  # 优先 CUDA，允许 CPU
