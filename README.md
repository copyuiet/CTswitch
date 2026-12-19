# CTswitch · 从颅面 CT 到三维人脸预测

CTswitch 是一个 SRTP 研究项目。项目从同一次 CT 中提取颅骨和人脸表面，将两者对齐到统一坐标系，再学习怎样根据颅骨几何预测人脸模板上每个顶点的位移。

项目支持单病例过拟合、[多病例训练与验证](#多病例训练与验证)和独立运行的内部留出测试。单病例拟合误差只反映模型对该样本的拟合程度。

## 项目目录与文件说明

按任务查阅：[环境准备](#环境准备) · [CT 重建](#从-ct-重建网格) · [训练数据准备](#准备训练数据) · [SPARE 构建与标签生成](#在-windows-上构建-spare) · [单病例实验](#运行单病例实验)

### 源码与文档

以下路径以项目根目录为起点。脚本根据自身位置查找数据和依赖，请保留 `code/`、`code/model/` 和 `third_party/` 的相对位置。

```text
CTswitch/
├── README.md                       # 项目说明、环境搭建和实验步骤
├── requirements.txt                # Python 依赖版本及 SPARE 编译环境说明
├── .gitignore                      # 限定纳入版本管理的源码与文档
├── code/
│   ├── ct_switch.py                # 从 DICOM 或 NIfTI 重建人脸和颅骨表面
│   ├── simplify_skull.py           # 简化颅骨，保留主体约 20% 的三角面，提供网格检查函数
│   ├── simplify_face.py            # 简化人脸，保留主体约 10% 的三角面，修复局部异常
│   ├── allocate.py                 # 从颅骨估计刚性变换，同步对齐骨和脸并保存矩阵
│   ├── build_template.py           # 构建并校验固定拓扑的人脸模板，导出 PLY、NPZ 和 STL
│   ├── run_spare.py                # 调用 SPARE 拟合模板，导出位移标签并检查网格质量
│   └── model/
│       ├── config.py               # 集中设置数据路径、模板版本、坐标尺度和模型参数
│       ├── preprocess.py           # 预计算模板螺旋序列、颅骨扩散算子和骨面近邻映射
│       ├── dataset.py              # 逐例读取缓存，按需加载监督标签和真实人脸
│       ├── encoder.py              # 用 DiffusionNet 从颅骨顶点坐标和法向提取特征
│       ├── mapping.py              # 将全局骨特征和近邻骨特征融合到每个模板顶点
│       ├── decoder.py              # 用 SpiralNet++ 预测每个模板顶点的三维位移
│       ├── network.py              # 组装完整网络，提供前向计算和反向梯度检查
│       ├── loss.py                 # 计算位移、面法向、边长和拉普拉斯坐标损失
│       ├── split.json              # 固定训练、验证、测试编号
│       ├── evaluate.py             # 表面距离、顶点误差、网格检查及配对诊断
│       ├── training_progress.py    # 终端三级进度、耗时估算、逐轮摘要和独立预览
│       ├── train.py                # 多病例训练、验证、恢复和单例过拟合
│       └── test.py                 # 使用验证集选出的主模型评估内部留出病例
└── third_party/
    ├── diffusion-net/
    │   ├── LICENSE                 # DiffusionNet 的 MIT 许可证和版权声明
    │   └── src/
    │       └── diffusion_net/
    │           ├── __init__.py     # 导出几何计算、网络层和工具函数
    │           ├── geometry.py     # 计算网格质量矩阵、拉普拉斯算子、谱基和梯度
    │           ├── layers.py       # 实现可学习的扩散层、梯度特征和 DiffusionNet
    │           └── utils.py        # 提供张量、NumPy 数组和稀疏矩阵的转换工具
    └── spare_windows/
        ├── CMakeLists.txt          # 配置 Windows 编译，链接 OpenMesh 并复制运行时 DLL
        ├── README.md               # 记录 Windows 构建环境、依赖包校验值和示例结果
        └── test_demo.py            # 运行官方 test1，核对网格拓扑和拟合误差
```

### 仅保存在本地的目录

下列目录由使用者准备或在运行时生成，默认不随源码分发。只做 CT 重建时，无需准备训练标签或模型缓存。

| 目录 | 内容 |
| --- | --- |
| `CTdata/`、`CT_test/` | 原始 CT 和测试资料。重建时也可以直接指定其他输入路径 |
| `mesh_try/`、`meshdata/` | 单次重建输出和按病例整理的原始骨脸网格 |
| `skull_reduce/`、`face_reduce/`、`meshdata_simplify/` | 两个简化脚本各自的输出，以及整理后供配准使用的成对网格 |
| `meshdata_aligned_v2/`、`meshdata_aligned/`、`registration_info_v2/` | 刚性配准的默认输出、归档网格和变换矩阵 |
| `face_aligned/`、`template/`、`face_spared/` | 已对齐的高精度人脸、公共模板和 SPARE 拟合标签 |
| `model_data/`、`train_model/` | 模板与颅骨预处理缓存、按训练开始日期分组的模型、日志和预测网格 |
| `experiments/` | 旧实验的对照结果和权重，新训练和独立测试均不依赖该目录 |
| `code/.venv/`、`code/.totalsegmentator/` | Python 虚拟环境、分割模型权重及配置 |
| `build/`、`bin/spare/` | 依赖源码、编译中间文件、官方样例结果，以及 SPARE 可执行文件和 DLL |
| `memory/` | 项目研究笔记和阶段交接记录 |

## 环境准备

以下命令在项目根目录的 Windows PowerShell 中运行。本地开发环境为 Windows x64、Python 3.12.9、PyTorch 2.11.0（CUDA 12.8）。请先安装 Git，供 pip 获取固定版本的 PyVista 和 TotalSegmentator。

在新检出的项目中创建虚拟环境。已有 `code\.venv` 时跳过第一行。

```powershell
py -3.12 -m venv .\code\.venv
$python = ".\code\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
```

如需与开发环境相同的 CUDA 构建，先执行以下命令。其他环境可以跳过这一步。训练脚本自动选择 CUDA 或 CPU，CT 重建默认使用 GPU。

```powershell
& $python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

安装项目依赖并检查版本兼容性。

```powershell
& $python -m pip install -r .\requirements.txt
& $python -m pip check
```

- [requirements.txt](requirements.txt) 记录直接依赖和关键运行时版本。项目直接从 [third_party/diffusion-net/src](third_party/diffusion-net/src) 加载 DiffusionNet，保留其 [许可证](third_party/diffusion-net/LICENSE)。
- 生成拟合标签还需要[在 Windows 上构建 SPARE](#在-windows-上构建-spare)。pip 只安装 Python 依赖，C++ 程序和动态库需单独编译。

安装后可先查看两个入口的帮助，无需病例数据。

```powershell
& $python -B .\code\ct_switch.py --help
& $python -B .\code\model\train.py --help
```

## 在 Windows 上构建 SPARE

[SPARE](https://github.com/yaoyx689/spare/tree/15eed7dd13d06239056504c9896f0d09165bba7f) 用于离线生成训练标签。每次拟合都从同一张公共人脸模板出发，让它贴合一张已对齐的高精度人脸，同时保留模板的顶点编号和三角面。拟合后的模板与原模板之间的逐顶点坐标差就是训练使用的位移。项目中的 **3.0** 指人脸模板版本，SPARE 源码版本由下表的 Git 提交确定。

[run_spare.py](code/run_spare.py) 通过子进程调用 `bin/spare/spare.exe`，负责输入检查、结果导出和质量检查。**仅做 CT 重建或使用已有标签训练可以跳过本节。** 已有完整构建的用户可直接进行第 4 步。若已有拟合结果，请保留生成结果时的可执行文件，`--check` 会核对它的 SHA-256，重新编译可能改变哈希。

### 1. 准备编译环境

本项目验证过的配置为 Windows x64 Release。在 Visual Studio Installer 中选择 VS 2017 的「使用 C++ 的桌面开发」，确认安装了下列工具。

| 组件 | 本项目使用的版本和用途 |
| --- | --- |
| Visual Studio Community 2017 15.9 | MSVC 19.16（v141），x64 工具链，C++14 |
| Windows 10 SDK | 10.0.19041.0 |
| 用于 Windows 的 C++ CMake 工具 | VS 自带的 CMake 3.12，生成器为 `Visual Studio 15 2017 Win64` |
| OpenMP | MSVC 自带的 OpenMP 2.0，用于 CPU 并行计算 |

本构建使用 Eigen 求解器，无需 MKL 或 CUDA。Python 端的 NumPy、SciPy 和 VTK 已列入 [requirements.txt](requirements.txt)。上游点云法向估计工具用到的 Python 包 `openmesh`、`pymeshlab` 在此三角网格流程中无需安装。

### 2. 准备源码和第三方库

以下路径均相对于项目根目录。下载并解压后，按最后一列核对目录层级，尤其注意压缩包可能多带一层目录。原始依赖包和编译产物由 `.gitignore` 排除。

| 下载来源 | 放置目录 | 应能找到的文件（相对放置目录） |
| --- | --- | --- |
| [SPARE 固定提交 15eed7d](https://github.com/yaoyx689/spare/archive/15eed7dd13d06239056504c9896f0d09165bba7f.zip) | `third_party/spare/` | `src/main.cpp`、`include/nanoflann.hpp`、`data/test1/source.obj` |
| [Eigen 3.4.0](https://gitlab.com/libeigen/eigen/-/releases/3.4.0) | `third_party/eigen-3.4.0/` | `Eigen/Core` |
| [OpenMesh 8.1 源码](https://www.graphics.rwth-aachen.de/software/openmesh/download/) | `build/OpenMesh-8.1/` | `CMakeLists.txt`、`src/OpenMesh/` |

Eigen 和随 SPARE 提供的 NanoFlann 直接使用头文件。OpenMesh 需要先编译为动态库并安装到 `third_party/OpenMesh/`。上游 [SPARE 使用说明](https://github.com/yaoyx689/spare/blob/15eed7dd13d06239056504c9896f0d09165bba7f/README.md) 将代码用途限定为研究。

### 3. 编译 OpenMesh 和 SPARE

在项目根目录打开 PowerShell，按顺序执行下面的命令。第一段用 `vswhere` 定位 VS 2017 自带的 CMake，第二段安装 OpenMesh，第三段使用项目的 [Windows 构建配置](third_party/spare_windows/CMakeLists.txt) 编译 SPARE。该配置在 `build/spare/compat/` 生成适配 MSVC 的 OpenMP 循环副本，保留上游源码原样。

```powershell
$root = (Get-Location).Path
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -version '[15.0,16.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio 2017 with C++ tools not found' }
$cm = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
if (-not (Test-Path -LiteralPath $cm)) { throw 'Install C++ CMake tools for Windows' }
& $cm --version
$generator = 'Visual Studio 15 2017 Win64'
New-Item -ItemType Directory -Force -Path .\build\openmesh, .\build\spare | Out-Null
```

```powershell
Push-Location .\build\openmesh
try {
    & $cm -G $generator -T host=x64 -DBUILD_APPS=OFF -DOPENMESH_BUILD_SHARED=ON "-DCMAKE_INSTALL_PREFIX=$root\third_party\OpenMesh" ..\OpenMesh-8.1
    if ($LASTEXITCODE) { throw 'OpenMesh configure failed' }
    & $cm --build . --config Release --target INSTALL -- /m:1
    if ($LASTEXITCODE) { throw 'OpenMesh install failed' }
} finally { Pop-Location }
```

```powershell
Push-Location .\build\spare
try {
    & $cm -G $generator -T host=x64 ..\..\third_party\spare_windows
    if ($LASTEXITCODE) { throw 'SPARE configure failed' }
    & $cm --build . --config Release --target spare -- /m:1
    if ($LASTEXITCODE) { throw 'SPARE build failed' }
} finally { Pop-Location }

Get-ChildItem .\bin\spare
```

编译完成后，`bin/spare/` 中应同时有 `spare.exe`、`OpenMeshCore.dll` 和 `OpenMeshTools.dll`。如果 CMake 找不到 OpenMesh，请先确认安装步骤已生成 `third_party/OpenMesh/share/OpenMesh/cmake/OpenMeshConfig.cmake`。若程序启动时提示缺少 DLL，请检查两个 DLL 是否与程序同目录，且均为 x64 Release 构建。

### 4. 用官方 test1 验证构建

回到项目根目录，使用已安装 NumPy 的 Python 运行 [test_demo.py](third_party/spare_windows/test_demo.py)。此步骤仅使用上游样例，无需患者数据。

```powershell
$python = ".\code\.venv\Scripts\python.exe"
& $python -B -I .\third_party\spare_windows\test_demo.py
```

每次运行都会在 `build/demo/test1_*/` 新建目录，保存日志、参数、拟合网格和 `verification.json`。本机复建后得到 11,292 个顶点和 22,516 个三角面，`identical_face_indices` 为 `true`，对应顶点的 RMSE 从 0.248463 降至 0.012066，单位沿用样例。请以脚本的完整校验结果判断是否通过，SPARE 在某些输入错误下也会返回退出码 0。

> `test_demo.py --check-only` 只读取最早保存在 `build/demo/` 根目录的结果。首次构建请使用上面的命令，它会自动检查本次生成的结果。

### 5. 生成和校验训练标签

完成下方的[数据准备](#准备训练数据)后，确认 `template/template.ply` 和 `template/template.npz` 属于同一版本，目标文件为 `face_aligned/patient_001/face.stl`。目标应已处于参考坐标系，保持 LPS 毫米尺度。以下命令按需选用。

```powershell
# 拟合一例。已有结果时只校验，不覆盖
& $python -B .\code\run_spare.py 001 --threads 16

# 只读检查已有结果，或者检查所有三位编号病例是否齐全
& $python -B .\code\run_spare.py --check
& $python -B .\code\run_spare.py --all --check

# 批量补齐缺失的编号病例。测试病例需要单独指定
& $python -B .\code\run_spare.py --all
& $python -B .\code\run_spare.py test
```

脚本默认使用 16 个 OpenMP 线程，每例从同一模板开始。传给 SPARE 的参数依次为采样半径 `10`、平滑权重 `0.01`、旋转权重 `0.0001`、粗阶段和细阶段 ARAP 权重 `500`、`200`、共同归一化开关 `1`。

以 `face_spared/patient_001/` 为例，`face.npz` 保存训练标签，`face.ply` 保留顶点和面索引，`face.stl` 供查看。`qc/metrics.json` 记录输入输出哈希、拟合前后距离和网格质量。程序校验会检查面索引以及「模板顶点 + 位移 ≈ 拟合顶点」。眼角、鼻翼、口角等位置的解剖对应仍需单独复核。

## 从 CT 重建网格

[ct_switch.py](code/ct_switch.py) 接受只含一个 CT 序列的 DICOM 目录，或一个 `.nii` / `.nii.gz` 文件。将示例路径换成本地输入路径。首次运行 TotalSegmentator 的 `craniofacial_structures` 任务可能需要下载权重，配置和权重保存在 `code/.totalsegmentator/`。

```powershell
& $python -B .\code\ct_switch.py ".\CTdata\example.nii.gz" --output-dir .\mesh_try\patient_001 --device cpu
```

输出为人脸 `face.stl` 和颅骨外表面 `skull_surface.stl`，坐标使用 LPS，单位为毫米。已有同名文件时脚本会停止。只需要从 CT 导出 STL 时，运行到这一步即可。

## 准备训练数据

下表用 `patient_001` 示意文件如何在各阶段之间传递。**各脚本的默认目录并不完全衔接**，请按病例编号核对文件，保留原始输入。骨和脸必须来自同一次扫描，并使用同一个刚性变换。

| 阶段 | 脚本与输入 | 输出和衔接方式 |
| --- | --- | --- |
| 网格简化 | 将重建结果复制到 `meshdata/patient_001/`，颅骨副本改名为 `skull.stl`，人脸保留 `face.stl` | [simplify_skull.py](code/simplify_skull.py) 输出 `skull_reduce/patient_001.stl`，[simplify_face.py](code/simplify_face.py) 输出 `face_reduce/patient_001.stl` |
| 刚性配准 | [allocate.py](code/allocate.py) 从 `meshdata_simplify/patient_001/` 读取 `skull.stl`、`face.stl`，用颅骨估计相对参考病例的变换 | 默认写入 `meshdata_aligned_v2/` 和 `registration_info_v2/`。下游从 `meshdata_aligned/` 读取已归档的网格 |
| 高精度人脸对齐 | 将该病例在 `registration_info_v2/transforms.npz` 中的变换应用于原始高精度人脸 | 需单独准备 `face_aligned/patient_001/face.stl`，不能用简化脸替代 |
| 模板与标签 | [build_template.py](code/build_template.py) 构建固定模板，[run_spare.py](code/run_spare.py) 将模板拟合到对齐后的高精度人脸 | `template/` 保存公共模板，`face_spared/patient_001/face.npz` 保存同拓扑的拟合顶点、位移和质检信息 |
| 预处理 | [preprocess.py](code/model/preprocess.py) 校验模板、标签和颅骨，计算网格算子与近邻映射 | `model_data/template/` 保存公共拓扑，`model_data/skull/patient_001/` 保存逐例缓存 |

配准前要将两份简化结果复制到 `meshdata_simplify/patient_001/`，分别命名为 `skull.stl` 和 `face.stl`。配准后，参考病例的颅骨仍从 `meshdata_simplify/` 读取，其他病例的颅骨从 `meshdata_aligned/` 读取。已对齐的网格无需再应用变换。

**更换数据集时请注意**，当前代码固定以 `patient_019` 为参考，使用 `patient_055` 的网格构建模板。模板生成依赖原始顶点编号，后续还会校验模板哈希。新数据集需要重新确定参考空间、构建匹配的模板并同步 [模型配置](code/model/config.py)，仅修改病例目录名无法通过校验。

## 运行单病例实验

模型用 [DiffusionNet 编码器](code/model/encoder.py) 从颅骨坐标和法向提取逐顶点特征。[骨面映射](code/model/mapping.py) 将面积加权的全局特征与每个模板点附近 16 个颅骨顶点的局部特征融合。[SpiralNet++ 解码器](code/model/decoder.py) 预测三维位移，将位移加到模板顶点上得到预测人脸，三角面连接关系保持不变。

以已备齐模板、配准结果和 SPARE 标签的 `001` 为例。以下三条命令依次生成或复用缓存、检查前向与反向传播、进行单病例拟合。

```powershell
& $python -B .\code\model\preprocess.py 001
& $python -B .\code\model\network.py 001
& $python -B .\code\model\train.py --overfit 001 --epochs 500
```

已有缓存时，可用 `preprocess.py 001 --check` 只读校验。[train.py](code/model/train.py) 默认学习率为 `0.001`，支持三种互斥的[损失方案](code/model/loss.py)。

| 参数 | 监督项 |
| --- | --- |
| `--huber-only` | 顶点位移 Huber 损失 |
| `--geometry` | 位移、面法向和边长 |
| `--laplacian`（默认） | 位移、面法向、边长和拉普拉斯坐标 |

单例模式默认在 `train_model/model年月日/` 的单例子目录中保存关键轮次及最佳结果的 STL，不保存模型权重。`patient_test` 留作独立测试。

## 多病例训练与验证

**只预览进度条**。在项目根目录执行以下命令，使用模拟数据，不导入模型、不读取病例、不写训练文件。

```powershell
.\code\.venv\Scripts\python.exe -B code/model/training_progress.py
```

多病例训练默认在交互终端原地显示总轮数进度、当前轮的训练和验证进度。第一轮完成后，按最近最多 10 轮的平均耗时估算跑至设定上限的剩余时间。续训沿用已有轮次计时，排除停机时间。估算不预判早停，不含初始基线计算及最后的导出、配对分析。每轮摘要显示加权总损失、加权前各分项、表面和顶点误差、覆盖率、学习率、梯度裁剪、最佳轮次和早停计数。传入 `--no-progress` 或重定向输出时，只保留常规日志和每轮摘要。

以下命令在项目根目录执行。使用服务器时可将已准备好的 `template/`、`model_data/`、`face_spared/`、`face_aligned/` 放在同一数据根目录，给训练和测试进程设置环境变量 `SRTP_DATA_ROOT`。预处理脚本仍沿用项目本地目录。固定的 [split.json](code/model/split.json) 含 70 例训练、12 例验证和 10 例内部留出测试。019、055 均在训练组。测试组由 029、036、039、043、047、057、081、089、091 和 `patient_test` 组成。后者可用 `preprocess.py patient_test` 单独准备缓存。`test.py` 的 summary.json 分别记录 9 例编号患者统计、`patient_test` 指标和 10 例总体统计。编号去重不能代替受试者身份核对。

```powershell
# 只读预检。缺缓存时列出需要预处理的编号并以非零状态退出
& $python -B code/model/train.py --check
& $python -B code/model/test.py --check

# 以下命令会实际训练或执行测试，按需单独使用
& $python -B code/model/train.py
& $python -B code/model/train.py --resume
& $python -B code/model/test.py
```

默认输出到项目根目录下的 `train_model/modelYYYYMMDD/`，本机为 `D:\SRTP\train_model\`。日期取首次启动训练的本地日期，配置字段 `started_at` 记录带时区的开始时间。跨日或断点续训继续使用原目录。同日新训练自动添加 `_02`、`_03` 等后缀。用 `--output 路径` 创建单独实验，后续用 `--resume 路径` 或 `test.py --run 路径` 指向该目录。无路径续训选择最近写入 last.pt 的默认实验，无路径测试选择最近完成的默认实验。多次运行测试会产生分开的输出。测试只读取预先确定的 best_assd.pt，不参与选模。命令行支持 `--device cuda:0`、`--workers`、`--seed`、`--dropout`、`--accumulation`、`--lr`、`--weight-decay`、`--scheduler` 等参数。可选安装 tensorboard 后传入 `--tensorboard`。

正式训练默认使用四项损失、AdamW、初始学习率 0.0005、权重衰减 0.0001、编码器 Dropout 0.3 和映射层 Dropout 0.1。每轮随机分成 16 组 4 例和 2 组 3 例，每组先平均梯度，再裁剪至范数 10。每轮用验证集共同区域 ASSD 调度学习率并选模，各病例等权。严格最低值更新 best_assd.pt、best_central.pt 和 best_vertex.pt。后两项分别对应中央面部 ASSD 和 SPARE 平均逐顶点误差。每轮更新 last.pt，每 50 轮保留完整检查点。history.csv、validation/、curves.png 和 summary.json 分别记录逐轮统计、分病例指标、曲线与结束判断。第 1 轮和每 50 轮导出 3 份预览，完成时导出主模型全部验证预测及交叉配对矩阵。

默认最多 500 轮。按 0.001 mm 的绝对改善阈值，学习率调度耐心值 10、冷却 2 轮、每次减半，最低 0.000001。连续 40 轮未明显改善时早停。达到上限时，若最近 10 轮均值比前 10 轮降低超过 0.001 mm 且最近 10 轮内曾刷新有效最佳值，则报告仍在改善。程序不会自动加轮。默认调度下可用 `--resume 路径 --epochs 更大总轮数` 显式延长未早停的实验。若选中轮次的训练 MPVE 和验证 ASSD 都未优于训练平均脸，摘要会提示检查优化与骨面特征。训练 MPVE 是训练过程中各病例在线统计，含 Dropout 的影响。

验证和测试对预测网格及 `face_aligned` 各按面积采样 50,000 点，种子 55001。使用 019 参考空间的 LPS 毫米坐标，不再配准。按采样点位置筛选，在对侧完整三角表面查询最近距离，两个方向均值等权。主窗口暂定为 |x| ≤ 65、y < −180、−842 ≤ z ≤ −690，中央窗口沿用 SPARE 的 |x| ≤ 56、y < −190、−842 ≤ z ≤ −701。它们是固定空间窗口，未经过解剖标注。保留全脸 ASSD 和窗口覆盖率。P95、1/2/5 mm 覆盖率按主窗口统计。边长异常比例按预测与对应 SPARE 边长比超出 [0.5, 2] 统计。

## 数据与版本管理

[.gitignore](.gitignore) 默认只放行根目录的三个项目文件、指定目录的 Python 源码、仅含编号的 `code/model/split.json`、DiffusionNet 许可证和 SPARE 的 Windows 构建文件。原始 CT、患者网格、模板、配准矩阵、标签、缓存、预测结果、虚拟环境、构建产物及 `memory/` 研究笔记都留在本地。

新增源码目录或已脱敏文档时，请同步调整忽略规则。提交前用 `git diff --cached --name-only` 检查暂存清单，并复核源码及文档中是否包含个人信息或密钥。忽略规则不会移除已经被 Git 跟踪的文件。
