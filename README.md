<a id="top"></a>

<div align="center">
  <p><img src="./docs/assets/edgeforge-banner.png" alt="EdgeForge — One of ILLUSIA’s Creations" width="100%" /></p>

  <h1>EdgeForge</h1>
  <p><strong>从训练权重到 RKNN 和 BModel，随模型交付 Python SDK。</strong></p>
  <p>
    <a href="https://github.com/EchoSixHIYA/edgeforge-model-converter/actions/workflows/lightweight-ci.yml"><img src="https://github.com/EchoSixHIYA/edgeforge-model-converter/actions/workflows/lightweight-ci.yml/badge.svg?branch=main" alt="Lightweight CI" /></a>
    <a href="#models"><img src="https://img.shields.io/badge/Rockchip-RKNN-2254d1?style=flat-square" alt="Rockchip RKNN" /></a>
    <a href="#models"><img src="https://img.shields.io/badge/Sophon-BModel-087c68?style=flat-square" alt="Sophon BModel" /></a>
    <a href="./sdk_template/pyproject.toml"><img src="https://img.shields.io/badge/Python_SDK-2.2.0-334155?style=flat-square" alt="Python SDK 2.2.0" /></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--only-334155?style=flat-square" alt="AGPL-3.0-only" /></a>
  </p>
  <p>
    <a href="#quick-start">快速开始</a> · <a href="#sdk">板端推理</a> · <a href="#screenshots">工作台</a> · <a href="#models">模型与芯片</a> · <a href="#api">转换 API</a> · <a href="#documentation">文档</a> · <a href="./CHANGELOG.md">更新记录</a> · <a href="#community">交流</a>
  </p>
</div>

EdgeForge 是一个自托管的模型转换工作台。你在电脑上选择芯片和模型架构，提交训练权重。转换完成后，把 SDK 包复制到开发板，按包内说明安装依赖，即可运行随附的推理示例。

以 **YOLOv8 目标检测** 为例：上传 `best.pt`，工作台调用该架构的导出器，生成适合目标编译器的 ONNX，再为 RK3588 编译出 `.rknn`，或为 BM1684 / BM1684X 编译出 `.bmodel`。两种产物都可以通过 `YoloV8("model").predict(...)` 调用。

![在 EdgeForge 里为 RK3588 转换 YOLOv8，输入尺寸为 1920 × 1088](./docs/assets/workbench-rknn.png)

<a id="quick-start"></a>

## 跑通第一次转换

准备一份 YOLOv8 **检测**权重 `best.pt` 和一块 RK3588 开发板。导出与编译在 Linux x86_64 电脑上完成，不需要先连接开发板。Windows 可使用 WSL2 Ubuntu 22.04。

### 1. 在转换机启动工作台

已有环境时，在仓库根目录执行 `bash scripts/start_dev_wsl.sh`，然后打开 [localhost:5000](http://localhost:5000/)。首次安装请先展开下面的步骤。

<details>
<summary><strong>首次安装 · Ubuntu 22.04 / Python 3.10</strong></summary>

在 Ubuntu 终端中准备基础工具，克隆仓库：

```bash
sudo apt update
sudo apt install -y git python3.10-venv python3-pip build-essential cmake parallel
git clone https://github.com/EchoSixHIYA/edgeforge-model-converter.git
cd edgeforge-model-converter
mkdir -p wheels
```

要转换 RKNN，先从 [RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2) 取得与 **Linux x86_64、CPython 3.10** 匹配的 Toolkit2 wheel，放入 `wheels/`。本项目使用过的版本为 2.3.2。板端的 Lite2 wheel 不能代替转换机上的 Toolkit2。

```bash
bash scripts/setup_wsl.sh
```

脚本创建 Web 虚拟环境，下载模型仓库并准备各架构依赖。没有匹配的 Toolkit2 wheel 时，网页仍能启动，但不能编译 RKNN。

**需要算能支持时**，按模型安装额外环境：

- 常规 BModel 转换：执行 `bash scripts/setup_sophon.sh`，安装独立的 TPU-MLIR 1.28.1 环境并准备 Sophon Demo。
- Cosmos Reason 2：按 [Cosmos 编译环境与模型目录](./docs/cosmos_reason2.md) 配置独立解释器和可读目录。

最后启动服务：

```bash
bash scripts/start_dev_wsl.sh
```

</details>

<details>
<summary>Windows 用户：从 PowerShell 启动 WSL 中已有的工作台</summary>

在 Windows 的仓库根目录执行，发行版名称按本机实际情况替换：

```powershell
wsl.exe -d Ubuntu-22.04 --exec bash scripts/start_dev_wsl.sh
```

保持终端开启，在 Windows 浏览器访问 [http://localhost:5000](http://localhost:5000/)。前台服务按 `Ctrl+C` 停止，不会注册开机自启。

</details>

展开工作台的 **环境状态**，确认此例中的 Rockchip 已就绪。也可以访问 [环境检查接口](http://localhost:5000/health)，查看 `rockchip.ready`、`sophon.ready` 或 `sophon.vlm.ready`。只做 RKNN 时无需安装算能工具链。

### 2. 提交 `best.pt`

1. 打开 **模型转换**，选择 **Rockchip → RK3588 → YOLOv8 · 目标检测**。
2. 拖入 `best.pt`，第一次保留浮点精度和默认输入尺寸，点击 **开始转换**。
3. 在 **最近任务** 查看进度。状态变为 **已完成** 后，下载 **SDK 包**，复制到 RK3588 并解压。

如果训练的是分割、姿态或旋转框模型，请选对应的 Seg、Pose 或 OBB 架构。它们的文件都可能叫 `best.pt`，但输出张量和后处理不同。

<a id="sdk"></a>

### 3. 在开发板运行示例

在解压后的 SDK 根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
bash install.sh
python example.py
```

YOLOv8 示例读取包内的 `test.jpg`，打印检测结果并生成 `result.jpg`。换成自己的图片时，可以直接在业务代码里调用 SDK：

```python
from edgeforge_sdk import YoloV8

with YoloV8("model") as detector:
    detections = detector.predict("test.jpg", confidence=0.25, iou=0.45)
    for item in detections:
        print(item.label, item.score, item.box)
    detector.draw("test.jpg", detections, "result.jpg")
```

`item.box` 是原图上的 `(x1, y1, x2, y2)`。没有检测到目标时，`predict()` 返回空列表。需要接入其他架构时，先看对应包内的 `example.py`，再查 [SDK 接口和返回类型](./sdk_template/SDK_README.md)。

| 目标板 | 运行前需要准备 |
| --- | --- |
| Rockchip · RKNN | ARM64 Linux、匹配的 NPU 驱动和 `librknnrt`。安装脚本按 Python 版本选择包内的 RKNN-Toolkit-Lite2 wheel。 |
| Sophon · 常规 BModel | 让运行示例的 Python 环境能够导入 `sophon.sail`。若板端已有配置好的虚拟环境，直接激活它再运行 `bash install.sh`。 |
| Sophon · Cosmos | 单独准备 Python 3.10+、libsophon 运行库和开发文件。按 [VLM SDK 指南](./sdk_template/VLM_README.md) 执行 `bash install.sh --vlm`。 |

**下载“模型”还是“SDK 包”？** 第一次部署选 SDK 包，它包含模型、配置、安装脚本和调用示例。只需要编译文件时才选“模型”。已集成 SDK 的程序更新权重时，建议替换整个 `model/` 目录，避免继续使用旧标签或旧输入尺寸。

<a id="screenshots"></a>

## 工作台怎么用

| 页面 | 在这里完成什么 |
| --- | --- |
| [模型转换](http://localhost:5000/#converter) | 选择目标和架构。工作台根据架构显示文件上传或本机目录，以及对应的编译参数。 |
| [任务中心](http://localhost:5000/#jobs) | 按文件名、任务 ID、模型或芯片搜索，结合状态筛选，查看失败原因，下载模型和 SDK。 |
| [模型目录](http://localhost:5000/#catalog) | 先按芯片查可用架构、权重格式和精度，再点 **去配置** 带入转换页。 |
| [SDK 指南](http://localhost:5000/#delivery) | 查板端安装命令和调用示例，或直接进入任务中心查看已完成的任务。 |

连续转换同一批权重时，提交成功后会保留厂家、芯片、架构和输入尺寸，清空文件并恢复浮点优先。切换页面不会清空当前表单。

<details>
<summary>查看实机截图：模型目录、算能转换、任务中心和 SDK 指南</summary>

**模型目录** · 同一架构在不同芯片上可用的精度可能不同。

![按芯片、架构与输入格式查询的模型目录](./docs/assets/model-catalog.png)

**模型转换** · 选择 BM1684 后，以 FP32 编译矩形输入的 YOLOv8。

![Sophon BM1684 的 YOLOv8 FP32 配置](./docs/assets/workbench-sophon.png)

**任务中心** · 同名权重可以通过芯片、尺寸、时间和任务 ID 区分。

![搜索历史任务并下载模型与 SDK](./docs/assets/conversion-history.png)

**SDK 指南** · 常规模型与 Cosmos 分别提供安装和运行命令。

![部署到目标板的 SDK 安装与调用指南](./docs/assets/sdk-guide.png)

</details>

完整操作步骤见 [工作台使用指南](./docs/workbench.md)。

<a id="models"></a>

## 选择模型、芯片和精度

### 我手里的权重能转吗？

工作台按训练架构调用专用导出器。下表列出项目覆盖的模型系列；具体组合请在 **模型目录** 选择厂家和芯片查询，或通过 [`GET /api/catalog`](http://localhost:5000/api/catalog) 读取。

| 任务 | 模型系列 |
| --- | --- |
| 目标检测 | YOLOv5 / v6 / v7 / v8 / v9 / v10、YOLO11、YOLOv12、YOLOX、PP-YOLOE |
| 分割、姿态、旋转框 | YOLOv5 Seg、YOLOv8 Seg / Pose / OBB、YOLOv9 Seg、YOLO11 OBB、PP-LiteSeg、DeepLabV3+、MobileSAM |
| 分类、人脸与文字 | MobileNet V2、ResNet-50、YOLOv8 Cls、RetinaFace、LPRNet、PP-OCRv4 |
| 声音与图文 | YAMNet、CLIP、YOLO-World V2 |
| 视觉语言生成 | Cosmos Reason 2 2B（Qwen3-VL 架构） |

### BM1684 和 BM1684X 该选什么精度？

以下是常规图像模型的选择。先用浮点结果对照原模型，再根据板端速度和精度决定是否量化。

| 目标 | 浮点选项 | INT8 |
| --- | --- | --- |
| Rockchip RKNN | `fp` | 按芯片和架构提供 |
| Sophon BM1684 | FP32 · `f32` | 按架构提供 |
| Sophon BM1684X | FP32 · `f32`、部分架构可选 FP16 · `f16` | 按架构提供 |

**INT8 需要手动选择。** 支持的图像模型会使用 RKNN Model Zoo 内置的 20 张 COCO 图片校准，无需另传校准集。校准图片可能与业务场景不同，请用同一批现场图片对比量化前后的结果。

### 1920 × 1080 的相机画面怎么填？

支持自定义尺寸的 YOLO 架构可以填 **宽 1920、高 1088**。模型输入宽高需对齐到 32 的倍数，原图仍然可以是 1920 × 1080。SDK 负责缩放、补边和坐标还原。

- 工作台和 SDK 的 `input_size` 采用 `[宽, 高]`，此例为 `[1920, 1088]`。
- 导出的 NCHW 张量形状是 `[1, 3, 1088, 1920]`。如果和请求不符，服务会在编译前报告差异。
- 固定输入的架构只显示尺寸。已编译模型要改变输入尺寸，需要重新转换。

### Cosmos 的 Hugging Face 目录在哪里填？

在转换机本机打开 **模型转换 → Sophon → BM1684X → Cosmos Reason 2 2B**，上传区域会变成目录输入框。填写服务进程可见的绝对路径，选择 W4BF16、W8BF16 或 BF16，设置上下文和视觉预算，再点击 **检查目录与编译环境**。预检通过后才能提交，修改参数后需要重新检查。

![选择 Cosmos 后的 Hugging Face 本机目录、低内存预设和预检入口](./docs/assets/workbench-vlm.png)

这条链路由 TPU-MLIR 编译多张计算图，原始 safetensors 留在本机。若提示目录导入未开启，请按 [Cosmos 转换指南](./docs/cosmos_reason2.md) 配置 `EDGEFORGE_MODEL_ROOTS` 和 `EDGEFORGE_LLM_PYTHON`。需要为局域网提供图文或视频推理时，见 [Cosmos 板端 Web 服务](./deploy/cosmos_service/README.md)。

<a id="api"></a>

## 用 API 提交转换

下面的 Bash 示例在 `best.pt` 所在目录执行。它会创建真实的 RK3588 转换任务。服务通过 HTTP `202` 返回任务对象，其中的 `id` 用于后续查询和下载。

```bash
base_url=http://localhost:5000
curl -fsS "$base_url/api/tasks" \
  -F vendor=rockchip -F platform=rk3588 \
  -F architecture=yolov8 -F precision=fp \
  -F input_width=1920 -F input_height=1088 \
  -F 'model=@best.pt'
```

将返回的完整 `id` 填到下面的命令。使用默认尺寸时可省略宽高两个字段，固定尺寸的模型不要传这两个字段。

```bash
task_id='替换为上一步返回的完整任务 ID'
curl -fsSN "$base_url/api/tasks/$task_id/events"
```

事件流在任务结束时关闭。确认最后一条事件的 `status` 是 `completed`，再下载 SDK：

```bash
curl -fsS "$base_url/api/tasks/$task_id/download/package" -o sdk.zip
```

<details>
<summary>全部转换接口与请求格式</summary>

| 方法和路径 | 用途 |
| --- | --- |
| `GET /health` · `GET /api/catalog` | 查看工具链状态、模型元数据与芯片精度组合 |
| `POST /api/tasks` | 用 multipart 表单提交一份模型权重，请求体上限 4 GiB |
| `GET /api/tasks` · `GET /api/tasks/{id}` | 查询任务列表或单个任务，失败原因见 `message` |
| `GET /api/tasks/{id}/events` | 订阅 SSE，读取 `status`、`progress` 和 `message` |
| `GET /api/tasks/{id}/download/model` | 下载编译产物 |
| `GET /api/tasks/{id}/download/package` | 下载 SDK 压缩包 |
| `POST /api/vlm/preflight` · `POST /api/vlm/tasks` | 本机 JSON 预检和创建 Cosmos 任务 |
| `POST /api/tasks/{id}/cancel` | 取消排队中或运行中的 Cosmos 任务 |
| `GET /api/tasks/{id}/download/log` · `GET /api/tasks/{id}/download/manifest` | 下载 Cosmos 编译日志或构建清单 |

Cosmos 目录导入、任务操作与下载仅限本机。提交 JSON 和取消任务需要 `X-EdgeForge-Local-Import: 1` 请求头，参数和示例见 [VLM JSON API](./docs/cosmos_reason2.md#json-api)。

</details>

## 运行与维护

启动脚本 `scripts/start_dev_wsl.sh` 会读取仓库内的 `data/dev.env`。该文件由 Bash 加载，使用 `export 名称=值`，只保存可信的本机配置，不提交到 Git。

| 设置 | 作用 |
| --- | --- |
| `PORT` | 服务端口，默认 `5000` |
| `EDGEFORGE_DATA_DIR` | 任务记录、上传权重和编译产物，默认 `/home/<用户>/.edgeforge-model-converter-dev/tasks` |
| `VENV_DIR` · `SOPHON_VENV` | Web / RKNN 的 Python 环境和常规 BModel 编译环境 |
| `EDGEFORGE_MODEL_ROOTS` · `EDGEFORGE_LLM_PYTHON` | 允许导入的本地模型根目录和 Cosmos 编译解释器 |

转换队列在进程内串行执行，Gunicorn 请保持 **1 个 worker**。重启前先检查任务中心：排队、运行或取消中的任务不会在重启后续跑。更换数据目录不会迁移旧记录，历史列表为空时请先核对服务启动时打印的路径。

默认监听 `0.0.0.0:5000`。请限制到本机或可信网络，仅提交可信来源的模型文件。

<a id="documentation"></a>

## 继续阅读

| 需求 | 文档 |
| --- | --- |
| 操作工作台、查找失败原因 | [工作台使用指南](./docs/workbench.md) · [版本更新](./CHANGELOG.md) |
| 把模型接入自己的程序 | [Python SDK](./sdk_template/SDK_README.md) · [SDK API](./转换接入文档/SDK_API.md) · [多模态 SDK](./sdk_template/VLM_README.md) |
| 为新架构接入导出器和后处理 | [模型仓库接入指南](./转换接入文档/MODEL_REPOSITORY_INTEGRATION.md) · [算能接入说明](./转换接入文档/SOPHGO_BM1684X.md) |
| 调试和贡献 | [开发环境](./docs/development.md) · [测试与验收](./docs/testing.md) · [浏览器回归](./tests/ui/README.md) |

<details>
<summary>项目结构与上游依赖</summary>

| 路径 | 职责 |
| --- | --- |
| [server/catalog.py](./server/catalog.py) | 模型架构、输入格式、芯片与精度的对应关系 |
| [server/exporters.py](./server/exporters.py) · [server/backends/](./server/backends/) | 架构专用导出和厂家编译后端 |
| [server/tasks.py](./server/tasks.py) · [server/pipeline.py](./server/pipeline.py) | 任务持久化、进度、产物校验和打包 |
| [sdk_template/](./sdk_template/) | 随转换结果分发的 Python SDK、安装器和运行时 |
| [templates/](./templates/) · [static/](./static/) | Flask 工作台的页面、交互和样式 |

项目使用 [RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo)、[RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2)、[Sophon Demo](https://github.com/sophgo/sophon-demo)、[TPU-MLIR](https://github.com/sophgo/tpu-mlir) 和 [LLM-TPU](https://github.com/sophgo/LLM-TPU) 提供的工具及参考实现。

</details>

<a id="community"></a>

## 交流与反馈

[提交 GitHub Issue](https://github.com/EchoSixHIYA/edgeforge-model-converter/issues) 时，请附上模型架构、目标芯片、转换精度、输入尺寸和失败阶段。贴日志前请隐去本机路径与敏感信息。

<div align="center">
  <p><a href="http://qm.qq.com/cgi-bin/qm/qr?_wv=1027&amp;k=yhumUMDD9PmyYFWdXWUb_x7hM5trFQY8&amp;authKey=Pw3HBGT7GwMinTQnuFGfnpf0aRSzXOJKcAiujVP1%2BXMpjheAKrncTRivicBJxpjV&amp;noverify=0&amp;group_code=869500475"><strong>加入 QQ 交流群 · 869500475</strong></a></p>
  <a href="http://qm.qq.com/cgi-bin/qm/qr?_wv=1027&amp;k=yhumUMDD9PmyYFWdXWUb_x7hM5trFQY8&amp;authKey=Pw3HBGT7GwMinTQnuFGfnpf0aRSzXOJKcAiujVP1%2BXMpjheAKrncTRivicBJxpjV&amp;noverify=0&amp;group_code=869500475"><img src="./docs/assets/community-qq-qr.jpg" alt="QQ 群 869500475 二维码" width="220" /></a>
</div>

## 许可证

EdgeForge 自有代码及 SDK 使用 [GNU AGPL v3.0（AGPL-3.0-only）](./LICENSE)。第三方模型、参考实现和运行库遵循各自的许可证。

<p align="right"><a href="#top">返回顶部 ↑</a></p>
