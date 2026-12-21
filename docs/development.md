# EdgeForge 本机开发与测试

工作台、常规模型转换和 Cosmos 本机目录导入均在 `main` 分支。首次安装请先阅读 [快速开始](../README.md#quick-start)。本文说明如何复用已有环境、配置任务目录并运行回归测试。

## 启动

在 Windows PowerShell 中进入仓库根目录，执行：

```powershell
wsl.exe -d Ubuntu-22.04 --exec bash scripts/start_dev_wsl.sh
```

宿主机打开 `http://localhost:5000`。进程前台运行，按 Ctrl+C 停止；本项目没有新增开机自启设置。

Cosmos 编译请使用 Ubuntu-22.04（glibc >= 2.35）。Ubuntu-20.04 可以运行原 Web/RKNN 流程，但其系统加载器与固定 TPU-MLIR 1.28.1 wheel 的 glibc 不兼容，可能使 GNU parallel、model_tool 等进程崩溃。仅升级 Python 或补装 parallel 不能解决这个系统兼容问题。

启动脚本沿用已有 Web 虚拟环境，默认任务目录为 `/home/当前用户/.edgeforge-model-converter-dev/tasks`。该目录与原 `data/tasks` 隔离，并使用纯英文路径，满足官方 VLM 编译器内部 shell 对工作路径的要求。可用 `EDGEFORGE_DEV_STATE` 改变开发数据根目录，或用 `EDGEFORGE_DATA_DIR` 明确指定任务目录。两者均应使用服务可写的 ASCII 路径。

服务启动后不会自动安装编译器、下载模型或创建转换任务。编辑 Python 后手动重启服务即可生效；请在当前转换结束或取消完成后重启。

## 启用本地 HF 目录测试

只有管理员明确授权的模型根目录才可导入。配置示例：

```bash
# 在仓库根目录执行
export EDGEFORGE_MODEL_ROOTS=/mnt/d/models
export EDGEFORGE_LLM_PYTHON=/path/to/cosmos-compiler-venv/bin/python
bash scripts/start_dev_wsl.sh
```

将示例路径替换为实际模型根目录和独立编译环境。模型目录应包含完整原始 safetensors 权重与 tokenizer/processor。打开 **模型转换 → Sophon → BM1684X → Cosmos Reason 2 2B**，输入服务可见的模型目录绝对路径，点击 **检查目录与编译环境**。

本机长期使用的环境变量可保存为项目内 `data/dev.env`，每行使用 `export 变量名=值` 的 Bash 语法。开发启动脚本会读取该文件；`data/` 已被 Git 忽略，因此本机路径不会进入提交。也可通过 `EDGEFORGE_DEV_CONFIG` 指定其他可信的本地配置文件。

`EDGEFORGE_LLM_PYTHON` 指向专门的 Python 3.10 环境，需通过 `server/vlm_worker.py --probe`。编译环境要求见 [Cosmos 转换指南](cosmos_reason2.md)；`scripts/setup_cosmos_compiler.sh` 是手动安装入口。单纯启动网站或通过轻量测试不表示已满足真实编译条件。

## 轻量测试

WSL 中运行：

```bash
# 在仓库根目录执行，VENV_DIR 可以指向其他已安装测试依赖的环境
VENV_DIR="${VENV_DIR:-/home/$(id -un)/.edgeforge-model-converter-venv-py310}"
"$VENV_DIR/bin/python" -m pytest -q -ra
```

没有现成环境时，按 [测试指南](testing.md) 建立独立测试环境。测试命令会报告实际 skipped 原因。

Windows 项目根目录中可单独运行 JavaScript 和浏览器回归：

```powershell
npm ci --prefix tests/ui
node tests/ui/cv_precision_unit.cjs
node tests/ui/vlm_dom_unit.cjs
node tests/ui/node_modules/playwright/cli.js install chromium
$env:EDGEFORGE_UI_URL = 'http://localhost:5000'
node tests/ui/vlm_workflow.cjs
node tests/ui/workbench_layout.cjs
```

运行浏览器脚本前先启动工作台。`vlm_workflow.cjs` 模拟任务接口，结果写入系统临时目录的 `edgeforge-vlm-ui`。`workbench_layout.cjs` 在五种视口下访问实际工作台，截图写入 `edgeforge-layout`，可能包含已有任务文件名。两者都不会触发编译，可用 `EDGEFORGE_UI_OUTPUT` 指定输出目录。真实转换、SDK 原生模块构建与板端推理仍需分别测试。

推送至 `main` 或 `dev` 都会触发 [轻量 CI](../.github/workflows/lightweight-ci.yml)。检查范围见 [测试说明](testing.md)。
