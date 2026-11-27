# football-ai-video-analysis

电视转播足球比赛视频的 AI 分析系统。任意标准转播视频（MP4 / MOV / MKV 等）都可通过命令行或配置传入；系统在运行时自动探测规格，不在代码或默认配置里写死输入路径。

## 目标

- 球员检测
- 球员跨镜头追踪
- 球衣号码识别
- 球员身份关联
- 跑动距离统计
- 最高速度和冲刺数据
- 球员热力图
- 比赛数据分析报告

## 当前状态（阶段 0：准备与闸门）

阶段 0 已完成：本机环境盘点、本地虚拟环境、三方协作规范、许可证台账、验收闸门，以及可运行的最小仓库骨架。尚未安装 PyTorch / YOLO，也尚未写入检测、追踪、OCR 或标定等业务实现。

主分析底座选定为 [COSMIC-DAWN-PH/football-analysis](https://github.com/COSMIC-DAWN-PH/football-analysis) 及其上游 [mradovic38/football-analysis](https://github.com/mradovic38/football-analysis)（MIT）。进入阶段 1 之前，需要先安装 Python 3.12（或 3.11）和 ffmpeg / ffprobe。详见 `docs/phase0-gates.md` 与 `docs/license-ledger.md`。

## 目录结构

```
.
├── README.md
├── pyproject.toml
├── configs/                  # 运行配置（不写死视频路径）
├── docs/
│   ├── collaboration-rules.md
│   ├── license-ledger.md
│   └── phase0-gates.md
├── src/football_ai/
│   └── __init__.py
└── tests/
    └── test_smoke.py
```

本地 `.venv/`、模型权重和媒体文件已被 `.gitignore` 忽略，请勿提交到 GitHub。

## 如何运行测试

在仓库根目录：

```powershell
.\.venv\Scripts\python.exe -m pytest
```

若尚未创建虚拟环境（需要本机已安装 Python 3.11+）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip pytest
.\.venv\Scripts\python.exe -m pytest
```

`pyproject.toml` 已配置 `pythonpath = ["src"]`，阶段 0 不必以可编辑模式安装本包，也不必安装深度学习依赖。
