# football-ai-video-analysis

电视转播足球比赛视频的 AI 分析系统。任意标准转播视频（MP4 / MOV / MKV / AVI / TS）都可通过命令行或配置传入；系统在运行时用 ffprobe 探测规格，不在代码或默认配置里写死输入路径。

## 目标

- 球员检测
- 球员跨镜头追踪
- 球衣号码识别
- 球员身份关联
- 跑动距离统计
- 最高速度和冲刺数据
- 球员热力图
- 比赛数据分析报告

## 当前状态（阶段 1：基础设施与通用视频输入框架）

阶段 1 提供可运行的输入探测、运行配置、产物契约和命令行入口。本阶段不实现球员检测、追踪、球衣号码识别、球场标定、运动指标或报告，也不引入 PyTorch、Ultralytics 或 OpenCV。

已经可以做的事：

- `football-ai probe`：用 ffprobe 读取封装、时长、分辨率、帧率、帧数、视频/音频编码和文件大小
- `football-ai run`：校验配置、探测视频，并写出统一的运行目录
- `extract_clip`：用 ffmpeg 剪切时间窗，不修改源视频
- 检测、轨迹、指标和报告文件的统一契约，供后续阶段写入

检测框字段是图像像素。距离和速度的最终单位仍是米和米/秒；标定完成之前，这些字段保持为空，不会把像素当成距离。

## 环境

- Python 3.11 或更高版本（推荐 3.12）
- ffmpeg 与 ffprobe 在 `PATH` 中。未安装时，探测和剪切会给出明确的安装提示
- 运行依赖只有 PyYAML。测试额外需要 pytest

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

macOS / Linux：

```bash
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e ".[dev]"
```

## 命令行

在仓库根目录执行。把 `<video_path>` 换成你自己的转播视频，不要把该路径写进仓库。

探测任意视频：

```bash
football-ai probe <video_path>
football-ai probe <video_path> --json
```

准备一次分析运行（只写基础设施产物，不加载模型）：

```bash
football-ai run --video <video_path> --config configs/default.yaml --output outputs/<run>
football-ai run --video <video_path> --start 12.5 --duration 30
```

也可以不安装脚本，直接用模块入口：

```bash
python -m football_ai probe <video_path> --json
python -m football_ai run --video <video_path>
```

- `--video` 覆盖配置里的 `input.video_path`。默认配置故意留空。
- `--start` 和 `--duration` 是分析时间窗，单位为秒，覆盖配置中的同名字段。省略 `--duration` 表示一直分析到视频结束。
- `--output` 是这一次运行的目录。省略时使用 `outputs/<run_id>/`。
- 省略 `--config` 时，如果当前目录有 `configs/default.yaml` 就加载它，否则使用与该文件相同的内置默认值。

启用的阶段在本阶段记为 `not_implemented`，配置里关掉的阶段记为 `skipped`。状态和耗时写入 `run_manifest.json`。这是阶段 1 的成功结果，退出码为 0。已知错误（文件不存在、ffprobe 缺失、配置无效、输出目录非空）退出码为 1，参数用法错误退出码为 2。

## 运行目录

```
outputs/<run_id>/
├── run_manifest.json      # 配置、时间窗、各阶段状态与耗时
├── video_meta.json        # ffprobe 得到的视频元数据
├── detections.jsonl       # 逐条检测（本阶段为空文件）
├── tracks.jsonl           # 逐条轨迹点（本阶段为空文件）
├── metrics_summary.json   # 米 / 米每秒的指标摘要（本阶段仅初始化）
└── players_summary.csv    # 球员汇总表头（本阶段没有数据行）
```

`outputs/` 已在 `.gitignore` 中。不要提交视频、权重或数据集。

`video_meta.json` 里的 `frame_count` 优先使用流的 `nb_frames`。流里没有这个字段时，才用 `duration_sec * fps` 估算，并把 `frame_count_estimated` 设为 `true`。时长、分辨率或帧率探测不到时会报错，不会填一个猜测值。

## 配置

`configs/default.yaml` 包含：

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `input.video_path` | `null` | 由 `--video` 或本地配置传入 |
| `input.start_sec` | `0.0` | 分析起点（秒） |
| `input.duration_sec` | `null` | 分析时长（秒）；`null` 表示直到视频结束 |
| `output.directory` | `outputs` | 未指定 `--output` 时，运行目录的父目录 |
| `runtime.device` | `auto` | `auto`、`cpu` 或 `cuda` |
| `runtime.fp16` | `true` | 后续推理使用 FP16 |
| `runtime.max_vram_gb` | `8.0` | 面向 RTX 5060 Laptop 8 GB 显存 |
| `stages.*` | `true` | `detect`、`track`、`jersey_ocr`、`calibrate`、`metrics`、`report` |

## 库接口

后续阶段可以复用这些入口：

- `football_ai.video.probe_video(path) -> VideoMetadata`
- `football_ai.video.extract_clip(source, target, start_sec=..., duration_sec=...)`
- `football_ai.video.iter_frames(metadata, start_sec=..., duration_sec=...)`
- `football_ai.pipeline.execute_run(config, ...)`

`extract_clip` 使用 ffmpeg 的流复制（`-c copy`），不重新编码，也不修改源文件。剪切点落在容器允许的关键帧上。

## 如何运行测试

```powershell
.\.venv\Scripts\python.exe -m pytest
```

```bash
.venv/bin/python -m pytest
```

单元测试用假的 ffprobe / ffmpeg 输出，不依赖本机视频。集成测试在 pytest 的临时目录里用 ffmpeg 生成一段 1 秒的合成画面；如果系统没有 ffmpeg / ffprobe，该测试会跳过。`tests/test_smoke.py` 仍然检查阶段 0 的仓库骨架。

## 目录结构

```
.
├── README.md
├── pyproject.toml
├── configs/
│   ├── .gitkeep
│   └── default.yaml
├── docs/
│   ├── collaboration-rules.md
│   ├── license-ledger.md
│   └── phase0-gates.md
├── src/football_ai/
│   ├── cli.py
│   ├── config.py
│   ├── io.py
│   ├── pipeline.py
│   ├── schemas.py
│   └── video/
└── tests/
```

## 许可证与范围

实现遵循 `docs/license-ledger.md` 与 `docs/collaboration-rules.md`：不拷贝第三方仓库源码，不提交媒体与权重。阶段 0 的环境记录和后续闸门见 `docs/phase0-gates.md`。本阶段只完成通用输入探测和运行骨架；检测流水线与模型推理不在本次范围内。
