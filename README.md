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

## 当前状态（阶段 2：球员与足球目标检测）

阶段 1 的输入探测、运行配置和产物契约仍然是入口。阶段 2 在此之上实现 **detect**：对任意转播视频做球员与足球检测，并把每一帧的结果写入 `detections.jsonl`。

尚未实现，启用后仍记为 `not_implemented`：

- 跨镜头追踪
- 球衣号码识别
- 球场标定（米制）
- 跑动距离、速度与冲刺
- 热力图与比赛报告

检测框是图像像素。距离和速度的最终单位仍是米和米/秒；标定完成之前，这些字段保持为空，不会把像素当成距离。

已经可以做的事：

- `football-ai probe`：用 ffprobe 读取封装、时长、分辨率、帧率、帧数、视频/音频编码和文件大小
- `football-ai run`：校验配置、探测视频、运行已启用的阶段，并写出统一的运行目录
- `detect`：按批读取帧，用可替换的检测器输出球员 / 门将 / 裁判 / 足球框；默认后端是 Ultralytics
- `extract_clip`：用 ffmpeg 剪切时间窗，不修改源视频

## 环境

- Python 3.11 或更高版本（推荐 3.12）
- ffmpeg 与 ffprobe 在 `PATH` 中。未安装时，探测和剪切会给出明确的安装提示
- 基础运行依赖只有 PyYAML。测试额外需要 pytest
- 真正跑检测时再安装可选的 `ml` 额外依赖（Ultralytics、PyTorch、OpenCV headless）。不装也能跑通单元测试和 `probe`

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

需要检测时（会安装 `ultralytics`、`torch`、`opencv-python-headless`）：

```bash
.venv/bin/pip install -e ".[ml]"
```

RTX 5060 8 GB 显存请使用带 CUDA 的 PyTorch 轮子，并保持配置里的 FP16。`runtime.device: auto` 在没有 CUDA 时会改用 CPU，并以 FP32 推理，不会假装自己在用半精度。显存不够时，把 `detection.batch_size` 或 `detection.imgsz` 调小。默认组合是 `yolo11s.pt`、`imgsz: 960`、`batch_size: 8`、FP16。

## 命令行

在仓库根目录执行。把 `<video_path>` 换成你自己的转播视频，不要把该路径写进仓库。

探测任意视频：

```bash
football-ai probe <video_path>
football-ai probe <video_path> --json
```

探测之后跑检测（`stages.detect` 默认为 true）。模型名和视频路径都在运行时传入，仓库里不放权重、也不写死某场比赛：

```bash
football-ai run --video <video_path> --config configs/default.yaml --output outputs/<run>
football-ai run --video <video_path> --start 12.5 --duration 30
football-ai run --video <video_path> --model yolo11s.pt --frame-stride 2 --max-frames 300
football-ai run --video <video_path> --save-annotated --device auto
football-ai run --video <video_path> --device cpu --frame-stride 5 --max-frames 50
```

`--model` 覆盖 `detection.model`。若 `detection.weights_dir`（默认 `weights/`）里已有同名文件，就用本地文件；否则把名字交给 Ultralytics 解析（官方 `yolo11s.pt` 可能在第一次运行时下载到本机缓存，不会写进 Git）。`--frame-stride` 是窗口内每隔多少帧检测一次，`--max-frames` 是最多处理多少帧。`--save-annotated` 在运行目录里额外写出 `annotated_detections.mp4`。`--device` 为 `auto`、`cpu` 或 `cuda`。

也可以不安装脚本，直接用模块入口：

```bash
python -m football_ai probe <video_path> --json
python -m football_ai run --video <video_path>
```

- `--video` 覆盖配置里的 `input.video_path`。默认配置故意留空。
- `--start` 和 `--duration` 是分析时间窗，单位为秒，覆盖配置中的同名字段。省略 `--duration` 表示一直分析到视频结束。
- `--output` 是这一次运行的目录。省略时使用 `outputs/<run_id>/`。
- 省略 `--config` 时，如果当前目录有 `configs/default.yaml` 就加载它，否则使用与该文件相同的内置默认值。

`detect` 完成后状态是 `succeeded`（检测已完成）。追踪、号码、标定、指标和报告仍是 `not_implemented`。配置里关掉的阶段是 `skipped`。状态、耗时和检测统计写入 `run_manifest.json`。已知错误（文件不存在、ffprobe 缺失、未安装 `ml` 额外依赖、配置无效、输出目录非空、检测阶段失败）退出码为 1，参数用法错误退出码为 2。只想生成运行目录、不跑模型时，把 `stages.detect` 设为 `false`。

## 运行目录

```
outputs/<run_id>/
├── run_manifest.json      # 配置、时间窗、各阶段状态与耗时
├── video_meta.json        # ffprobe 得到的视频元数据
├── detections.jsonl       # 每个处理过的帧一行检测结果
├── tracks.jsonl           # 逐条轨迹点（追踪阶段仍为空文件）
├── metrics_summary.json   # 米 / 米每秒的指标摘要（指标阶段仍只初始化）
├── players_summary.csv    # 球员汇总表头（指标阶段没有数据行）
└── annotated_detections.mp4   # 仅当保存标注视频时出现
```

`detections.jsonl` 的每一行是一帧，框坐标是像素：

```json
{"frame_idx": 25, "timestamp_sec": 1.0, "detections": [{"bbox_xyxy": [10.0, 20.0, 40.0, 80.0], "confidence": 0.9, "class_id": 0, "class_name": "player"}]}
```

`frame_idx` 是源视频里的帧号。没有目标的帧也会写一行，`detections` 为空数组。`class_id` 是模型自己的类别编号，`class_name` 是 `class_map` 映射之后的名字。

`run_manifest.json` 里 detect 阶段的 `metrics` 包含 `frames_processed`、`total_detections`、`detections_by_class`、`device_used`、`fp16_used`、`model` 和 `elapsed_sec`。阶段本身的 `status` 为 `succeeded` 表示这一阶段已完成。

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
| `runtime.device` | `auto` | `auto`、`cpu` 或 `cuda`。`auto` 有 CUDA 用 CUDA，否则 CPU |
| `runtime.fp16` | `true` | CUDA 上用 FP16；CPU 上实际仍是 FP32 |
| `runtime.max_vram_gb` | `8.0` | 面向 RTX 5060 Laptop 8 GB 显存 |
| `detection.backend` | `ultralytics` | 当前唯一后端；`Detector` 接口留给以后替换 |
| `detection.model` | `yolo11s.pt` | 模型名或本地权重路径，不入库 |
| `detection.weights_dir` | `weights` | 优先使用这里的同名权重文件 |
| `detection.conf_threshold` | `0.25` | 置信度阈值 |
| `detection.iou_threshold` | `0.45` | NMS IoU 阈值 |
| `detection.imgsz` | `960` | 推理边长 |
| `detection.batch_size` | `8` | 每批帧数，不把整场视频读进内存 |
| `detection.frame_stride` | `1` | 窗口内每隔多少帧检测一次 |
| `detection.max_frames` | `null` | 最多处理多少帧；`null` 表示不额外截断 |
| `detection.save_annotated_video` | `false` | 为 true 时写出 `annotated_detections.mp4` |
| `detection.class_map` | 见配置文件 | COCO 的 `person`→`player`、`sports ball`→`ball`，以及自定义的 `player` / `goalkeeper` / `referee` / `ball` |
| `stages.*` | `true` | `detect` 会运行；其余阶段仍是 `not_implemented` |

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
│   ├── detection/
│   ├── pipeline.py
│   ├── schemas.py
│   └── video/
└── tests/
```

## 许可证与范围

实现遵循 `docs/license-ledger.md` 与 `docs/collaboration-rules.md`：不拷贝第三方仓库源码，不提交媒体与权重。阶段 0 的环境记录和后续闸门见 `docs/phase0-gates.md`。检测通过 Ultralytics 的 Python API 调用，不把上游仓库的源码或 `*.pt` 权重复制进本仓库。基础安装不依赖 PyTorch；只有安装 `ml` 额外依赖后才会加载模型。
