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

## 当前状态（阶段 6 报告 + 单场数据质量 + 标准轨迹导出）

阶段 1 的输入探测和运行目录、阶段 2 的 **detect**、阶段 3 的 **track**、阶段 4 的 **jersey_ocr**、阶段 5 的 **calibrate** 和 **metrics** 仍然是入口。阶段 6 实现 **report**。`roles` 接在 `detect` 之后，把默认模型标成球员的人分成球员、门将、裁判和场边人员。`quality` 接在 `report` 之后，只读已经写好的运行目录。`export_tracks` 再接在 `quality` 之后，同样只追加标准轨迹文件。

`calibrate` 用白线几何和单应矩阵，把每个镜头里的脚点（检测框底边中点）投到可配置的标准球场上，默认 105 m × 68 m。镜头一切换就重新拟合；拟合失败、特写或质量不够时，`pitch_x_m` 和 `pitch_y_m` 一起保持为空，不猜测位置，也不沿用上一个机位的矩阵。

`metrics` 只在这些米制坐标上计算跑动距离（米）、最高速度（米/秒）和冲刺，并画出落在球场平面上的热力图。切镜头、标定空档和缺测不会被当成位移。速度和冲刺先做 Savitzky–Golay 平滑。没有标定轨迹的球员，距离、速度和冲刺保持为空，而不是写成 0。

`report` 读取这一次运行已经写出的轨迹、身份、标定、`metrics_summary.json`、`players_summary.csv` 和热力图索引，生成 `report.json` 与可在本地打开的 `report.html`。它不另算一套距离。号码识别是 `noop`、部分镜头没有标定、或没有热力图时，报告仍然可以完成。没有米制轨迹的球员在报告里距离、速度和冲刺仍为空，不是 0。支撑轨迹短于 `metrics.sprint_min_duration_sec`，或标定样本少于 `report.min_speed_samples` 时，最高速度会带一句提示，数值本身不改写。

`quality` 在报告完成后再读 `report.json`、`calibration.json`、`tracks.jsonl`、`identities.json`、`metrics_summary.json`、`run_manifest.json` 和 `video_meta.json`，写出 `quality_report.json` 与 `quality_report.html`。它不改写已有的比赛产物，也不把未知记成 0。镜头只要有一帧通过阈值就算有效，所以质量报告同时给出镜头级、帧级和点级三个比例。`football-ai quality --run-dir <已有运行目录>` 可以在不重跑检测、追踪、标定、指标和比赛报告的情况下，给以前已经跑完的目录补上这两份文件。

`export_tracks` 读取 `tracks.jsonl`、`identities.json`、`calibration.json`、`run_manifest.json` 和 `video_meta.json`，写出 `standard_tracks.jsonl`、`standard_tracks_meta.json` 和 `standard_tracks.csv`。它不改写已有的比赛产物，也不读 `players_summary.csv`。每一行是 `tracks.jsonl` 里真实分析过的一帧，时间戳用该帧的 `timestamp_sec`，不把坐标复制到没有分析过的 0.1 秒格子上。采样率按这些时间戳的间隔计算，`sampling_method` 为 `actual_frames_only`。配置里的 `detection.frame_stride` 不参与计算。这一阶段不把结果重做成 10 FPS，也不声称文件是一份完整的 10 FPS 采样。`player_id` 在有俱乐部名单之前保持为空，不会把 `player_key` 抄进去。号码和号码置信度未知时为空，不写成 0；号码置信度只来自身份，不用检测置信度填。`tracks.jsonl` 里已经有的框算检测，即使米制坐标为空也是 `is_detected=true`、`source=detected`，不会说成推断，也不会为该帧没有出现的人补一行。

源坐标的原点在近端边线与左侧球门线的交点，x 沿球场长度指向另一侧球门线，y 从近端边线指向远端边线。导出原点是球场中心。只有 `pitch_x_m` 和 `pitch_y_m` 都不是空时才换算：`x = pitch_x_m - pitch_length_m/2`，`y = pitch_y_m - pitch_width_m/2`。长和宽读这一次运行的 `calibration.json`。任一源坐标为空时，x 和 y 保持为空，不会把空当成 0 再相减。超出球场的点保留，y 轴不翻转。`stages.export_tracks: false` 时这一阶段记为 `skipped`。`football-ai export-tracks --run-dir <已有运行目录>` 可以给这次改动之前已经跑完的目录补上这三份文件。`--match-id` 可以省略；省略时 `match_id` 为空，`run_id` 仍会写入。不会从视频文件名编造比赛名。

检测框仍是图像像素。距离和速度在对应镜头成功标定之前保持为空，不会把像素当成距离。

已经可以做的事：

- `football-ai probe`：用 ffprobe 读取封装、时长、分辨率、帧率、帧数、视频/音频编码和文件大小
- `football-ai run`：校验配置、探测视频、运行已启用的阶段，并写出统一的运行目录
- `detect`：按批读取帧，用可替换的检测器输出球员 / 门将 / 裁判 / 足球框；默认后端是 Ultralytics
- `roles`：默认模型把每个人都标成球员。这一阶段按球衣颜色和站位把人分成球员、门将、裁判和场边人员。门将留在球员统计里。裁判继续追踪，但不进入跑动、号码和球员质量统计。场边人员不追踪
- `track`：镜头内恒速追踪、切镜头检测、跨镜头球衣颜色关联，写出 `tracks.jsonl`
- `jersey_ocr`：躯干裁剪、可替换的号码识别、多帧投票，写出 `identities.json`，并给 `tracks.jsonl` 里的球员补上 `jersey_number` 与 `player_key`
- `calibrate`：按镜头估计像素到球场米的单应矩阵，把脚点写成 `pitch_x_m` / `pitch_y_m`，并写出 `calibration.json`
- `metrics`：按 `player_key`（没有则按 `entity_id`）汇总距离、最高速度和冲刺，写出 `metrics_summary.json`、`players_summary.csv` 和球场平面热力图
- `report`：写出 `report.json` 和 `report.html`。用浏览器直接打开 HTML，热力图用运行目录里的相对路径
- `quality`：写出 `quality_report.json` 和 `quality_report.html`。`stages.quality: false` 时这一阶段记为 `skipped`，前面的阶段照常完成
- `football-ai quality --run-dir <已有运行目录>`：只根据目录里已有的 JSON 补写两份质量文件
- `export_tracks`：写出 `standard_tracks.jsonl`、`standard_tracks_meta.json` 和 `standard_tracks.csv`。`stages.export_tracks: false` 时这一阶段记为 `skipped`
- `football-ai export-tracks --run-dir <已有运行目录>`：只根据目录里已有的 JSON 补写三份标准轨迹文件。`--match-id` 可选
- `football-ai web`：在这台电脑上打开本机工作台。浏览器只是界面。首页和比赛库读取工作区里已经完成的运行。分析工作台用本机路径和已有参数启动 `football-ai run`，不上传视频。任务页查看这些分析的进度、日志和失败原因。比赛结果页读取已经写好的轨迹、跑动、热力图和标注视频。质量、导出和俱乐部在页面上仍标为即将推出
- `extract_clip`：用 ffmpeg 剪切时间窗，不修改源视频

## 环境

- Python 3.11 或更高版本（推荐 3.12）
- ffmpeg 与 ffprobe 在 `PATH` 中。未安装时，探测和剪切会给出明确的安装提示
- 基础运行依赖是 PyYAML 和 NumPy。测试额外需要 pytest，以及比赛库测试用的 Starlette 与 HTTPX
- 本机网站是可选的 `web` 额外依赖（Starlette、Jinja2、Uvicorn）。它不安装 PyTorch。已经装好 CUDA 版 torch 时，不要为了打开网站去执行 `pip install -e ".[all]"` 或 `pip install -e ".[ml]"`，那会按 pyproject 里的 torch 版本重新解析，可能把现有的 CUDA 轮子换成别的构建
- 真正跑检测、读视频帧或写标注预览时再安装可选的 `ml` 额外依赖（Ultralytics、PyTorch、OpenCV headless）。不装也能跑通单元测试、`probe`，以及只根据 `detections.jsonl` 做的追踪
- 用 RapidOCR 读球衣号码时再安装可选的 `ocr` 额外依赖。不装也能跑通单元测试；把 `jersey_ocr.backend` 设为 `noop` 可以只写出身份、不读号码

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

需要读球衣号码时（会安装 `rapidocr-onnxruntime`，首次真正识别才下载 ONNX 模型到本机缓存）：

```bash
.venv/bin/pip install -e ".[ocr]"
```

检测和号码一起装：

```bash
.venv/bin/pip install -e ".[all]"
```

只打开本机网站时（不改动已经装好的 PyTorch）：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
```

```bash
.venv/bin/pip install -e ".[web]"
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

`--model` 覆盖 `detection.model`。若 `detection.weights_dir`（默认 `weights/`）里已有同名文件，就用本地文件；否则把名字交给 Ultralytics 解析（官方 `yolo11s.pt` 可能在第一次运行时下载到本机缓存，不会写进 Git）。`--frame-stride` 是窗口内每隔多少帧检测一次，`--max-frames` 是最多处理多少帧。`--save-annotated` 在运行目录里额外写出 `annotated_detections.mp4`、`annotated_tracks.mp4`、`annotated_identities.mp4`、`annotated_calibration.mp4` 和 `annotated_pitch.mp4`。`--device` 为 `auto`、`cpu` 或 `cuda`。

对已经跑完的目录补一份质量报告，不重跑前面的阶段：

```bash
football-ai quality --run-dir <已有运行目录>
```

对已经跑完的目录补一份标准轨迹，不重跑前面的阶段，也不改写已有文件：

```bash
football-ai export-tracks --run-dir <已有运行目录>
football-ai export-tracks --run-dir <已有运行目录> --match-id <match_id>
```

也可以不安装脚本，直接用模块入口：

```bash
python -m football_ai probe <video_path> --json
python -m football_ai run --video <video_path>
python -m football_ai quality --run-dir <已有运行目录>
python -m football_ai export-tracks --run-dir <已有运行目录>
python -m football_ai web --workspace <运行目录的父文件夹>
```

- `--video` 覆盖配置里的 `input.video_path`。默认配置故意留空。
- `--start` 和 `--duration` 是分析时间窗，单位为秒，覆盖配置中的同名字段。省略 `--duration` 表示一直分析到视频结束。
- `--output` 是这一次运行的目录。省略时使用 `outputs/<run_id>/`。
- `--run-id` 可选。省略时自动生成。分析工作台会传入它，让清单里的运行编号和输出目录名一致。
- 省略 `--config` 时，如果当前目录有 `configs/default.yaml` 就加载它，否则使用与该文件相同的内置默认值。

`detect`、`roles`、`track`、`jersey_ocr`、`calibrate`、`metrics`、`report`、`quality` 和 `export_tracks` 完成后状态是 `succeeded`。某个镜头没有标出球场时，标定阶段仍然是 `succeeded`，只是该镜头的坐标为空；报告同样是 `succeeded`，没有米制轨迹的球员距离和速度留空。质量报告在分母为 0 时把比值留空，不写成 0。配置里关掉的阶段是 `skipped`。状态、耗时和阶段统计写入 `run_manifest.json`。已知错误（文件不存在、ffprobe 缺失、未安装 `ml`、`ocr` 或 `web` 额外依赖、配置无效、输出目录非空、阶段失败、网站地址或端口无效）退出码为 1，参数用法错误退出码为 2。只想生成运行目录、不跑模型时，把 `stages.detect`、`stages.roles`、`stages.track` 和 `stages.jersey_ocr` 设为 `false`。不读号码但仍然要身份键时，保留 `stages.jersey_ocr: true`，并把 `jersey_ocr.backend` 设为 `noop`。没有成功标定的镜头上，距离和速度保持为空。

## 本机网站（哲诚产品壳、比赛库、分析工作台与比赛结果）

网站只跑在这台电脑上。浏览器是界面，分析引擎仍是原来的 `football-ai run`。没有账号，也不会把比赛上传到别处。页面是简体中文。默认只监听 `127.0.0.1`。

版式是哲诚（Zhecheng）的黑白银：页面底色接近 `#0A0A0A`，内容放在白卡片上，强调色是银色。产品导航是仪表盘、比赛分析、球员追踪、球场可视化、数据分析、比赛报告和设置。比赛库、任务和比赛结果仍在「本机功能」里。球员追踪和球场可视化只打开已经写好的结果；没有产物时标明未生成或尚未实现，不填假坐标、假速度或假轨迹。设置页写出默认监听地址、当前工作区和本机显卡探测。配对仍是这台浏览器的本机授权。显卡探测只报告本机 PyTorch 看得到的 CUDA 设备；没有安装 PyTorch 或看不到 CUDA 时标明不可用，不编造设备名。数据质量、数据导出和俱乐部仍是即将推出。这一层是产品壳，不是端到端验收。样式和模板是本仓库自己写的，不使用其他产品的名称、标识或页面代码。

启动前先安装 `web` 额外依赖。不要为了打开网站去安装 `.[all]` 或 `.[ml]`，那会重新解析 PyTorch。在 Windows 上，于仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
.\.venv\Scripts\football-ai.exe web --workspace <运行目录的父文件夹>
```

macOS / Linux：

```bash
.venv/bin/pip install -e ".[web]"
.venv/bin/football-ai web --workspace <运行目录的父文件夹>
```

然后在浏览器打开命令打印出来的地址。默认是 `http://127.0.0.1:8765/`。`--host` 和 `--port` 可以改，也可以用环境变量 `FOOTBALL_AI_WEB_HOST`、`FOOTBALL_AI_WEB_PORT`。不改的时候只监听本机回环地址。

品牌静态站在 `website/public/`。用浏览器直接打开 `website/public/index.html` 即可预览。链接都是相对路径，以后可以把 `website/public` 作为 Cloudflare Pages 的发布目录。站上说明分析在客户本机完成，视频不上传，云端不做 AI 计算。「进入分析」不指向某一台电脑的回环地址。安装包尚未提供，目录里没有安装文件。名称和短文案集中在 `website/public/brand.js`，页面里写着相同的默认文字。不要在这里写死域名。

工作区按这个顺序决定，都不会使用仓库里写死的个人路径：

1. `--workspace`
2. 环境变量 `FOOTBALL_AI_WORKSPACE`
3. 配置里的 `output.directory`（在仓库根目录启动、且存在 `configs/default.yaml` 时，就是相对当前目录的 `outputs`）
4. 当前目录下的 `outputs`

### 比赛库

比赛库只认目录里的 `run_manifest.json`。它会看工作区本身，以及最多三层子目录，不跟随指向目录的符号链接，也不进入以 `.` 开头的目录。列表里的运行编号、分析窗口和视频文件名都来自这份清单；文件名只显示最后一段，不把完整路径放进页面。质量报告和标准轨迹只根据文件在不在来标记。采样率和 `sampling_method` 只在 `standard_tracks_meta.json` 读得到时才显示，没有就留空，不会写成 0，也不会当成 10 FPS。容器帧率只来自 `video_meta.json` 的 `fps`，并标明它不是分析采样率。

工作区是空的、目录不存在，或还没有任何运行时，比赛库有单独的空状态。刷新页面会重新扫描。只打开首页、比赛库、比赛结果或分析工作台不会改写已有的运行文件。比赛库本身不会启动分析。

### 分析工作台

打开导航里的「比赛分析」。页面标题仍是分析工作台。把 `<video_path>` 换成你自己的转播视频，不要把该路径写进仓库。

1. 填写这台电脑上的视频路径，例如 MP4、MOV、MKV、AVI 或 TS。也可以先填一个文件夹，点「浏览文件夹」，再点文件名，路径会填进表单。页面没有上传控件。不要把多 GB 的视频通过浏览器传上来。
2. 按需要填写引擎已经支持的参数。留空表示不覆盖配置，也不会被写成 0：
   - 起点（秒）。留空则使用配置。默认配置是从视频开头算起。
   - 时长（秒）。留空表示按配置。默认配置是一直分析到视频结束。不要填 0。
   - 配置 YAML。留空则与命令行一样：当前目录有 `configs/default.yaml` 就用它，否则用内置默认值。
   - 输出工作区。留空则写入网站当前工作区下的 `<run_id>/`。比赛库之后会在这里发现 `run_manifest.json`。
   - 模型、抽帧间隔、最大帧数、设备（`auto`、`cpu` 或 `cuda`）。留空则使用配置。最大帧数留空表示不限制，不会写成 0。
   - 勾选「保存标注视频」才会加上 `--save-annotated`。不勾选则沿用配置。
3. 点「开始分析」。页面会给出运行编号和输出目录，并说明引擎已在本机启动。路径不存在、参数不合法或进程没有拉起来时，页面直接写出原因。

工作台执行的是同一条 `football-ai run`（`--video`、`--output`、`--run-id`，以及你填写了的那些可选项）。它不另写一套检测或追踪。分析可能要很久。启动之后到任务页看进度、日志和失败原因。跑完之后，输出目录里会出现 `run_manifest.json`，用同一个工作区打开比赛库就能看见。

以 `.` 开头的 `.jobs` 目录留下启动记录和引擎日志。比赛库不会把它当成一场运行。子进程退出后，记录会改成已完成或失败，不会一直停在已启动。退出码只有真正看到进程结束时才写入；当时没看到就留空，不会写成 0。打开任务页、比赛库或比赛结果只读取运行目录，不改写轨迹、报告、质量、导出或视频。

### 比赛结果

打开导航里的「比赛结果」。列表来自工作区里已经扫到的运行。点进一场可以查看：

- 球场轨迹。`tracks.jsonl` 里的框是检测，即使 `pitch_x_m` / `pitch_y_m` 为空。标成推断的不会写成检测。角点原点仍是近端边线与左侧球门线的交点。只有两个米制坐标都存在，并且这次运行写了球场长和宽时，才换算到球场中心：`x = pitch_x_m - pitch_length_m/2`，`y = pitch_y_m - pitch_width_m/2`。任一为空就留空，不会把空当成 0。y 不翻转，超出球场的 y 不裁掉。
- 跑动数据。距离是米，速度是米/秒，冲刺次数、冲刺距离和冲刺时长来自 `metrics_summary.json`。这份文件读不了时才看 `report.json`，再不行才看 `players_summary.csv`。未知留空，不显示成 0。
- 热力图。只显示 `heatmaps/index.json` 里已经写好的 PNG，不重新画。
- 标注视频。运行目录里已经有 `annotated_detections.mp4`、`annotated_tracks.mp4`、`annotated_identities.mp4`、`annotated_calibration.mp4` 或 `annotated_pitch.mp4` 时才播放。没有就说明未生成，不会补写或重新编码。

这一页不下载 JSONL、CSV 或质量报告，也不改写源视频。

导航里的数据质量、数据导出和俱乐部仍是「即将推出」。这些页面不能下载文件。

球员追踪、球场可视化和比赛报告是产品壳上的入口：有真实产物时链到上面的比赛结果或比赛库，没有产物时只标明未生成。数据分析页没有独立图表。设置页不探测显卡，也不提供配对。这些页面都不改写运行目录。

## 运行目录

```
outputs/<run_id>/
├── run_manifest.json      # 配置、时间窗、各阶段状态与耗时
├── video_meta.json        # ffprobe 得到的视频元数据
├── detections.jsonl       # 每个处理过的帧一行检测结果
├── tracks.jsonl           # 每个处理过的帧一行轨迹（含 shot_id、entity_id；球员另有号码、player_key，以及标定成功时的 pitch_x_m / pitch_y_m）
├── identities.json        # 规范球员身份列表（jersey_ocr 写出）
├── calibration.json       # 每个镜头的单应矩阵、球场尺寸、质量分和有效帧
├── metrics_summary.json   # 米 / 米每秒的距离、速度和冲刺
├── players_summary.csv    # 球员汇总。未标定的人距离和速度留空
├── heatmaps/
│   ├── index.json         # 热力图清单。平面是球场米，不是图像像素
│   ├── grids.json         # 紧凑的占用网格。第 0 行是 y = 0（近端边线）
│   ├── overview.png       # 全场热力图
│   └── player_*.png       # 每个规范球员一张
├── report.json            # 比赛窗口、汇总、逐人指标、标定覆盖和热力图路径
├── report.html            # 可在本地打开的同一份报告，图片相对链接到 heatmaps/
├── quality_report.json    # 镜头/帧/点三级质量、坐标覆盖、号码置信度、速度与短轨迹提示
├── quality_report.html    # 可在本地打开的同一份质量报告，中文，不合成一个总分
├── standard_tracks.jsonl  # 每个真实分析帧一行。原点是球场中心。未知坐标留空
├── standard_tracks_meta.json  # 采样率、坐标轴、换算式、空值约定、match_id 来源
├── standard_tracks.csv    # 与 jsonl 相同的对象，摊成一行一个目标。未知是空单元格
├── annotated_detections.mp4   # 仅当保存标注视频时出现
├── annotated_tracks.mp4       # 仅当保存标注视频时出现
├── annotated_identities.mp4   # 仅当保存标注视频时出现
├── annotated_calibration.mp4  # 仅当保存标注视频且读到了帧时出现
└── annotated_pitch.mp4        # 仅当保存标注视频时出现，俯视米制平面
```

`detections.jsonl` 的每一行是一帧，框坐标是像素：

```json
{"frame_idx": 25, "timestamp_sec": 1.0, "detections": [{"bbox_xyxy": [10.0, 20.0, 40.0, 80.0], "confidence": 0.9, "class_id": 0, "class_name": "player"}]}
```

`frame_idx` 是源视频里的帧号。没有目标的帧也会写一行，`detections` 为空数组。`class_id` 是模型自己的类别编号，`class_name` 是 `class_map` 映射之后的名字。

`tracks.jsonl` 的每一行是同一帧上的轨迹。`track_id` 只在一个镜头内连续；切镜头后空间关联会断开，避免用像素 IoU 把两个机位粘成一条轨迹。`entity_id` 是跨镜头身份，`shot_id` 从 0 起、每次切镜头加 1。`team_id` 为 `0`、`1` 或 `null`（裁判、球、颜色不足时）。

```json
{"frame_idx": 25, "timestamp_sec": 1.0, "shot_id": 0, "tracks": [{"track_id": 1, "entity_id": 1, "class_name": "player", "team_id": 0, "bbox_xyxy": [10.0, 20.0, 40.0, 80.0], "confidence": 0.9}]}
```

追踪做三件事，都不下载权重，也不写死某一场比赛的路径或分辨率：

- **镜头内**：恒速状态加 IoU。先匹配高置信度框，再用低置信度框补上被挡住的轨迹，`track_buffer` 帧内的短暂遮挡沿用同一个 `track_id`。`player` / `goalkeeper` / `referee` 共用人员池，`ball` 单独成池，所以球员和球不会串 id。
- **切镜头**：相邻帧的 HSV 直方图若 Bhattacharyya 距离达到 `shot_cut_hist_thresh`，且距离上一次切镜头至少 `shot_cut_min_gap_frames` 帧，就判定为新镜头。读不到帧时不猜测切镜头。
- **跨镜头**：`ColorHistogramExtractor` 取上半身 HSV 色调（能分出草地时会把绿色背景遮掉）。`AppearanceExtractor` 协议留给以后的深度 Re-ID。两队球衣颜色聚类得到 `team_id`，只在同一队里做外观匹配。同一镜头里同时出现的两名球员不会被并成一个 `entity_id`。

读不到视频帧时（例如单元测试里只有 `detections.jsonl`，或未安装 OpenCV），追踪仍会完成：没有切镜头，每条 `track_id` 保留自己的 `entity_id`。要画 `annotated_tracks.mp4` 就必须能读到帧，画面上标 `E<entity_id>/T<track_id>`、队伍颜色和 `shot_id`。

`jersey_ocr` 只给 `player` 和 `goalkeeper` 读号码，忽略 `ball` 和 `referee`。躯干窗口是检测框高度的 `torso_y_start`–`torso_y_end`，左右各收进 `torso_x_margin`。超出画面或小于 `min_crop_width` × `min_crop_height` 的裁剪会被丢掉。每条 `track_id` 最多保留 `max_crops_per_track` 张，按面积 × 清晰度 × 检测置信度从高到低。短于 `upscale_min_height` 的裁剪会在送进识别器之前放大，放大不影响排序。

识别器实现 `JerseyOCRBackend`，返回 `(number, confidence, raw_text)`。默认是 `rapidocr`；`noop` 始终返回空号码。`0`、三位数和互相矛盾的数字串都不会变成球衣号。一条轨迹或一个 `entity_id` 只有在支持票数达到 `min_votes`、且加权票占比达到 `min_vote_ratio` 时才写入 `jersey_number`，否则保持 `null`，不会编造号码。

`player_key` 的形式：

- `T0-#10`：`team_id` 为 0 且号码为 10
- `T?-#10`：号码已接受，但队伍未知
- `E12`：号码未接受，使用 `entity_id`

`merge_same_team_jersey: true` 时，已知同一 `team_id`、同一高置信号码、且从未出现在同一帧里的 `entity_id` 合成一个 `player_key`。同一帧里同时可见的两名球员不会合并。读不到帧时不为任何人填号码，身份键退回 `E<entity_id>`。

`identities.json` 是一个列表，每个规范球员一行：

```json
{"player_key": "T0-#10", "team_id": 0, "jersey_number": 10, "jersey_confidence": 0.9, "jersey_votes": 4, "entity_ids": [1, 5], "track_ids": [1, 8], "frames_seen": 40}
```

球员轨迹在原有字段之外增加 `jersey_number`（整数或 `null`）和 `player_key`。球和裁判的轨迹保持阶段 3 的字段，便于旧的读取代码继续工作。

`standard_tracks.jsonl` 的每一行是一个已经分析过的帧，不是按 10 FPS 补出来的格子。`timestamp` 来自 `tracks.jsonl` 的 `timestamp_sec`。`objects` 里球员和球用同一套字段。`player_id` 为空。`player_key`、`entity_id`、`track_id` 只在这次运行内有效。球没有 `player_key`。`confidence` 与 `detection_confidence` 都是检测置信度，`jersey_confidence` 是另一列。CSV 里未知留空，不写 0。

`run_manifest.json` 里 detect 阶段的 `metrics` 包含 `frames_processed`、`total_detections`、`detections_by_class`、`device_used`、`fp16_used`、`model` 和 `elapsed_sec`。roles 阶段的 `metrics` 包含 `frames_processed`、`relabeled`、`goalkeepers`、`referees` 和 `staff`。两队颜色分不开，或读不到画面时，标签保持检测结果，`relabeled` 为 0。track 阶段的 `metrics` 包含 `frames_processed`、`total_tracks`、`unique_track_ids`、`unique_entity_ids`、`shot_cuts_detected` 和 `elapsed_sec`。jersey_ocr 阶段的 `metrics` 包含 `backend_used`、`tracks_evaluated`、`crops_evaluated`、`tracks_with_jersey`、`unique_players`、`merged_entities_count` 和 `elapsed_sec`。calibrate 阶段的 `metrics` 包含 `frames_evaluated`、`shots_evaluated`、`shots_with_valid_homography`、`points_projected`、`points_left_null` 和 `elapsed_sec`。metrics 阶段的 `metrics` 包含 `players_scored`、`total_calibrated_distance_samples`、`heatmaps_written` 和 `elapsed_sec`。report 阶段的 `metrics` 包含 `players`、`players_with_distance`、`players_without_distance`、`shots_calibrated`、`shots_left_null`、`points_calibrated`、`points_left_null`、`speed_cautions` 和 `elapsed_sec`。quality 阶段的 `metrics` 包含 `shots`、`shot_validity_ratio`、`frame_validity_ratio`、`point_validity_ratio`、`warnings` 和 `elapsed_sec`。export_tracks 阶段的 `metrics` 包含 `frames`、`objects`、`sampling_rate`、`sampling_method`、`video_fps`、`observed_frame_step` 和 `elapsed_sec`。`status` 为 `succeeded` 表示这一阶段已完成；标定成功与否要看 `shots_with_valid_homography`，不要把像素位移当成跑动。`report` 为 `succeeded` 表示 `report.json` 和 `report.html` 已写出，不表示每一名球员都有米制距离。`quality` 为 `succeeded` 表示两份质量文件已写出；比值为空表示分母是 0，不是测到了零。`export_tracks` 为 `succeeded` 表示三份标准轨迹文件已写出；`sampling_rate` 来自轨迹时间戳，不是一份声称完整的 10 FPS 采样。

坐标轴是相对摄像机的：图像里更低的一条边线是 `y = 0`（近端边线），图像左侧的横线是较小的 `x`。这不是进攻方向。纯翻转不改变距离和速度。热力图用同一套轴，近端边线在网格的第 0 行，PNG 里远端边线在画面上方。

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
| `roles.team_similarity_thresh` | `0.62` | 球衣特征和某一队中心的余弦相似度达到该值时，这个人留作球员 |
| `roles.min_feature_boxes` | `8` | 少于此数量的可用球衣特征时，不改检测标签 |
| `roles.end_zone_fraction` | `0.18` | 奇异球衣落在可见阵型两端这一比例内时，标为门将 |
| `roles.link_iou` | `0.30` | 相邻检测帧上重叠达到该 IoU 的框，按多数票统一角色。平票时保留门将 |
| `tracking.track_high_thresh` | `0.5` | 第一阶段关联的高置信度 |
| `tracking.track_low_thresh` | `0.1` | 低于此值的框丢弃；介于低和高之间的框只用于补关联 |
| `tracking.new_track_thresh` | `0.55` | 未匹配的球员高置信度框至少要达到此值才新建轨迹 |
| `tracking.ball_new_track_thresh` | `0.25` | 足球单独的新建阈值，避免 0.27–0.49 的转播球被球员阈值丢掉 |
| `tracking.match_thresh` | `0.3` | 接受匹配所需的最小 IoU |
| `tracking.track_buffer` | `30` | 遮挡后仍保留轨迹的源帧数 |
| `tracking.shot_cut_enabled` | `true` | 用相邻帧直方图检测切镜头 |
| `tracking.shot_cut_hist_thresh` | `0.45` | Bhattacharyya 距离达到此值视为切镜头 |
| `tracking.shot_cut_min_gap_frames` | `10` | 两次切镜头之间至少间隔的源帧数 |
| `tracking.reid_enabled` | `true` | 跨镜头外观关联 |
| `tracking.reid_similarity_thresh` | `0.72` | 余弦相似度达到此值才连成同一个 `entity_id` |
| `tracking.team_clustering_enabled` | `true` | 按球衣颜色分成两队后再关联 |
| `tracking.max_reid_gallery_per_track` | `5` | 每条轨迹保留的外观样本数 |
| `tracking.save_annotated_video` | `false` | 为 true 时写出 `annotated_tracks.mp4` |
| `jersey_ocr.backend` | `rapidocr` | `rapidocr` 或 `noop`。其他识别器实现 `JerseyOCRBackend` |
| `jersey_ocr.torso_y_start` / `torso_y_end` / `torso_x_margin` | `0.12` / `0.58` / `0.12` | 躯干窗口在全身框中的比例 |
| `jersey_ocr.min_crop_width` / `min_crop_height` | `14` / `20` | 小于此像素的躯干裁剪丢弃 |
| `jersey_ocr.min_track_confidence` | `0.35` | 低于此检测置信度的轨迹不送去识别 |
| `jersey_ocr.max_crops_per_track` | `12` | 每条轨迹最多保留的裁剪数 |
| `jersey_ocr.upscale_min_height` | `64` | 更矮的裁剪在识别前被放大 |
| `jersey_ocr.min_number` / `max_number` | `1` / `99` | 接受的球衣号码。`0` 和三位数会被拒绝 |
| `jersey_ocr.min_ocr_confidence` | `0.45` | 单次识别低于此值不参与投票 |
| `jersey_ocr.min_votes` / `min_vote_ratio` | `2` / `0.5` | 至少这么多票，且加权占比达到此值，才写入号码 |
| `jersey_ocr.merge_same_team_jersey` | `true` | 同队同号合并；同一帧同时出现的两名球员除外 |
| `jersey_ocr.save_annotated_video` | `false` | 为 true 时写出 `annotated_identities.mp4` |
| `calibration.pitch_length_m` / `pitch_width_m` | `105` / `68` | 标准球场尺寸（米），不是某一座球场 |
| `calibration.quality_threshold` | `0.55` | 白点落在标线上的比例。低于此值的镜头不写坐标 |
| `calibration.ambiguity_margin` | `0.08` | 两个高分且像素四边形不同、米制尺度也不同时拒绝；同一四边形的 16.5 m 与 36 m/47 m 标注不是两次猜测 |
| `calibration.line_tolerance_m` | `0.8` | 白点到标线的容差（米） |
| `calibration.max_median_error_m` | `1.5` | 中位误差超过此值则该帧无效 |
| `calibration.max_outside_m` | `3` | 投到球场外超过此距离的点改为空 |
| `calibration.min_white_pixels` / `min_inliers` | `80` / `40` | 白点太少（特写、回放）就不标定 |
| `calibration.max_frames_per_shot` | `8` | 每个镜头最多用多少帧做霍夫变换；矩阵仍用于该镜头里通过质量检查的每一帧 |
| `calibration.max_image_side` | `640` | 找线前把长边缩到这么多像素 |
| `calibration.project_ball` | `true` | 为 true 时也投影足球；跑动指标不计球 |
| `calibration.save_annotated_video` | `false` | 为 true 时写出 `annotated_calibration.mp4` |
| `metrics.smooth_window` / `smooth_polyorder` | `7` / `2` | Savitzky–Golay 窗长（奇数）和多项式阶。短轨迹会自动缩短 |
| `metrics.max_gap_sec` | `0.5` | 超过此时长的缺测会把路径断开 |
| `metrics.max_step_speed_mps` | `20` | 单步快于该速度就断开路径，不计入距离和最高速度。高于人类冲刺，用来丢掉跟踪跳变，不是冲刺阈值 |
| `metrics.sprint_speed_mps` / `sprint_min_duration_sec` | `7.0` / `1.0` | 速度达到此值并持续这么久才记一次冲刺 |
| `metrics.heatmap_bins_x` / `heatmap_bins_y` | `105` / `68` | 球场平面上的格子数，不是图像像素 |
| `metrics.heatmap_sigma_bins` / `heatmap_scale` | `1.25` / `4` | 只影响 PNG 的显示平滑和放大。网格计数仍是原始落点 |
| `metrics.save_annotated_video` | `false` | 为 true 时写出俯视的 `annotated_pitch.mp4` |
| `report.min_speed_samples` | `4` | 支撑轨迹的标定样本少于此数，或短于 `metrics.sprint_min_duration_sec` 时，报告给最高速度加提示，不改数值 |
| `quality.short_visible_track_sec` | `null` | 已有米制坐标、但可见时长短于该秒数时，质量报告另给一条短可见轨迹提示。`null` 表示关闭。它不是冲刺时长，也不是 `report.min_speed_samples`。没有标定帧的球员仍算无坐标 |
| `roles.team_similarity_thresh` | `0.62` | 球衣特征和某一队中心的余弦相似度达到该值时，这个人留作球员 |
| `roles.min_feature_boxes` | `8` | 少于此数量的可用球衣特征时，不改检测标签 |
| `roles.end_zone_fraction` | `0.18` | 奇异球衣落在可见阵型两端这一比例内时，标为门将 |
| `roles.link_iou` | `0.30` | 相邻检测帧上重叠达到该 IoU 的框，按多数票统一角色。平票时保留门将 |
| `stages.*` | `true` | `detect`、`roles`、`track`、`jersey_ocr`、`calibrate`、`metrics`、`report`、`quality` 与 `export_tracks` 都会运行。`export_tracks: false` 时不写标准轨迹；`football-ai export-tracks` 仍可给已有目录补写 |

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
│   ├── tracking/
│   ├── jersey/
│   ├── calibration/
│   ├── metrics/
│   ├── report/
│   ├── quality/
│   ├── export/
│   ├── web/
│   ├── pipeline.py
│   ├── schemas.py
│   └── video/
└── tests/
```

## 许可证与范围

实现遵循 `docs/license-ledger.md` 与 `docs/collaboration-rules.md`：不拷贝第三方仓库源码，不提交媒体与权重。阶段 0 的环境记录和后续闸门见 `docs/phase0-gates.md`。检测通过 Ultralytics 的 Python API 调用，不把上游仓库的源码或 `*.pt` 权重复制进本仓库。追踪不依赖 ByteTrack 或其他跟踪仓库的源码，默认外观特征是 NumPy 颜色直方图。球衣号码通过可选的 RapidOCR API 读取数字，投票和身份关联是本仓库自己的实现；PARSeq 与 CC BY-NC 的号码流水线只留作以后的可替换后端，不把它们的源码或权重复制进来。球场标定是本仓库的白线几何和单应矩阵，热力图画在米制平面上，不复制其他分析仓库的热力图代码。比赛报告读取这些已有产物，写成 JSON 和一份可离线打开的 HTML，不复制其他项目的报告模板。数据质量报告同样只读这些产物，并说明当前球场原点在近端边线与左侧球门线的交点，而不是 SkillCorner 的球场中心，质量报告本身不做坐标转换。标准轨迹导出在此之后把已有的米制坐标平移到球场中心，保留真实时间戳，不重采样，也不改写质量报告。本机网站是可选的 `web` 额外依赖。比赛库和比赛结果只读取已经写好的运行目录，浏览时不改写分析结果，也不在没有标注视频时重新编码。分析工作台在本机启动已有的 `football-ai run`，不通过浏览器上传视频。基础安装不依赖 PyTorch、OCR 或网站库；只有安装 `ml` 额外依赖后才会加载检测模型或用 OpenCV 读帧，只有安装 `ocr` 额外依赖后才会加载 RapidOCR，只有安装 `web` 额外依赖后才会启动本机页面。单元测试里的标定、指标和比赛库使用 NumPy 与本地假运行目录，不需要 GPU，也不下载权重。
