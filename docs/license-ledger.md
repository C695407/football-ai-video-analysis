# 许可证台账

前提：当前按**个人、非商业**用途推进。若以后开源发布，或转为商业使用、在线服务，必须重新核查下列每一项（尤其是 AGPL 依赖与 CC BY-NC 模块），并在必要时更换实现或调整发布形式。

本台账把**代码、模型权重、数据集**分开记录。未核实许可的材料不得拷贝进本仓库。

## 一、代码

| 项目 | 许可 | 本仓库用法 | 备注与风险 |
| --- | --- | --- | --- |
| 本仓库 `football-ai-video-analysis` | 待定（尚未选择对外许可证） | 私有开发 | 对外开源前再定许可证，且须能覆盖依赖义务 |
| [COSMIC-DAWN-PH/football-analysis](https://github.com/COSMIC-DAWN-PH/football-analysis) 及上游 [mradovic38/football-analysis](https://github.com/mradovic38/football-analysis) | MIT（代码） | **已选定的主分析底座**；阶段 0 只作设计参考，**不拷贝**其源码 | 已有热力图与战术摘要，较适合个人项目先起步。以后引入代码时须保留版权与许可声明 |
| Ultralytics YOLO（`ultralytics`） | AGPL-3.0 | 阶段 2 检测后端，仅作为可选依赖 `[project.optional-dependencies] ml`。基础安装和单元测试不导入它 | 未拷贝其源码，只在运行时调用库 API。若公开分发本项目或提供网络服务，AGPL 可能要求开放相应源码。个人非商业使用符合当前台账前提；商用或公开发布前必须重新评估，必要时更换检测器 |
| PyTorch（`torch`） | BSD-3-Clause | 可选依赖 `ml`，供 Ultralytics 推理以及 CUDA / CPU 选择。基础安装不依赖 | 不把 CUDA 运行库或轮子打进仓库。RTX 5060 需要用户自行安装与驱动匹配的 CUDA 版 torch；没有 CUDA 时检测自动改走 CPU |
| OpenCV（`opencv-python-headless`） | Apache-2.0（OpenCV 主体）/ MIT 或 BSD（wheel 内部分第三方组件） | 可选依赖 `ml`。用 `cv2.VideoCapture` 读帧，在安装了 OpenCV 时用 `findHomography` / `HoughLinesP` 拟合球场，并在需要时写出检测、追踪、标定或俯视预览。无 GUI | 不引入带 GUI 的 `opencv-python`。未拷贝 OpenCV 源码。没有 OpenCV 时，单应矩阵走 NumPy 的直接线性变换，直线检测走 NumPy 累加器。Windows 上的非 ASCII 路径由本仓库自己的打开逻辑处理。追踪和标定在没有 OpenCV 时仍可根据已有的 JSONL 或合成帧完成 |
| NumPy | BSD-3-Clause | 基础依赖。镜头内运动状态、HSV 直方图、两队颜色聚类、躯干裁剪的清晰度、归一化直接线性变换、Savitzky–Golay 平滑和热力图网格 | 不引入 SciPy、lap、filterpy，也不下载 Re-ID 或关键点权重。平滑和热力图是本仓库自己的 NumPy 实现 |
| [Starlette](https://github.com/encode/starlette) | BSD-3-Clause | 可选依赖 `web`。本机工作台的 HTTP 路由 | 不进入基础安装，也不进入 `ml` / `all`。不携带 PyTorch。页面模板是本仓库自己的 |
| [Jinja2](https://github.com/pallets/jinja) | BSD-3-Clause | 可选依赖 `web`。渲染本机页面。传递依赖 MarkupSafe 同样是 BSD-3-Clause | 不从网络加载字体或脚本 |
| [Uvicorn](https://github.com/encode/uvicorn) | BSD-3-Clause | 可选依赖 `web`。只在 `football-ai web` 里监听本机端口。传递依赖 click 为 BSD-3-Clause，h11 为 MIT，anyio 为 MIT | 默认绑定 127.0.0.1。不把网站做成对外服务 |
| [HTTPX2](https://github.com/pydantic/httpx2) | BSD-3-Clause | 只在 `dev` 额外依赖里，给 Starlette 1.x 的 TestClient 做测试。传递依赖 httpcore2 为 BSD-3-Clause，truststore 为 MIT | 运行网站不需要它。个人、公开或商业使用都不必为此更换网站栈 |
| [RapidOCR](https://github.com/RapidAI/RapidOCR)（`rapidocr-onnxruntime`） | Apache-2.0 | 阶段 4 球衣号码的可选后端，额外依赖 `[project.optional-dependencies] ocr`。基础安装和单元测试不导入它 | 未拷贝其源码，只在 `RapidOCRBackend` 第一次读号码时调用库 API。ONNX 模型由该库在首次使用时下载到本机缓存，不入库，测试也不下载。个人与商用都要遵守 Apache-2.0 的署名要求 |
| [PARSeq](https://github.com/baudm/parseq) | Apache-2.0 | **未引入**。`JerseyOCRBackend` 是以后接入 PARSeq 或其他识别器的位置 | 不拷贝其源码，不提交权重。接入时再单独核实权重与训练数据许可 |
| [mkoshkina/jersey-number-pipeline](https://github.com/mkoshkina/jersey-number-pipeline) | CC BY-NC 3.0 | **不拷贝、不作为依赖**。仅保留为个人非商用时可以另写适配器的参考 | **不可用于商业用途**。阶段 4 的号码识别是本仓库自己的裁剪、RapidOCR 解析和多帧投票，没有使用该仓库的代码或权重。有来源称相关号码识别准确率为 93.04%，该数字**未经本项目核实**，不得当作已验收指标 |

### 仅可参考、禁止拷贝（无 LICENSE 或不作为依赖引入）

以下仓库没有清晰的可再分发许可证，或不应作为本项目的代码来源。可以阅读思路，**不得拷贝其源代码、权重或数据文件到本仓库**：

- [Streakfull/Soccer-Tracking](https://github.com/Streakfull/Soccer-Tracking)（无 LICENSE）
- [Khoagoodkid/soccer-player-detection](https://github.com/Khoagoodkid/soccer-player-detection)（无 LICENSE）
- [abdullahtarek/football_analysis](https://github.com/abdullahtarek/football_analysis)（教程仓，不采用）
- [oliveraw/soccernet-jersey-number-recognition](https://github.com/oliveraw/soccernet-jersey-number-recognition)（无清晰可拷贝许可，仅可参考）

阶段 3 的镜头内关联采用 ByteTrack 论文里的两阶段思路（先高置信度，再低置信度），代码是本仓库原创实现，没有把 ByteTrack、BoT-SORT 或上表无许可证仓库的源码复制进来。跨镜头关联默认使用上衣颜色直方图，深度 Re-ID 只留了可替换接口，不附带模型权重。

阶段 4 的球衣号码同样是本仓库自己的实现：躯干裁剪、多帧置信度投票、以及同队同号合并时的同帧冲突检查。RapidOCR 只通过可选依赖的 Python API 调用。PARSeq 与 `jersey-number-pipeline` 都没有被复制进仓库；后者若以后以适配器形式接入，仍受 CC BY-NC 3.0 约束，不能用于商业用途。

阶段 5 的球场标定和跑动指标也是本仓库自己的实现：白线掩膜、直线族、标准球场尺寸上的单应矩阵、Savitzky–Golay 平滑，以及米制平面上的热力图。可以参考 football-analysis 一类项目的思路（先标定再算距离，热力图画在球场上），但没有复制它们的源码、脚本或资源。没有引入新的必选依赖，也没有引入 SciPy 或学习型关键点模型。

阶段 6 的比赛报告同样是本仓库自己的实现：读取已有的米制汇总、标定计数和热力图路径，写成 `report.json` 与一份可在本地打开的 `report.html`。可以参考其他足球分析项目「先给出汇总再给人读」的思路，但没有复制它们的报告模板、脚本或页面资源。没有新的必选依赖，也没有内嵌网页服务。

单场数据质量报告也是本仓库自己的实现：只读已经写好的 JSON，统计镜头、帧和点三级标定、坐标覆盖、号码置信度，以及报告里已经写好的速度提示，再写成 `quality_report.json` 与一份本地 HTML。它不重算速度，不把未知写成 0，也不复制其他项目的页面。没有新的必选依赖。

本机工作台是可选的 `web` 额外依赖。页面由本仓库的模板渲染，版式参考职业跟踪数据产品常见的深色侧栏和比赛列表，没有复制 SkillCorner 或其他产品的页面代码、标识或样式表。Starlette、Jinja2、Uvicorn 都是 BSD-3-Clause，不把 AGPL 或 CC BY-NC 带进网站。安装 `web` 不会安装或替换 PyTorch。分析工作台通过本机子进程调用已有的 `football-ai run`，这一步没有新增第三方包。

## 二、模型权重

| 项目 | 许可 | 本仓库用法 | 备注与风险 |
| --- | --- | --- | --- |
| 主底座相关检测 / 分割 / 关键点权重 | **未随本仓库捆绑**；选用时必须单独核实权重许可 | 不得提交 `*.pt` / `*.pth` / `*.onnx` 等文件 | 代码为 MIT 并不等于权重可自由再分发。下载与使用前须核对官方说明与训练数据许可 |
| 默认检测权重 `yolo11s.pt`（Ultralytics YOLO11 small，COCO 预训练） | 权重随 Ultralytics 以 AGPL-3.0 分发；COCO 数据集为 CC BY 4.0 | **不入库，也不在测试中下载**。`detection.model` 默认就是这个名字。`weights/` 下已有同名文件时用本地文件，否则运行时交给 Ultralytics 解析（可能下载到本机缓存） | 禁止提交 `*.pt` / `*.onnx`。这是通用 COCO 类别，经 `class_map` 把 `person` 映射为 `player`、`sports ball` 映射为 `ball`，其余 COCO 类丢弃。个人非商业使用；对外发布前须与 AGPL 和 COCO 署名要求一并复核 |
| 自训或第三方足球检测权重（类别如 `player` / `goalkeeper` / `referee` / `ball`） | **选用时必须单独核实**，代码许可不等于权重许可 | 只放在本机 `weights/`，或由 `--model` 传入路径，不入库 | `class_map` 能原样收下这些类名。未核实许可的权重不得复制进本仓库 |
| RapidOCR / PaddleOCR ONNX 检测与识别模型 | Apache-2.0（随 `rapidocr-onnxruntime` 在首次调用时下载） | **不入库，测试不下载**。只有 `jersey_ocr.backend: rapidocr` 且安装了 `ocr` 额外依赖时，才会在用户缓存中取用 | 禁止提交 `*.onnx`。换模型前须再次核对许可 |
| 球衣号码流水线所用权重（CC BY-NC 方案） | 随 CC BY-NC 3.0 代码，按非商业条款使用 | **当前未使用**。若以后为个人非商用另接该方案，权重只放本机缓存，不入库 | 商用不可继续使用。阶段 4 不依赖这套权重 |

## 三、数据集与输入视频

| 项目 | 许可 / 使用范围 | 本仓库用法 | 备注与风险 |
| --- | --- | --- | --- |
| 用户自行提供的电视转播足球视频 | 由用户对其使用权负责 | **首选输入**；经 CLI 或配置传入，运行时探测规格 | **禁止**把比赛视频或剪辑提交到 GitHub。仓库不写死任何本地视频路径 |
| SoccerNet 公开任务数据 | 仅限个人研究与评测；完整原始比赛视频通常需要 NDA | 可用于个人评测，不入库 | 不得将 SoccerNet 媒体文件提交到 GitHub；未签署 NDA 不得使用受 NDA 保护的原始全场比赛 |
| 主底座可能涉及的 Roboflow 数据集 | 常见标注为 CC BY 4.0，**选用时必须复查当时的许可证与署名要求** | 未引入 | CC BY 4.0 需要署名；复查后再决定是否使用 |
