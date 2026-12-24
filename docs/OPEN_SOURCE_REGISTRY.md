# 哲诚足球 AI 开源技术情报库

核对日期：2026-12-24（Asia/Shanghai）。范围只覆盖固定或基本固定高机位全景足球视频的基础数据生产：检测、追踪、身份、球场坐标、速度。不覆盖战术事件、直播包装或商用数据采购。

本文件是只读调研结论。没有在本机 GPU 上安装或跑通下列仓库，没有下载权重或数据集，也没有改 `src/`。论文数字是公开测试条件下的结果，不是哲诚录像上的验收结果。商业使用限制按许可证文本记录，不构成法律意见；当前仓库台账仍按个人、非商业用途推进，见 `docs/license-ledger.md`。

2026-12-24 独立审查修正了五处表述，不新增条目：开源方案写成「尚未在本项目素材上验证」，不写成已经证明无法解决；SoccerTrack v2 的精确数字补上论文版本、表号和实验口径；GS-HOTA 的 5 m 只作为匹配容差；绝对定位误差与速度误差分开写；检测器架构、模型权重和数据的使用条件分开记录。进程外运行不自动消除许可义务。

对照检索表见 [OPEN_SOURCE_COMPARISON.md](OPEN_SOURCE_COMPARISON.md)。表不能代替下面的分项记录。

工作区、本仓库提交和公开检索里都没有找到名为 Codex 的技术选型原文。下文「对选型的独立审查」审查的是：当前仓库已经落地的栈，以及公开资料里最常被直接推荐、却缺少本机验证的组合（SoccerNet-GSR 基线、TrackLab 模块表、BoT-SORT、PRTreID、TVCalib）。

## 1. 当前问题，以及开源方案在本项目素材上的验证状态

哲诚当前链路是：Ultralytics `yolo11s.pt` 检测，镜头内 IoU 关联，颜色直方图做跨镜头实体，白线几何加单应矩阵投影框底边中点，再在米制坐标上算距离和速度。单步超过 `max_step_speed_mps` 会断开路径。

下列开源方案都**尚未在本项目素材上验证**。公开论文或仓库分数只说明它们在各自测试条件下的结果，不能外推成哲诚全景片上已经解决或已经无法解决。

| 问题 | 本项目素材上的状态 | 公开资料能说明什么、不能说明什么 |
| --- | --- | --- |
| 球员漏检 | 尚未在本项目素材上验证。值得先在自己的全景片上对比检测器 | COCO 预训练 YOLO 面向普通行人尺度。全景 4K 里远端球员往往只有十几像素。Roboflow 足球检测集只有 372 张，Universe 页面上的 mAP@50 83.0% 不能外推到哲诚机位。SportsMOT 上 77.2 HOTA 用的是在该数据集上微调过的 YOLOX-X，输入 1440×800。检测器架构名称不等于已经拿到足球专用权重 |
| 身份交换 | 尚未在本项目素材上验证。不能仅凭跟踪器名称判断 | MOT17 上 ByteTrack 63.1 HOTA、BoT-SORT-ReID 65.0 HOTA，测的是街景行人。SoccerTrack v2 的 12.25、31.35 等数字见第 5.12 节的出处；它们是该论文基线在大学业余固定全景上的分数，不是哲诚成绩，也不能单独当作本项目选型依据 |
| 球场坐标漂移 | 尚未在本项目素材上验证。不能只看 JaC 或 GS-HOTA 就替换标定 | PnLCalib 在 SN22-test-center、主摄像机中景上 JaC@5 为 80.6，这是转播单帧、960 量级标定集上的线重投影，不是球员米制误差。BroadTrack 在 sn-gamestate 的 1920×1080、30 秒转播片段上 JaC5 56.88。SoccerTrack v2 第 4.2 节写明：手标关键点在球场上的自洽大约只有 2–3 m，位置还量化到 1.05×0.68 m 网格。这两项描述的是该数据集标注的尺度，不是哲诚标定误差 |
| 虚假速度 | 尚未在本项目素材上验证。没有现成模块可以不经本机核对就当作已修好 | GS-HOTA 的 τ = 5 m 是定位匹配容差，见下文。GSR 基线同样用框底边中点当脚点，与哲诚相同，论文写明跳跃时这个假设不成立。SkillCorner 公开数据自己声明约 97% 身份正确，并且速度和加速度需要平滑 |

绝对定位误差和速度误差要分开看。固定偏移会让整段轨迹平移，距离不一定按同样幅度变坏。比例失真会让球场两端的米制尺度不一致，距离和速度都会被拉长或缩短。时间抖动会在相邻帧之间制造虚假位移，速度比单帧位置更容易被放大。GS-HOTA 的定位分不区分这三种误差，也不能直接验收速度。

结论：名单里的方案都值得按模块实测。在本项目素材上完成对照之前，不能替换现有模块，也不能宣称漏检、换人、漂移或假速度已经解决。

## 2. 分级

- **S**：值得优先复现，并且有机会在对照实验里替换某一个现有模块。仍须在哲诚全景片上验收，不能把论文分数写成准确率。
- **A**：成熟可用，适合作为局部对照或评测工具。
- **B**：思路有用，许可证、机位或工程适配成本高，先参考再决定。
- **C**：当前阶段不适合作为哲诚依赖。

| 级别 | 条目 |
| --- | --- |
| S | TrackEval / sn-trackeval；SoccerTrack v2；PnLCalib（先作进程外标定对照）；足球专用检测器对照（YOLOX 或 RF-DETR，用可公开的足球框训练，不把 COCO YOLO11s 当已够用） |
| A | TVCalib；NBJW；BoT-SORT 的相机运动补偿思路；ByteTrack 论文对照；YOLOX；RF-DETR；Roboflow Sports 与其足球检测数据；SkillCorner Open Data；torchreid / OSNet；GTA-Link；TrackLab（只作实验框架） |
| B | SoccerNet-GSR 基线与 sn-gamestate；PRTreID；Deep-EIoU；KIST 2025 GSR 方案；StrongSORT；PARSeq；MMOCR |
| C | BroadTrack；jersey-number-pipeline；把 SoccerNet-GSR 的 GS-HOTA 63.9 当成哲诚可达到的准确率；把 Roboflow 球场关键点页面上的 100% mAP@50 当成标定精度 |

S 级里没有「整条 GSR 流水线」。固定全景和 SoccerNet 的 30 秒转播剪辑不是同一种输入。整管替换会把 GPL、mmcv、号码识别和转播标定一起引进来，却不保证 45 分钟身份稳定。

## 3. 对现有选型和常见推荐栈的审查

当前仓库已经选择的栈，以及公开资料常一起推荐的栈，都不能因为论文名气直接沿用。

1. **COCO `yolo11s.pt`。** 对近景、画面里人很大的转播帧往往够用。固定高机位全景里人小、重叠多，漏检会先于跟踪出现。SportsMOT 和 2025 GSR 前列方案都用微调检测器，不把 COCO 权重当终点。YOLO11 权重随 Ultralytics 按 AGPL-3.0 分发。个人非商业可以继续用；若以后分发或提供网络服务，要另做许可评估，不能因为检测分数可能更高就忽略这一点。
2. **自研 ByteTrack 式关联，`match_thresh=0.3`，只用 IoU。** ByteTrack 论文的 MOT17 结果绑定 YOLOX 私有检测和行人数据，不能写成哲诚已经达到 80.3 MOTA。IoU 0.3 会让尺度突变的框继续同一 `track_id`。SportsMOT 论文指出体育目标运动不规则，卡尔曼线性假设会失效。固定机位几乎没有平移，BoT-SORT 的相机运动补偿收益会小于转播跟拍；真正要测的是遮挡、框尺度突变和同队外观。
3. **颜色直方图 Re-ID。** 固定全景里同队球衣颜色接近，直方图很难区分个人。PRTreID 在由其作者从 SoccerNet-Tracking 构建的检索集上 Re-ID mAP 72.59、Rank-1 89.57。这是检索指标，不是 45 分钟不换人。许可证是 Hippocratic License 3.0，不是 OSI 开源许可，不能按「开源可商用」接入。
4. **白线 + 单应矩阵。** 固定全景通常能看到大部分球场线，这比转播特写有利。但线检测失败、鱼眼畸变、拼接缝和关键点误差都会直接变成米制漂移。TVCalib 在 SN-Calib 中景、使用预测分割时，论文表中的 JaC@5 为 54.8（无自校验）或 57.6（τ 自校验）。它低于后来的 NBJW / PnLCalib，而且 GSR 基线论文写明：标定稍有不准，定位就会整体错位。因此「基线用了 TVCalib」不能当成「TVCalib 已经够生产」。
5. **框底边中点当脚点，再用平滑和步速上限。** SoccerNet-GSR 基线用同一假设。平滑和 20 m/s 上限只能丢掉一部分跳变，不能把错误脚点变成真实跑动。GS-HOTA 的 5 m 是匹配容差参数，不表示 5 m 内的定位都一样准确，更不能直接验收速度。
6. **SoccerNet-GSR 2024 冠军 63.81、2025 冠军 63.90。** 输入是单路转播、约 30 秒剪辑，身份还要求球衣号码、角色、队伍全部一致。SoccerTrack v2 论文 Table 3 在固定全景整半场上的基线平均 GS-HOTA 是 12.25，而且作者写明该基线在发布数据上做过适配，不是未调参迁移。两套分数不能横比，更不能当作哲诚准确率。12.25 的完整出处见第 5.12 节。
7. **KIST 方案用 LLaMA-3.2-Vision 读号码。** 这超出 8 GB 笔记本显卡上「先把坐标和速度做对」的阶段。其公开仓库 README 写明需要 Linux 和 NVIDIA GPU，GitHub 未给出 SPDX 许可证。
8. **SkillCorner 10 FPS 外推轨迹。** 可以作为产品字段参考：球场中心为原点、`is_detected`、缺测与外推分开。哲诚当前导出明确只写真实分析帧，不应为了对齐 SkillCorner 去编造 10 FPS 或外推坐标。

## 4. 建议的实测顺序

只测能改变选型的问题。每项都用哲诚自己的固定全景片段，并保留失败帧，不把空坐标改成 0。

1. 用 TrackEval 或 sn-trackeval 的格式，给一段已有框和身份的片段算 HOTA / IDF1。没有真值时，先人工抽 2 分钟，记录漏检、换人和断轨，不报准确率。
2. 在同一段全景视频上，对比 COCO YOLO11s 与一个足球四类检测器（球员、门将、裁判、球）的漏检和误检。代码许可、模型权重许可和训练数据条款分开核对。YOLOX 或 RF-DETR 的架构名称不等于已经持有可在哲诚全景上使用的足球权重。
3. 把 PnLCalib 放在独立环境中对照，对固定全景逐帧或抽帧输出单应矩阵，和现有白线标定比：线重投影、抽查点的米制误差、失败时是否保持空坐标。不把 GPL 源码拷进本仓库。进程外运行不自动消除 GPL 或其他许可义务；是否允许以后闭源分发，仍要单独做许可判断。
4. 用 TVCalib 做同一组对照，只因为它的代码是 MIT。若它在全景上的米制误差大于 PnLCalib，就不要因为许可证更宽而选它。
5. 身份：先看同队重叠和出画再入画。颜色直方图、OSNet、PRTreID 用同一批裁剪图对比。PRTreID 只在确认许可可接受后才进入对比。
6. 速度：只在标定抽查误差明显小于 1 m 的片段上，比较原始步速和现有断段规则。标定误差本身到 2–3 m 时，速度结论记为不可用。

## 5. 逐项记录

下列「本地 GPU」指公开文档或论文写明的条件，不是本机实测。项目文档中的目标机器是 RTX 5060 Laptop 8 GB。未写明显存的，记为未公布。「Windows」只根据官方安装说明；说明只写了 bash、conda、`source` 或 Linux 的，记为官方未支持 Windows，本次也没有在 Windows 上安装验证。

### 5.1 SoccerNet-GSR 与 sn-gamestate

1. 论文：[SoccerNet Game State Reconstruction](https://arxiv.org/abs/2404.11335)，CVPRW 2024。代码：[SoccerNet/sn-gamestate](https://github.com/SoccerNet/sn-gamestate)。
2. 解决的问题：从单路转播恢复俯视小地图上的位置、角色、队伍和球衣号码，并用 GS-HOTA 评分。
3. 源码公开。GitHub 许可证为 GPL-3.0。2026-05-02 仍有推送。
4. 基线权重由 TrackLab 首次运行时下载。数据集现经 Hugging Face 提供；含受保护视频的部分需要接受 SoccerNet NDA。原始全场视频不是可随意再分发的训练数据。
5. 数据是转播主摄像机约 30 秒剪辑，不是固定全景全场。任务假设和哲诚机位不同。
6. 论文基线在 test 上 GS-HOTA 22.26。2024 挑战基线 23.36，冠军 Constructor.tech 63.81。2025 挑战基线 29.01，冠军 KIST-GSR 63.90。GS-HOTA 同时要求球场欧氏距离和角色、队伍、号码全部一致。定位核的 τ 为 5 m：这是匹配容差，距离达到 5 m 时相似分落到匹配下限，小于 5 m 时分数仍随距离升高。5 m 内的定位并不因此同样准确，该指标也不评估速度。出处：Somers 等，SoccerNet Game State Reconstruction，arXiv:2404.11335v1，第 5 节与第 5.1 节。基线测速用 NVIDIA A100 32GB，一条 30 秒序列平均约 11 分钟。论文消融里，把标定换成真值后 GS-HOTA 为 51.39，说明标定是瓶颈之一，但不是唯一瓶颈。
7. 完整基线在论文里按 A100 测量。8 GB 卡能否跑通本次未验证；mmcv、号码识别和 Re-ID 会叠加显存。
8. 安装说明使用 uv 或 conda、Python 3.9、`uv run`，并要求 `mim install mmcv==2.0.1`。未提供 Windows 步骤。
9. 代码 GPL-3.0。SoccerNet 视频受 NDA 和仅限约定用途的条款约束，不能提交进本仓库。
10. 可借用 GS-HOTA 的评分定义和「角色、队伍、号码分开存」的输出字段。不把整仓嵌进 `football-ai run`。
11. 高。依赖、数据许可以及输出契约都和当前 JSONL 流水线不同。
12. 不优先整仓复现。优先只用它的评测定义，对照自己的标注片段。

### 5.2 TrackLab

1. 论文：仓库引用 Joos、Somers、Standaert 的 GitHub 记录，[TrackingLaboratory/tracklab](https://github.com/TrackingLaboratory/tracklab)。它是框架，不是单独的足球算法论文。
2. 解决的问题：用 Hydra 配置切换检测、Re-ID、跟踪、可视化和评测，并保存 tracker state。
3. 源码公开，MIT。2026-05-01 仍有推送。
4. 框架本身不附带足球专用权重。具体模块各自下载 YOLO、Re-ID 等权重。
5. 可以接任意视频，但默认数据集和 SoccerNet 配置面向转播跟踪，不自动适配固定全景的小人尺度。
6. 无独立检测或跟踪榜分数。SoccerNet-GSR 基线建立在它上面。
7. 取决于所选模块。官方 conda 示例是 PyTorch 2.6 与 CUDA 12.4。8 GB 是否够用要按模块测，本次未测。
8. 安装说明是 uv / conda 和 bash。未声明 Windows 支持。
9. 框架 MIT。接进去的 YOLO、StrongSORT、PRTreID、标定模块仍受各自许可证约束。StrongSORT 为 GPL-3.0。
10. 只适合作为离线实验台，把哲诚的 `detections.jsonl` 转成它的输入再对比跟踪器。不替换现有 CLI。
11. 中高。要维护第二套环境和数据格式。
12. 不作为第一优先。有了标注片段后，可用它快速对比跟踪器，但对比结果仍要回到哲诚自己的指标。

### 5.3 Roboflow Sports、Supervision 与足球数据集

1. 无单独学术论文作为本仓库的主结果。代码：[roboflow/sports](https://github.com/roboflow/sports)，[roboflow/supervision](https://github.com/roboflow/supervision)。检测数据：[football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc)。球场关键点：[football-field-detection](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi)。
2. 解决的问题：提供体育场景的示例代码、跟踪可视化、球队划分和关键点到球场的变换示例。
3. sports 与 supervision 源码公开，均为 MIT。sports 在 2026-12-15 仍有推送。
4. 数据集页面列出已训练模型。YOLOv8 微调权重会继承 AGPL-3.0。Roboflow 自己的说明写明：自托管 YOLO 需要商业许可以及 AGPL，替代方案是 Apache-2.0 的 RF-DETR。
5. 示例和 372 张检测图、317 张球场关键点图主要来自转播或 Kaggle 抽帧，不是哲诚的固定全景。
6. 检测集页面公布 mAP@50 83.0%、召回 88.0%，样本 372 张。球场关键点页面公布 mAP@50 100%，样本 317 张。这两个数不能当作哲诚漏检率或标定米制误差。
7. 示例推理可在消费级 GPU 上跑。8 GB 是否足够取决于所选检测模型，本次未测。
8. 安装是普通 pip。官方 sports README 要求 Python 3.11+，未写 Linux 独占。Windows 兼容性本次未实测，风险低于 mmcv 栈。
9. 代码 MIT。两个足球数据集页面标注 CC BY 4.0，使用需署名，并在下载时复查当时页面。YOLO 权重不是 MIT。
10. 检测数据可用于微调对照。`ViewTransformer` 一类示例只能说明单应变换，不能替代带失败拒绝的标定。
11. 中。数据下载和权重许可要分开处理。
12. 检测数据值得优先做小规模对照。球场关键点模型不优先，页面分数不可当作标定验收。

### 5.4 ByteTrack

1. 论文：[ByteTrack](https://arxiv.org/abs/2110.06864)，ECCV 2022。代码现指向 [FoundationVision/ByteTrack](https://github.com/FoundationVision/ByteTrack)，原地址 `ifzhang/ByteTrack`。
2. 解决的问题：高分框先关联，低分框再补一次，减少漏检造成的断轨。关联主体是 IoU，不是足球身份。
3. 源码公开，MIT。最近一次推送为 2024-06-19。
4. 提供 YOLOX 检测权重链接。权重训练数据包含 MOT 等，不能默认用于商业再分发，需按发布页再核。
5. 算法可用于固定机位，因为不依赖摄像机平移。它不处理同队外观，也不输出球场坐标。
6. MOT17 test、private detection：MOTA 80.3，IDF1 77.3，HOTA 63.1，2196 次 ID switch，V100 上 29.6 FPS。检测器是 YOLOX-X。
7. 关联本身很轻。瓶颈在检测器。V100 数字不能直接当成 8 GB 笔记本数字。
8. 官方仓库以 Linux 训练脚本为主。跟踪逻辑可移植，本次未在 Windows 验证。
9. 代码 MIT。YOLOX 代码 Apache-2.0。检测权重另核。
10. 哲诚已经实现同类两阶段关联，不应再拷贝该仓库。可对照的是关联阈值，但两边的数字不能直接比：ByteTrack 仓库 `tools/track.py` 的默认 `match_thresh` 是 0.9，而且这是代价阈值，第一次关联的代价是 IoU 距离，MOT17 还会融合检测分数。哲诚当前 `match_thresh` 为 0.3，并且代码按 IoU 不低于该值来接受匹配。对照实验应使用同一检测框。
11. 低，若只比较思路。高，若要复现其检测训练。
12. 不优先复现仓库。优先用哲诚现有检测框，比较 IoU 阈值和尺度门对换人的影响。

### 5.5 BoT-SORT

1. 论文：[BoT-SORT](https://arxiv.org/abs/2206.14651)。代码：[NirAharon/BoT-SORT](https://github.com/NirAharon/BoT-SORT)。
2. 解决的问题：在 ByteTrack 式关联上加入更合适的卡尔曼状态、相机运动补偿，以及可选 Re-ID。
3. 源码公开，MIT。最近一次推送为 2024-08-08。
4. 仓库提供跟踪与 Re-ID 相关权重入口。Re-ID 权重的训练数据许可需单独核对。
5. 相机运动补偿针对转播跟拍或晃动。固定高机位收益有限。Re-ID 对出画再入画有用，但同队外观仍难。
6. 仓库公布 MOT17 test：BoT-SORT 为 MOTA 80.6、IDF1 79.5、HOTA 64.6；BoT-SORT-ReID 为 MOTA 80.5、IDF1 80.2、HOTA 65.0。论文摘要写的是 80.5 / 80.2 / 65.0。两处数字不完全相同，引用时要注明出处。
7. 不带 Re-ID 时主要成本仍是检测。带 Re-ID 会增加显存，8 GB 需实测。
8. 依赖 PyTorch 与常见跟踪库。官方未把 Windows 写成一等支持，本次未验证。
9. 代码 MIT。若启用的 Re-ID 权重来自其他数据集，权重许可单独记录。
10. 若固定机位对照后换人仍多，再把相机运动补偿以外的部分（两阶段关联、可选外观）接到现有 `ByteTracker` 接口外做实验。不先改生产默认值。
11. 中。
12. 值得做小范围对照，优先级低于检测和标定。不要仅因 MOT17 第一就替换当前跟踪器。

### 5.6 PRTreID

1. 论文：[PRTreID](https://arxiv.org/abs/2401.09942)，MMSports 2023。代码：[VlSomers/prtreid](https://github.com/VlSomers/prtreid)。
2. 解决的问题：一个骨干同时做个人 Re-ID、队伍归属和角色分类，给跟踪提供外观特征。
3. 源码公开。GitHub 未识别 SPDX。仓库 LICENSE 是 Hippocratic License 3.0，带用途限制，不是 MIT/Apache/GPL。
4. README 指向通过 sn-gamestate 训练和取用，没有把「任意商业使用」写成许可。权重来源和 SoccerNet 数据条款绑定。
5. 论文检索集来自转播 SoccerNet-Tracking 裁剪图。固定全景里球员更小，论文分数不能外推。
6. 该检索测试集：Re-ID mAP 72.59、Rank-1 89.57；队伍 mAP 92.89、Rank-1 97.60；角色准确率 94.27。这是裁剪图检索，不是整场跟踪 IDF1。
7. 论文未在该摘要表给出 8 GB 推理显存。GSR 基线把 Re-ID 放在 A100 上测，batch 16 时 14.5 FPS。
8. 依赖 torchreid 系训练代码。官方说明要求配合 sn-gamestate，后者未提供 Windows 步骤。
9. HL3 限制部分主体和用途，并带违约终止条款。在完成许可审查前，不接入，不下载权重进项目缓存策略。
10. 现有 `AppearanceExtractor` 可以以后替换特征函数。在许可允许之前，先用 MIT 的 OSNet 做对照。
11. 高，主要是许可证和训练数据，而不是特征维度。
12. 不优先实测。

### 5.7 TVCalib

1. 论文：[TVCalib](https://arxiv.org/abs/2207.11709)，WACV 2023。代码：[MM4SPA/tvcalib](https://github.com/MM4SPA/tvcalib)。
2. 解决的问题：先分割球场线和区域，再迭代优化摄像机参数，使球场模型的重投影贴近分割结果。
3. 源码公开。LICENSE 文件为 MIT。最近一次推送为 2024-04-27。
4. README 提供分割权重 `train_59.pt` 的下载地址。权重训练用了 SoccerNet 标定数据，权重再分发前要核对该下载页条款。代码 MIT 不等于权重无限制。
5. 面向转播中不同机位，包括主摄像机。固定全景若畸变更大，论文的针孔加可选畸变设置要重新验证。
6. SN-Calib-test 中景 1454 张。使用预测分割时：TVCalib 的摄像机标定 JaC@5 54.8、完整率 100、FS 54.8；带 τ 自校验时 JaC@5 57.6、完整率 93.7、FS 53.9。使用真值分割时更高，那不是自动系统的成绩。
7. README 给 conda 环境，并说明可按硬件改 PyTorch。论文和 README 都没有给出 8 GB 实测。分割网络需要 GPU 才有实际速度。
8. 提供 conda `environment.yml` 和 bash/wget。未声明 Windows。本次未验证。
9. 代码 MIT，可商业使用并保留版权声明。权重和 SoccerNet 数据分开审查。
10. 作为独立环境中的标定对照：输入帧，输出单应矩阵或相机参数，再由哲诚投影脚点。失败帧保持坐标为空。进程外调用不自动消除代码、权重或数据的许可义务。
11. 中。
12. 值得实测，但排在 PnLCalib 对照之后或并行。选择标准是哲诚全景上的米制误差和失败拒绝，不是 2023 年论文是否被基线采用。

### 5.8 PnLCalib

1. 论文：[PnLCalib](https://arxiv.org/abs/2404.08401)，后被 CVIU 接收。代码：[mguti97/PnLCalib](https://github.com/mguti97/PnLCalib)。
2. 解决的问题：检测球场关键点和线段端点，先做相机标定，再用点和线一起做非线性精修。
3. 源码公开。LICENSE 为 GPL-2.0-or-later。2026-10-26 仍有推送。
4. README 在 GitHub Releases 提供 `SV_*` 与 `MV_*` 权重，并写明权重为 CC BY 4.0，允许包括商业在内的使用，条件是署名。代码 GPL 与权重 CC BY 是两套条款。
5. 单视角权重面向主摄像机。固定高机位全景可能更接近「看得见更多线」，也可能有桶形畸变和拼接。2026-03 的更新说明加入了镜头畸变优化，但是否在哲诚相机上有效必须实测。
6. SN22-test-center、1454 张主摄像机中景：单视角加 PnL 精修的 JaC@5 80.6、JaC@10 91.6、完整率 98.7、FS 79.5。不加精修时 JaC@5 74.4、FS 73.8。同表 TVCalib 为 JaC@5 54.8、FS 54.8。WC14-test 上单视角加精修 JaC@5 85.9、FS 85.9。JaC 是线段重投影是否落在 5/10/20 像素内，不是球员位置的米制误差。
7. 训练默认 batch 2，骨干为 HRNet。推理显存未在 README 写明。8 GB 上的抽帧推理值得测，本次未测。
8. 提供 conda 和 `source env/bin/activate`，评测脚本是 bash。未声明 Windows。
9. 代码分发受 GPL 约束；README 写明可与 GPLv3 和 AGPLv3 项目相容。把 GPL 代码链进以后若要闭源分发的程序，需要单独做许可决策。进程外调用不自动消除这些义务，本次不把它定为可闭源集成。当前个人非商业复现可以先在独立环境运行，不把源码拷进本仓库。代码 GPL、权重 CC BY 4.0、训练数据条款要分开记录。
10. 在独立环境中输出每帧或每个稳定时段的单应矩阵，转换成哲诚的 `pitch_x_m` / `pitch_y_m`。关键点不足时输出失败，坐标留空。
11. 中。几何输出好接，许可证和 Windows 是主要成本。
12. 是。它是当前公开主摄像机标定数字里最强、且权重条款写得最清楚的一项。实测前不替换现有标定。

### 5.9 No Bells, Just Whistles

1. 论文：[NBJW](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Gutierrez-Perez_No_Bells_Just_Whistles_Sports_Field_Registration_by_Leveraging_Geometric_CVPRW_2024_paper.pdf)，CVPRW 2024。代码：[mguti97/No-Bells-Just-Whistles](https://github.com/mguti97/No-Bells-Just-Whistles)。
2. 解决的问题：用球场几何生成关键点，再用 DLT 做相机标定。它是 PnLCalib 的前一版，没有后来的点线精修。
3. 源码公开。LICENSE 为 GPL-2.0。最近一次推送为 2024-10-25。
4. README 提供与 PnLCalib 同名风格的权重下载。该 README 没有像 PnLCalib 那样单独写明权重的 CC BY 4.0。权重许可在本次核对中视为未单独声明。
5. 与 PnLCalib 相同，训练和测试来自转播标定集。
6. SN22-test-center：单视角 Acc@5 75.3、完整率 97.8、FS 73.7。SN23-test 多视角 Acc@5 73.7、完整率 77.5、FS 57.1。WC14-test：Acc@5 80.4、FS 80.0。BroadTrack 论文在 sn-gamestate 的 1080p 片段上复述 NBJW 为 JaC5 37.14；分辨率和数据集不同，不能和 75.3 直接相减。
7. 与 PnLCalib 同类 HRNet 推理。显存未公布。
8. conda 与 bash。未声明 Windows。
9. 代码 GPL-2.0。权重许可未在 README 单独写清，不能沿用 PnLCalib 的 CC BY 声明。
10. 仅当 PnLCalib 环境装不上时，作为同一作者体系的备选对照。
11. 中。
12. 不单独优先。先测 PnLCalib。

### 5.10 TrackEval

1. 论文：HOTA 指标见 [Luiten 等, HOTA](https://arxiv.org/abs/2009.07736)。代码：[JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval)。SoccerNet 分支：[SoccerNet/sn-trackeval](https://github.com/SoccerNet/sn-trackeval)。
2. 解决的问题：计算 HOTA、MOTA、IDF1 等跟踪指标。sn-trackeval 增加 GS-HOTA。
3. 两者源码均公开，均为 MIT。TrackEval 最近推送 2024-07-03；sn-trackeval 为 2025-07-29。
4. 不需要模型权重。
5. 与机位无关。它不产生轨迹，只给已有预测和真值打分。
6. 工具本身无检测精度。SoccerNet-GSR 用 GS-HOTA；普通 MOT 用 HOTA。GS-HOTA 的 5 m 是匹配容差，不是定位已经准确到可以验收速度。
7. CPU 即可。
8. 纯 Python 评测，Windows 风险低，本次未实测。
9. MIT。真值数据的许可另算。
10. 把哲诚 `tracks.jsonl` 转成 MOT 或 SoccerNet 预测格式，对人工抽检片段计算 HOTA、IDF1 和 ID switch。速度和标定另做米制抽查，不塞进 HOTA。
11. 低。
12. 是，第一优先。没有这套分数，后面的模块替换无法验收。

### 5.11 SkillCorner Open Data

1. 无对应算法论文作为本库的主引用。数据与说明：[SkillCorner/opendata](https://github.com/SkillCorner/opendata)。
2. 解决的问题：提供 10 场转播跟踪结果、事件和部分身体姿态，展示一种已平滑的广播跟踪数据格式。它不提供可运行的检测或标定模型。
3. 仓库公开。GitHub 许可证为 MIT。2026-09-14 仍有推送。数据文件走 Git LFS。
4. 无模型权重。
5. 样本是 2024/2025 澳大利亚 A-League 的转播跟踪，不是固定全景原始视频。
6. README 写明：部分点错误，所给球员身份约 97% 正确，原始速度和加速度需要平滑。坐标单位为米，原点在球场中心，采样 10 FPS，并区分检测与外推。
7. 读 JSONL 不需要 GPU。
8. 数据读取与操作系统无关。
9. 仓库 LICENSE 为 MIT。README 要求使用时注明 SkillCorner。再分发前仍应复查仓库当时的数据说明，不能只看代码许可证就转卖数据。
10. 只作字段对照：中心原点、`is_detected`、身份错误率的公开自我披露、速度必须平滑。不把其外推坐标抄进哲诚导出。
11. 低。
12. 值得下载一小段做格式和速度分布对照，不作为算法替换。

### 5.12 SoccerTrack v2

1. 论文：[SoccerTrack v2](https://arxiv.org/abs/2508.01802)。代码：[AtomScott/SoccerTrack-v2](https://github.com/AtomScott/SoccerTrack-v2)。数据：[Hugging Face](https://huggingface.co/datasets/atomscott/soccertrack-v2)。
2. 解决的问题：提供固定全景 4K、整场长度的位置、身份、角色、队伍和球事件标注，并给出重建基线。
3. 代码公开。README 写明代码 MIT。GitHub 接口返回的许可证字段是 NOASSERTION，因为数据许可证另放在 `LICENSE-DATA`，不能只看这个字段就认定没有许可证。
4. 无必须绑定的生产权重。基线是作者组装的参考系统。
5. 这是本次名单里和哲诚机位最接近的公开数据：固定全景、覆盖全场、半场 45 分钟。比赛是大学业余级别，不能代表所有哲诚场地。
6. 下列精确数字均来自 arXiv:2508.01802v2（HTML，页面日期 2026-10-05；摘要页写明 latest version v2）。本次没有下载数据集，也没有复跑基线。这些数字只描述该论文的适配基线，不作为哲诚选型或验收依据。
   - **12.25 / 8.53 / 18.24 / 82.71 / 21.66，以及开场 30 秒的 31.35 / 55.72。** 出处：第 2.3 节 Table 3 的 “Mean, all twenty halves” 行。口径：二十个半场各自独立、同一配置跑完整半场，以及各自独立只跑开场 30 秒；官方 GS-HOTA 按角色、队伍、球衣匹配；Attrs off 关闭属性匹配。均值是各半场未四舍五入分数的未加权平均。测试划分四段半场的官方均值是 10.96（整半场）和 25.29（开场 30 秒），与二十段平均不是同一个数。
   - **关闭属性匹配后，整半场 AssA 在 3.3 到 18.6 之间。** 出处：第 2.3 节正文，并指向 Supplementary Table 1 的整半场块。该表未四舍五入的 AssA 最低为 M1 下半场 3.27，最高为 M10 上半场 18.63；正文写成 3.3 到 18.6。这是关闭属性匹配后的关联分，不是官方 AssA 平均 18.24。
   - **位置量化到 1.05×0.68 m，手标关键点自洽大约 2–3 m。** 出处：第 4.2 节。1.05 m 与 0.68 m 是球场长宽各百分之一的标注网格。2–3 m 是把手标对应点用平面单应重投影后，在球场上的中位自洽，远半场更差。论文同时写明：这两项都不测量提供方自身的定位精度，也没有独立参考点残差。
   - 作者写明基线在发布数据上做过适配，包括一段测试半场的前缀，因此不是未调参的迁移成绩。在各自独立运行的比较里，每一个半场的整段分数都低于它自己的开场 30 秒分数。作者另做了一次固定预测、只改变评分窗口的实验，其中有两个半场的整段分数高于开场 30 秒，所以不能把「每一半场」写成所有实验都成立。
7. 跑其重建基线需要 GPU。论文未给出哲诚目标显卡上的数字。
8. 数据读取可用 Windows。基线依赖未在本次做 Windows 验证。
9. 数据 LICENSE-DATA 为 CC BY 4.0，允许署名后的商业使用。代码 MIT。下载 Hugging Face 数据前仍要接受其页面条款。
10. 用作固定全景的外部考题：检测、45 分钟身份、标定米制误差分开报。不把 12.25 或 31.35 写成哲诚成绩。
11. 中。数据体积大，本次没有下载。
12. 是。它能防止用 30 秒转播分数代替全场验收。

### 5.13 其他已核对、但不在用户名单首位的候选

**YOLOX。** [论文](https://arxiv.org/abs/2107.08430)，[Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)，代码 Apache-2.0。KIST GSR 和 Deep-EIoU 都用它做检测骨干。适合作为可商业使用的检测器对照。代码许可、官方 COCO 权重、以及以后若使用的足球微调权重和训练数据，要分开记录。必须在足球框上微调后，才和 YOLO11s 比漏检。权重许可按具体发布页另核。优先级：S 级检测对照里的候选实现。

**RF-DETR。** [roboflow/rf-detr](https://github.com/roboflow/rf-detr)，Apache-2.0。Roboflow 文档把它作为 YOLO 的非 AGPL 替代。2025 GSR 的 Playbox & MIXI 方案使用了 RF-DETR。架构和代码许可更宽，不等于已经有可在哲诚全景上使用的足球权重。尚未在哲诚全景上验证小目标召回。优先级：与 YOLOX 并列的检测对照。

**Deep-EIoU。** [论文](https://arxiv.org/abs/2306.13074)，[hsiangwei0903/Deep-EIoU](https://github.com/hsiangwei0903/Deep-EIoU)。论文报告 SportsMOT 上 HOTA 77.2，SoccerNet-Tracking 上 HOTA 85.4。后者使用数据集提供的 oracle 检测，85.4 不是端到端检测成绩。SportsMOT 的 77.2 使用在该数据集上微调的 YOLOX-X。仓库根目录没有 LICENSE 文件，GitHub 许可证为空。KIST 方案使用了 Deep-EIoU，但不能因此把无许可证代码拷进哲诚。优先级：B，只参考「体育场景不要盲信线性运动模型」。

**KIST Broadcast2Pitch。** 2025 GSR 冠军说明见 [SoccerNet 2025 结果](https://arxiv.org/abs/2508.19182)。代码：[yinmayoo185/SoccernetGSR](https://github.com/yinmayoo185/SoccernetGSR)。GS-HOTA 63.90。README 要求 Linux、NVIDIA GPU、Python 3.12，权重走网盘。GitHub 无许可证。README 还写明仓库里的标定实现与挑战说明论文不完全相同。优先级：B 到 C。可阅读其 split-and-merge 思路，不整仓接入。

**GTA-Link。** [sjc042/gta-link](https://github.com/sjc042/gta-link)，MIT。用于离线连接断裂轨迹。适合在在线跟踪稳定之后再评估，不能掩盖检测漏检。优先级：A，但排在检测、标定和在线身份之后。

**torchreid / OSNet。** [KaiyangZhou/deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid)，MIT。OSNet 论文为 ICCV 2019。可作为不引入 HL3 的外观对照。ImageNet 或行人预训练不等于足球同队可分，必须用哲诚裁剪图测。优先级：A。

**StrongSORT。** [dyhBUPT/StrongSORT](https://github.com/dyhBUPT/StrongSORT)，GPL-3.0。GSR 论文基线使用 StrongSORT 加 PRTreID。GPL 代码不作为默认可替换模块。优先级：B。

**PARSeq。** [baudm/parseq](https://github.com/baudm/parseq)，Apache-2.0。当前阶段的基础数据生产可以把号码留空。号码错误会污染 GS-HOTA，但哲诚当前速度链路不依赖号码。优先级：B，等位置和身份稳定后再测。

**MMOCR。** [open-mmlab/mmocr](https://github.com/open-mmlab/mmocr)，Apache-2.0。GSR 基线用它读号码，论文消融显示号码模块耗时高。与 PARSeq 相同，不进入当前第一轮替换。

**BroadTrack。** [论文 WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Magera_BroadTrack_Broadcast_Camera_Tracking_for_Soccer_WACV_2025_paper.pdf)，[evs-broadcast/BroadTrack](https://github.com/evs-broadcast/BroadTrack)。sn-gamestate、1920×1080：JaC5 56.88，JaC10 79.79，平均重投影误差 5.02 像素，完整率 100。同表 TVCalib JaC5 19.88，NBJW JaC5 37.14。它假设三脚架、摇摄和变焦，这和固定全景相机不是同一模型。源文件头的许可以使用范围是非商业内部研究，衍生作品归 EVS，禁止分发和向第三方提供访问。优先级：C。

**jersey-number-pipeline。** [mkoshkina/jersey-number-pipeline](https://github.com/mkoshkina/jersey-number-pipeline)。仓库台账已记录为 CC BY-NC 3.0。不可作为商业依赖。优先级：C。

## 6. 本次没有做的验证

- 没有 clone 上述仓库，没有在 RTX 5060 或任何 GPU 上跑推理。
- 没有下载 SoccerNet、SoccerTrack、SkillCorner 或 Roboflow 数据。
- 没有在 Windows 上安装 mmcv、PnLCalib、TVCalib 或 KIST 环境。
- 没有把任何论文分数登记为哲诚准确率。

因此本库可以支持「先测什么、哪些许可不能碰、哪些分数不能横比」。它不能支持「替换某模块后漏检或速度已经合格」。
