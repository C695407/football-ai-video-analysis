# 许可证台账

前提：当前按**个人、非商业**用途推进。若以后开源发布，或转为商业使用、在线服务，必须重新核查下列每一项（尤其是 AGPL 依赖与 CC BY-NC 模块），并在必要时更换实现或调整发布形式。

本台账把**代码、模型权重、数据集**分开记录。未核实许可的材料不得拷贝进本仓库。

## 一、代码

| 项目 | 许可 | 本仓库用法 | 备注与风险 |
| --- | --- | --- | --- |
| 本仓库 `football-ai-video-analysis` | 待定（尚未选择对外许可证） | 私有开发 | 对外开源前再定许可证，且须能覆盖依赖义务 |
| [COSMIC-DAWN-PH/football-analysis](https://github.com/COSMIC-DAWN-PH/football-analysis) 及上游 [mradovic38/football-analysis](https://github.com/mradovic38/football-analysis) | MIT（代码） | **已选定的主分析底座**；阶段 0 只作设计参考，**不拷贝**其源码 | 已有热力图与战术摘要，较适合个人项目先起步。以后引入代码时须保留版权与许可声明 |
| Ultralytics YOLO（主底座常见依赖） | AGPL-3.0 | 计划作为检测依赖，阶段 0 尚未安装 | 若公开代码或提供网络服务，AGPL 可能要求开放相应源码。进入阶段 1 前须确认使用方式；如需更宽松许可，应评估替代检测器 |
| [mkoshkina/jersey-number-pipeline](https://github.com/mkoshkina/jersey-number-pipeline) | CC BY-NC 3.0 | **计划中的球衣号码模块**；个人非商用可用 | **不可用于商业用途**。商用前必须更换方案。另：有来源称 Yerdana 相关号码识别准确率为 93.04%，该数字**未经本项目核实**，不得当作已验收指标 |

### 仅可参考、禁止拷贝（无 LICENSE 或不作为依赖引入）

以下仓库没有清晰的可再分发许可证，或不应作为本项目的代码来源。可以阅读思路，**不得拷贝其源代码、权重或数据文件到本仓库**：

- [Streakfull/Soccer-Tracking](https://github.com/Streakfull/Soccer-Tracking)（无 LICENSE）
- [Khoagoodkid/soccer-player-detection](https://github.com/Khoagoodkid/soccer-player-detection)（无 LICENSE）
- [abdullahtarek/football_analysis](https://github.com/abdullahtarek/football_analysis)（教程仓，不采用）
- [oliveraw/soccernet-jersey-number-recognition](https://github.com/oliveraw/soccernet-jersey-number-recognition)（无清晰可拷贝许可，仅可参考）

## 二、模型权重

| 项目 | 许可 | 本仓库用法 | 备注与风险 |
| --- | --- | --- | --- |
| 主底座相关检测 / 分割 / 关键点权重 | **未随本仓库捆绑**；选用时必须单独核实权重许可 | 不得提交 `*.pt` / `*.pth` / `*.onnx` 等文件 | 代码为 MIT 并不等于权重可自由再分发。下载与使用前须核对官方说明与训练数据许可 |
| YOLO / Ultralytics 官方权重 | 须按 Ultralytics 当时条款核实（代码侧为 AGPL-3.0） | 本机缓存，不入库 | 与 AGPL 依赖一并评估发布形态 |
| 球衣号码流水线所用权重 | 随 CC BY-NC 3.0 代码，按非商业条款使用 | 本机缓存，不入库 | 商用不可继续使用 |

## 三、数据集与输入视频

| 项目 | 许可 / 使用范围 | 本仓库用法 | 备注与风险 |
| --- | --- | --- | --- |
| 用户自行提供的电视转播足球视频 | 由用户对其使用权负责 | **首选输入**；经 CLI 或配置传入，运行时探测规格 | **禁止**把比赛视频或剪辑提交到 GitHub。仓库不写死任何本地视频路径 |
| SoccerNet 公开任务数据 | 仅限个人研究与评测；完整原始比赛视频通常需要 NDA | 可用于个人评测，不入库 | 不得将 SoccerNet 媒体文件提交到 GitHub；未签署 NDA 不得使用受 NDA 保护的原始全场比赛 |
| 主底座可能涉及的 Roboflow 数据集 | 常见标注为 CC BY 4.0，**选用时必须复查当时的许可证与署名要求** | 未引入 | CC BY 4.0 需要署名；复查后再决定是否使用 |
