# 固定全景基础追踪：独立审查包

本目录只放审查文档、素材核对清单和参考记录。不改 `src/`，不提交视频、权重或运行产物。

| 文件 | 用途 |
| --- | --- |
| [MATERIALS.md](MATERIALS.md) | 与实现方对齐源视频、片段起止、校验值和时间戳 |
| [REFERENCE_PROTOCOL.md](REFERENCE_PROTOCOL.md) | 检测抽检、连续追踪审查和正式指标的记录规则 |
| [reference/clip_manifest.json](reference/clip_manifest.json) | 三段 20 秒片段的登记表。缺文件时保持空值 |
| [reference/detection_spotcheck.json](reference/detection_spotcheck.json) | 检测抽检记录。未看画面前不填人数 |
| [reference/tracking_review.json](reference/tracking_review.json) | 身份交换、断轨和错误接回的连续审查记录 |
| [INDEPENDENT_REVIEW.md](INDEPENDENT_REVIEW.md) | 本轮独立审查报告 |
| [GSR01_INDEPENDENT_REVIEW.md](GSR01_INDEPENDENT_REVIEW.md) | D 方案消融结果分析，以及裁判和门将的准确率问题 |

媒体文件不入库。路径只写在本机核对记录里，不写进默认配置。
