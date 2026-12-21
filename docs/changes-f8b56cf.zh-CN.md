# SightIndex 代码改动记录

本文按 [GitHub 提交 f8b56cf](https://github.com/otterview-labs/SightIndex/commit/f8b56cfb3e5d78e49915f8891ab6c1b34505ca36) 相对父提交 `36a4adc` 的差异整理。该提交已推送至 `codex/otter-merge-20261006`。文档只记录代码改动，不包含部署验收结果。

本次主要交付了**上传视频定位回放、失败标签任务定向重试、部署与模型校验、ReID 离线评估**。人体模型、检索排序和生产阈值保持原样。后来反馈的“搜白衣却出现白盒子和绿衣人”仍需单独修复。

## 1. 用户能看到哪些变化

| 场景 | 改动 | 使用限制 |
| --- | --- | --- |
| 从搜索结果回看视频 | 图找人、观察表、普通搜索和聊天结果都增加了独立的回放按钮。点击后定位到命中帧，再尝试静音播放 | 浏览器拦截自动播放时可手动播放。旧抓拍缺少视频关联或可靠时间时显示原因 |
| 上传浏览器难以播放的视频 | 开启兼容处理后，可直接播放的 MP4 复用原件，其他受支持格式可生成 H.264 MP4 副本 | 只处理新上传。原件保留，默认转码副本不含音频。此功能未接入摄像头连续录像 |
| 排查标签缺失 | 任务接口列出等待、运行、失败数量和脱敏后的失败原因，可对单条失败任务重试 | 每次手动重试只增加一次机会，保留累计失败次数。任务成功不保证标签内容正确 |

## 2. 代码具体改在哪里

### 视频上传、存储与播放

- `app/services/video_preparation.py` 新增 FFmpeg 和 FFprobe 处理流程。限制并发、CPU 线程、时长、像素、输出大小与磁盘余量。失败保留原件，未完成的副本不会对外提供。
- `app/services/video_processing.py` 从实际播放文件抽帧。解码时间缺失、停滞或倒退时，将定位标为未知，避免用平均帧率猜时间。部分帧已提交时保留对应视频。
- `app/models/media.py`、`app/db/session.py` 和 `app/schemas/media.py` 增加视频资产表 `video_assets`，在图片记录中保存 `source_video_url` 和 `video_offset_seconds`。旧记录保留空值。
- `app/services/video_playback.py` 和 `app/api/media.py` 校验视频路径、文件及时间偏移。读取回放信息不会触发转码。
- `app/services/video_retention.py` 及 `scripts/cleanup_media_before.py`、`scripts/cleanup_non_crossing_stream_frames.py` 限制旧图片清理任务可删除的文件，保护视频原件和播放副本。
- `frontend/src/components/VideoPlaybackButton.vue` 统一处理定位、播放、错误提示和关闭时停止播放。接入组件包括 `ReidView.vue`、`ObservationsView.vue`、`SearchResultCard.vue`、`ChatResults.vue`，同时更新 API 客户端与类型声明。

### 标签队列与检索索引

- `app/api/attributes.py`、`app/services/vector_index_queue.py` 增加定向重试和状态检查。普通采集和自动补漏会跳过已耗尽重试次数的标签任务。
- `app/services/attribute_failures.py`、`app/services/attribute_backfill.py` 将连接失败、超时、认证错误、媒体缺失等归类为固定原因码，避免在接口或回填记录中暴露上游错误正文。
- `app/services/index_identity.py` 统一计算 Milvus 命名空间、集合名和 ReID 索引指纹。`reid_index.py`、`vector_index.py` 与部署工具复用相同计算规则，沿用既有向量空间。

### 新增或调整的接口

| 方法与路径 | 用途 |
| --- | --- |
| `POST /api/videos/upload` | 上传处理，开启兼容准备后返回视频 ID、原件地址、兼容状态和音频信息 |
| `GET /api/images/{image_id}/playback` | 根据帧查找视频和命中时间 |
| `GET /api/person-crops/{crop_id}/playback` | 根据人体裁剪追溯父帧并定位播放 |
| `GET /api/videos/{video_id}/clips` | 分页查询视频实际关联的帧、裁剪和处理状态，未知视频返回 404 |
| `GET /api/attributes/jobs` | 查看任务数量、失败原因和重试状态 |
| `POST /api/attributes/jobs/{crop_id}/retry` | 为指定的失败任务申请一次重试 |

### 部署与模型准备

| 入口 | 主要改动 |
| --- | --- |
| `deploy.sh` | 统一选择容器或 RTX 5090 systemd 部署，支持只读预检 |
| `deploy/containers/` | 支持指定 Compose 项目名、绑定部署目录、备份数据库、核对实际镜像和服务状态。修复打包时误排除 `app/models` 数据库模型源码的问题 |
| `deploy/models/` | 支持按模型清单核验摘要、离线导入、显式下载和中断恢复 |
| `deploy/rtx5090/` | 更新安装、同步与校验脚本，增加代码包白名单、文件摘要校验和 SQLite 副本迁移支持 |

视频兼容处理开关 `VIDEO_PREPARATION_ENABLED` 默认关闭。默认上限为 2 个 CPU 线程、120 秒处理时间、5 分钟视频时长、207 万像素和 128 MiB 输出，另保留至少 512 MiB 空闲空间。

## 3. ReID 评估发现了什么

`scripts/evaluate_reid_walkthrough.py` 改为离线读取人工反馈 CSV。脚本分别统计人体、人脸、标签的有效证据覆盖率和误判情况。缺少证据时跳过该项，不自动修改生产配置。

当时有 32 对人工反馈，其中 10 对同人、22 对不同人。

| 单项规则 | 当时的结果 |
| --- | --- |
| 人体分数 ≥ 0.50 | 10 对同人中通过 9 对，22 对不同人中误通过 19 对。这批候选的精确率为 32.1% |
| 人脸相似度 ≥ 0.45，可靠性 ≥ 0.70 | 32 对均缺少可用人脸相似度，无法评价人脸规则 |
| 累计 2 个稳定标签冲突才排除 | 30 对有可比较标签，其中 20 对不同人全部通过 |

这些数字仅描述历史候选的单项规则。样本没有独立留出集，无法据此推算整体 ReID 准确率或白衣搜索准确率。脚本生成阈值建议至少需要该模态有有效分数的 30 对正例和 60 对负例，本次没有调参。

## 4. 白衣搜索误报的处理状态

用户反馈搜索“穿白色衣服的人”出现白盒子和绿衣人。暂时未取得这两条结果的实际检索路径和标签，无法归因于 CLIP。

该提交没有修改 `app/services/search.py`、`app/services/semantic_search.py` 或 `app/services/appearance_attributes.py`。后续建议先复现两条误报，核对实际人体裁剪、上衣标签与页面显示的图片，再验证以下改法。

1. 明确指定服装颜色时，优先按上衣标签筛选，语义相似候选单独展示。
2. 核验裁剪中是否有人，并限制上衣颜色取样区域，减少背景和手持物干扰。
3. 同一次经过用多张清晰帧核对颜色。颜色不确定时单列，避免混入白衣主结果。
4. 用白盒子、绿衣人和背光白衣等样本同时检查误报与漏检，通过后再考虑回填历史标签。

## 5. 变更规模与资料

Git 统计共 83 个文件，新增 18,738 行，删除 737 行，包含源码、测试、文档和生成的接口类型。按目录统计，应用后端 16 个、前端 12 个、部署目录 21 个、脚本 3 个、测试 20 个、文档目录 5 个、根目录 6 个。

- [完整代码差异](https://github.com/otterview-labs/SightIndex/commit/f8b56cfb3e5d78e49915f8891ab6c1b34505ca36)
- [一键部署说明](one-click-deployment.zh-CN.md)
- [模型部署说明](model-deployment.zh-CN.md)
- [跨摄像头走测与校准](reid-walkthrough-calibration.md)
