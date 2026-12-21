# SightIndex

[![Checks](https://github.com/otterview-labs/SightIndex/actions/workflows/checks.yml/badge.svg)](https://github.com/otterview-labs/SightIndex/actions/workflows/checks.yml)
[Apache-2.0 core](LICENSE_SCOPE.md)

[English](README.md) | [简体中文](README.zh-CN.md) | [首次体验](docs/first-run.zh-CN.md) | [反馈问题](https://github.com/otterview-labs/SightIndex/issues)

**在自己的环境里，检索图片、视频和摄像头画面。**

SightIndex 接入素材，提取原始帧与人员裁剪图，通过 Vue 控制台和 API 查看、检索。
先用 CPU 跑通上传与检测；需要文字检索或跨镜头候选时，再接入 embedding、VLM 和 ReID 服务。

[看看实际界面](docs/showcase.zh-CN.md) · [跑通样例](docs/showcase.zh-CN.md#本地体验) ·
[快速开始](#快速开始) · [部署说明](docs/deployment.zh-CN.md) · [发布流程](docs/release-process.zh-CN.md)

![七页演示首页](docs/assets/console-home.png)

[![SightIndex 实际控制台：按已有标签检索 HOG 裁剪图](docs/assets/console-search.png)](docs/showcase.zh-CN.md)

*实际页面截图，使用公开 NASA 样例、SQLite 和 OpenCV HOG。输入“深色”匹配的是 CV 已提取的标签；
未启用语义检索、人脸识别或 ReID。图片来源与使用边界见[样例说明](samples/README.md)。*

**在线体验**　打开 [GitHub 仓库](https://github.com/otterview-labs/SightIndex) 右侧 About 下的 Website。首页输入“深色”查看两张抓拍，在观察表点“用这张找人”做双图对照。监控页播放 [Mux 公开测试流](https://test-streams.mux.dev/)，与照片样例相互独立。找人、问图和人脸库使用浏览器模拟数据。七页均可访问，上传、写入和真实模型推理关闭。[部署演示站](deploy/demo/README.md)

## 从哪里开始

| 先看效果 | 在本地试用 | 接入自己的系统 |
| --- | --- | --- |
| [界面说明](docs/showcase.zh-CN.md) | [首次体验](docs/first-run.zh-CN.md)，跑通 CPU 样例 | [核心 API](docs/api-core-functions.zh-CN.md)和[部署说明](docs/deployment.zh-CN.md) |

## 从素材到人工复核

1. **接入素材**：图片、视频文件或 RTSP/HTTP 视频流。
2. **查看结果**：原始帧、人员裁剪图，以及裁剪图上实际已有的属性。
3. **检索候选**：按已有标签匹配，或通过另行配置的语义、ReID 索引查找候选。
4. **核对原始证据**：视频产生的记录可以按保存的时间偏移打开源视频；上传的静态图片没有源视频。

本项目是实验性参考实现。检索结果需人工核验，相似度不能证明身份或跨镜头连续轨迹。
使用生物特征功能时，请具备适当的合法依据、同意、访问控制与留存期限。

仅对接“上传、检索、人脸库”时，请参阅[核心接口文档](docs/api-core-functions.zh-CN.md)
和配套的[精简 OpenAPI](docs/openapi-core-functions.json)，其中注明部署版本、调用顺序与尚未实现的能力。

## 包含内容

- 图像、视频和实时视频流接入。
- 人员检测、裁剪图生成、缩略图和计数线。
- 人员、人脸、视觉和结构化属性搜索 API。
- 可选的 InsightFace 人脸嵌入。
- 可选的 Milvus 视觉与人员 ReID 向量索引。
- 可选的基于 SapiensID 的跨摄像头候选检索。
- 由 FastAPI 进程提供服务的 Vue 3 操作控制台。
- 常规部署使用 PostgreSQL，本地评估使用 SQLite。

SightIndex 返回排序后的证据和置信度元数据。ReID 结果只是候选项，不能作为身份认定或
摄像头之间连续轨迹的证明。

### 问图检索的两种模式

默认配置保留“严格标签匹配”，只查已解析的标签；属性为空时不会命中。
配置 Qwen 图文 embedding、独立 Milvus 视觉集合并回填历史索引后，可设置
`SEMANTIC_SEARCH_ENABLED=true`，让页面默认使用“Qwen 语义候选（需核验）”。
该模式调用独立的 `/api/search/semantic/person-crops`，不改变原标签检索语义。
返回的相似度不是准确率，颜色、性别等条件仍需核验，结果不用于自动关联人员身份。
页面显示索引覆盖、属性覆盖及增量索引开关；模型或索引故障显示错误而非空匹配。
详细的限制、验收和回退步骤见 `deploy/containers/README.md`。

## 先选择一条体验流程

| 想做什么 | 所需配置 |
| --- | --- |
| 上传图片，查看素材记录 | 默认 SQLite 配置 |
| 处理图片，查看检测出的人员 | 默认 OpenCV HOG 检测器，结果取决于图片 |
| 按已有标签检索 | CV 色调处理需本地姿态模型权重才能产生基础外观标签；更丰富的属性需配置 VLM |
| 用文字描述检索候选画面 | 语义 embedding、Milvus 与已建立的索引 |
| 比较不同摄像头的人员候选 | 可选 ReID 服务与索引，结果需人工核验 |

[首次体验指南](docs/first-run.zh-CN.md)说明上传、处理和查看结果的步骤，也说明服务启动后为何可能检索为空。

体验遇到问题时，可对照[接口响应](docs/first-run.zh-CN.md#对照响应确认流程)和[常见问题](docs/first-run.zh-CN.md#常见问题)，区分素材接入、人员检测、属性解析与索引配置。

## 架构

| 组件 | 作用 | 是否必需 |
| --- | --- | --- |
| FastAPI + Vue 控制台 | API、媒体接入、搜索和操作界面 | 是 |
| PostgreSQL 或 SQLite | 元数据和规范记录 | 是 |
| 本地文件系统 | 上传的媒体、帧、裁剪图、缩略图和模型 | 是 |
| Milvus | 视觉与 ReID 搜索的向量索引 | 可选 |
| ReID 服务 | 对人员裁剪图执行 SapiensID 推理 | 可选 |
| Embedding/VLM 服务 | 视觉嵌入、重排序和结构化属性 | 可选 |

API 进程还负责视频流捕获线程和向量索引队列。除非已将这些职责迁移到独立工作进程，
否则每套部署仅运行一个 API worker。

## 快速开始

前置条件：

- Python 3.11 或 3.12。可选的 InsightFace 环境仍依赖 NumPy 1.x。
- 锁定的前端工具链需要 Node.js 22.18 或更高版本。
- 默认 CPU 流程在支持的平台使用预编译 Python 包；可选模型运行时可能需要 C/C++
  编译工具链和对应平台的安装步骤。

克隆公开仓库并创建本地环境：

```bash
git clone https://github.com/otterview-labs/SightIndex.git
cd SightIndex
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.cpu.txt
cp .env.example .env
.venv/bin/python -m app.preflight
```

CPU 入口使用 SQLite + OpenCV HOG，不安装 Torch、InsightFace 或 Milvus 客户端。
HOG 用于检测人员；CV 衣着标签还需要可选的 Ultralytics 运行时和本地姿态权重，
通过 `APPEARANCE_POSE_WEIGHTS` 指定。预检会提示缺失项，不下载权重、不访问外部服务，
也不会执行模型推理。使用标签或语义检索前，请先阅读[首次体验](docs/first-run.zh-CN.md)。

各 requirements 文件共用 `constraints.security.txt` 中的安全版本下限。
`uv.lock` 解析的是 pyproject 环境，并不是这份 CPU requirements 的锁文件。
已安装的环境需要更新依赖，容器需要重新构建，才能应用[依赖安全修复](SECURITY_UPDATES.md)。

示例配置使用 SQLite，并禁用外部模型服务。构建控制台并启动 API：

```bash
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

在另一个终端中验证进程：

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/api/media/counts
```

然后打开：

- 控制台：`http://127.0.0.1:8000/`
- OpenAPI：`http://127.0.0.1:8000/docs`

进行前端开发时，运行 `npm --prefix frontend run dev`；Vite 监听 `5173` 端口，并默认将
API 请求代理到 `http://127.0.0.1:8000`。

接下来按[首次体验](docs/first-run.zh-CN.md#上传处理和查看结果)完成图片上传与处理。

仓库附带一张注明来源的公开图片，可在自己的实例上运行：

```bash
.venv/bin/python scripts/demo_walkthrough.py
```

脚本上传一张图片、执行检测、查询素材记录，并检查重复处理是否复用裁剪。
不下载模型，不调用外部模型服务。打开 `/observations` 查看结果。
检测数量会随模型与版本变化，这条流程用于验证操作，不是准确率测试。
界面与步骤见[实际界面与样例](docs/showcase.zh-CN.md)。

## 部署

原有部署资源采用由 systemd 管理的源码构建方式，并通过 Docker Compose 管理
PostgreSQL 和可选的 Milvus。另提供[独立镜像部署入口](deploy/containers/README.md)，
包含多阶段应用 Dockerfile、隔离的数据库与向量库，以及显式启用的 GPU ReID 服务。

部署指南提供 [English](docs/deployment.md) 和
[简体中文](docs/deployment.zh-CN.md) 两个版本，其中包括：

- 主机准备和依赖启动顺序；
- 环境配置文件的所有权和机密信息管理；
- PostgreSQL、Milvus、API 和可选 GPU 服务；
- 端口和网络暴露规则；
- 健康检查和业务级冒烟测试；
- 升级、备份和回滚。

`deploy/rtx5090/` 下提供 RTX 5090 单机配置。其封装脚本会构建全新的 CUDA 环境、验证模型
资源、备份本地 SQLite 或仓库管理的匹配 PostgreSQL 服务、按依赖顺序启动 Milvus 和
systemd 服务，并运行业务级冒烟测试。外部数据库需要另行完成经过验证的备份。该封装脚本
不会替你更新 Git 工作区；请先选择并记录一个经过审查的提交，然后按照专门的
[RTX 5090 章节](docs/deployment.zh-CN.md#rtx-5090-自动化方案)操作。

Jetson/AGX 辅助脚本位于 `deploy/agx/`。部分可选的 YOLO 和重排序辅助程序需要运维人员
提供容器镜像与模型路径；它们是集成方案，不是仓库内置镜像。

## 配置

`.env.example` 是配置模板的权威来源。它的默认配置刻意保持精简：

- 仓库工作目录中的 SQLite 数据库；
- 本地 `data/` 存储；
- 不启用 Milvus、VLM、视觉嵌入或 ReID 服务；
- API 绑定地址由启动 Uvicorn 的命令指定。

使用 PostgreSQL 进行开发时，请设置高强度的 `POSTGRES_PASSWORD`、更新 `DATABASE_URL`，
然后运行：

```bash
docker compose config --quiet
docker compose up -d postgres
```

使用 Milvus 时：

```bash
docker compose -f deploy/milvus/docker-compose.yml config --quiet
docker compose -f deploy/milvus/docker-compose.yml up -d
curl --fail http://127.0.0.1:9091/healthz
MILVUS_ENABLED=true .venv/bin/python scripts/check_milvus.py
```

Milvus 默认仅绑定回环地址。不要将 PostgreSQL、Milvus、模型服务或原始媒体存储直接暴露给
不受信任的网络。

### 身份与计数升级说明

升级时初始化数据库会为 `person_crops` 增加可空的 `person_id_source` 列，不删除旧数据。
人工标注与人工撤销优先于自动人脸归属；来源不明的已有非空身份保持原值，不猜测来源。
冲突的人脸事件保留为独立证据，不替换人工身份。回退到旧程序会失去这层保护。

越线 track ID 只是当前视频或流会话内的位置匹配编号，不是跨摄像头身份。
默认连续 2 个采样帧未匹配或 6 秒未出现后失效，可分别用
`LINE_CROSSING_TRACK_MAX_MISSED_FRAMES` 和 `LINE_CROSSING_TRACK_IDLE_SECONDS` 调整。

### 上传安全与处理重试

图片上传支持 JPEG、PNG、WebP、BMP、GIF；必须能实际解码，不能只靠扩展名或 MIME 类型。
服务按 EXIF 方向校正后存为去除元数据的 RGB PNG，动图只取第一帧。
默认单张图片及其规范化结果各不超过 20 MiB、解码像素不超过 2500 万、单个视频不超过
128 MiB。可用 `UPLOAD_IMAGE_MAX_BYTES`、`UPLOAD_IMAGE_MAX_PIXELS`、
`UPLOAD_VIDEO_MAX_BYTES` 调整。非法内容返回 400、不支持的格式返回 415、超限返回 413。
请求体在 multipart 暂存前也限制总字节数，分块上传同样生效；额外允许 64 KiB 封装开销，
非视频上传请求另预留 base64 膨胀空间。这不替代认证以及网关的限流、并发控制。

`/data` 仅提供支持的图片、视频扩展名，并附带 `nosniff` 与限制性 sandbox CSP。
旧版遗留的 HTML、SVG 和其他非媒体文件现在返回 404，但不会自动删除。

数据库初始化新增可空的 `images.processed_at`。同一图片重复或并发处理、以及无检测结果的
图片重试，都复用已完成结果，不重复生成裁剪或索引任务。已有裁剪的旧图片同样复用，
保留人工身份。提交前失败会回滚完成标记并清理本次新增文件，允许重试。
不自动清理历史重复记录；更换模型后重新检测需要独立、明确的数据重处理流程，
不能再用重复调用 `/process` 实现。

按姓名搜索不再用历史识别事件覆盖当前身份或人工撤销；结构化属性检索按稳定分页扫描
过滤后的历史记录，不再静默只查最近 500 条。

## 模型服务

所有大型模型文件都是运行时资源，应在服务启动前有计划地下载。不要在请求处理程序中下载
模型。

- InsightFace 模型包应放在已配置的 `FACE_INSIGHTFACE_ROOT` 目录下。
- 通过对应的 `.env` 设置选择视觉嵌入与重排序提供方。
- 本仓库不存储 SapiensID 检查点；请参阅
  [deploy/agx/reid_service/README.md](deploy/agx/reid_service/README.md)。
- 仓库内置的 SapiensID 子集中包含的轻量 DFA 对齐器资源，按其上游非商业许可证纳入
  版本管理。

当模型、维度、预处理版本或逻辑命名空间发生变化时，请使用彼此独立的向量集合。

## API 示例

上传图像：

```bash
curl --fail -X POST http://127.0.0.1:8000/api/images/upload \
  -F 'file=@/path/to/image.jpg'
```

使用占位 URL 注册视频流：

```bash
curl --fail -X POST http://127.0.0.1:8000/api/streams \
  -H 'content-type: application/json' \
  -d '{
    "name": "entrance-camera",
    "stream_url": "rtsp://camera.example.test/stream1",
    "protocol": "rtsp",
    "frame_interval_seconds": 2
  }'
```

启动已注册的视频流：

```bash
curl --fail -X POST http://127.0.0.1:8000/api/streams/{stream_id}/start
```

搜索人员裁剪图：

```bash
curl --fail -X POST http://127.0.0.1:8000/api/search/person-crops \
  -H 'content-type: application/json' \
  -d '{"query":"red jacket and backpack","top_k":20,"filters":{}}'
```

嵌入视频流 URL 的凭据会与视频流记录一同存储。请使用专用摄像头账号、限制数据库访问，
并避免在 Shell 历史记录或日志中写入真实凭据。

## 开发

后端检查：

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
```

前端检查：

```bash
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

API 契约发生变化时，请启动后端，然后重新生成并检查前端 Schema：

```bash
npm --prefix frontend run gen:api
npm --prefix frontend run check:api
```

## 仓库结构

```text
app/                   FastAPI 路由、服务、模型、Schema 和设置
frontend/              Vue 3 控制台
tests/                 后端测试
deploy/milvus/         本地 Milvus Compose 技术栈
deploy/systemd/        Linux 服务模板
deploy/agx/            可选的 Jetson/AGX 与模型服务辅助程序
deploy/rtx5090/        RTX 5090 环境、部署与验证辅助程序
docs/                  架构、API、校准与部署说明
scripts/               维护、导入、模型与诊断工具
```

更多参考资料：

- [视觉模型 API](docs/visual-ai-apis.md)
- [跨摄像头 ReID 设计](docs/cross-camera-reid.md)
- [ReID 操作演示与校准](docs/reid-walkthrough-calibration.md)
- [多模态检索说明](docs/multimodal-retrieval/README.md)
- [实现路线图](docs/implementation-roadmap.md)

## 许可证与第三方代码

除另有说明的文件外，SightIndex 原创代码采用 [Apache License 2.0](LICENSE)。
详细适用范围见 [LICENSE_SCOPE.md](LICENSE_SCOPE.md)。

仓库内的 SapiensID 推理子集单独采用 CC BY-NC 4.0 许可证。在使用或再分发它之前，请阅读
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 以及该源码旁保留的许可证。模型权重可能受
其他附加条款约束。
