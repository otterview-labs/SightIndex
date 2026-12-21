# 边缘事件、证据与设备模型配置

协议支持对象记录、可选向量、裁剪图/整帧/MP4 分别补传。默认不开放边缘读写。沿用全站 Basic Auth；没有全站认证时必须配置 `SIGHTINDEX_EDGE_WRITE_TOKEN`，客户端发送 `Authorization: Bearer ...`。未配置返回 503，凭据错误返回 401。证据存于 `DATA_DIR` 同级的 `<data目录名>-edge-private`，通过同样认证的 API 读取，不挂到公开 `/data/`。

设置 `SIGHTINDEX_EDGE_DEVICE_CONFIG=/绝对路径/devices.json`，参考覆盖 5090、RK3588、RK3576 的 [禁用设备配置模板](../deploy/edge/devices.example.json)。每台设备声明机位、硬件、后端、实际模型 SHA256、模型版本、输入尺寸、预处理版本、维度和验证状态；逐机位启用。模板的全零 SHA 不是有效模型。RKNN 转换模型、算子/量化兼容性和 RK 真机测试均尚未提供。5090 和 RK 的框坐标、向量近邻、内存和耗时必须用相同输入各自验证。

`POST /api/edge/events` 示例：

```json
{
  "space_id": "site-a-mobileclip-v1",
  "device_id": "rtx5090-camera-01",
  "event_id": "boot-session-uuid:track-12:sample-2",
  "camera_id": "replace-with-camera-uuid",
  "captured_at": "2026-12-02T09:00:00+08:00",
  "object_type": "person",
  "model_version": "clip-fx16-actual-checkpoint-v1",
  "preprocessing_version": "t04-rgb-uint8-nhwc-fit-bicubic-224-v1",
  "bbox": [120, 30, 80, 190],
  "attributes": {"note": "bbox为原始帧x/y/width/height；vector可选，实际维度须匹配设备声明"}
}
```

稳定键为 `(space_id, device_id, event_id)`。同一键、同一内容重传返回相同服务器 UUID；内容改变返回 409，不覆盖证据。抓拍时间保留在对象内，迟到事件不按收到时间冒充发生时间；服务端另记收到时间。设备机位、模型和输入版本不匹配返回 409。向量含非有限数或零范数会被拒绝。

收到 UUID 后，`PUT /api/edge/events/{uuid}/evidence/{crop|frame|video}` 上传原始文件字节，带 `Content-Type` 和 `X-Content-SHA256`。缺图对象仍能入库，并明确返回 `missing_evidence`。相同文件重复上传幂等；同类证据内容改变返回 409。大小沿用现有上传上限，图片验证解码和像素数，视频检查 MP4 容器签名（不转码、不声明完整解码验收）。读取使用响应中的认证 URL。

`POST /api/edge/search` 按 `space_id/model_version/preprocessing_version/object_type` 精确空间查余弦近邻，并支持机位与时间。查询向量维度须与空间相同。模型 SHA、输入尺寸或推理后端发生混用时明确拒绝查询；不同模型版本不得共用版本名。该表独立于线上 ReID/人脸库，不会把未经同输入近邻对照的 RK 向量自动写入人员身份库。

本地持久补传工具（从仓库根目录执行）：

```bash
python -m scripts.edge_upload --spool /本地持久盘/edge-outbox enqueue --event event.json --crop crop.jpg --frame frame.jpg --video segment.mp4
export SIGHTINDEX_EDGE_AUTHORIZATION='Bearer 已配置的令牌'
# 全站Basic部署改为 Basic <base64用户名:密码>；凭据来自环境，不放命令参数。
python -m scripts.edge_upload --spool /本地持久盘/edge-outbox drain --server https://你的服务地址
python -m scripts.edge_upload --spool /本地持久盘/edge-outbox status
```

补传使用 SQLite FULL 同步写入 outbox，先复制证据；消费进程加文件锁。网络错误、408/429/5xx 以指数退避保留任务；其他 4xx 标记 blocked，修正部署后用 `retry <key>` 显式恢复。元数据和所有证据收到成功响应后才删除任务，HTTP 响应丢失会安全重发。`drain` 只执行一轮，由已有边缘进程周期调用；不创建自动化或后台常驻服务。成功的证据副本保留于本地 spool，清理策略由部署方的保留制度决定。

本地合成回归覆盖：重复/迟到/缺图、响应丢失后重传、重启保留、SHA冲突、认证默认关闭、版本不匹配和空间隔离。尚未进行 RK/5090 设备实测、实际录像完整解码、长期断网积压和真实光照/遮挡召回率验收。
