# 单镜出现、录像定位和每路健康

实时流的每次解码连接创建独立会话。人员框通过一对一运动预测匹配形成单镜出现，短时遮挡可续接，超时、离场再来和重连均生成新的出现。这个编号不代表人员身份，不复用采样回滚编号，也不覆盖人工姓名。完全重叠、突然变向等仍可能断轨或误并，需实测核验。

观察表使用显示尺寸的预览图和懒加载，预览读取失败时尝试原图；仍失败时保留结果并显示图片故障，页面显示本次查询到首图完成加载的耗时。

观察表默认按一次出现展示，显示首次至末次被检测时间，可展开保留的抓拍。首次抓拍永久单独保留，画质改善可以更新最佳封面，最多保留配置的三张样本；末次被检测时间可能晚于末次保留抓拍。旧数据保持逐张展示，不根据文件名或采样编号反推轨迹。

`GET /api/search/observations?group_by_track=true` 返回轨迹及成员编号；`GET /api/search/tracks/{track_id}/members` 返回可展开的抓拍。ReID 可通过 `TrackService.members_for_crop(crop_id, limit=3)` 复用成员。首次出现问答按独立出现计数，不受展示分页数量影响。摄像头没有提供源墙钟时，回答明确使用平台接收时间；解码器 PTS 只作为会话内偏移保存。

## 登记已有本地录像

无需录像平台，也可将已存在的 `/data/videos` 分段登记到清单。登记不会访问摄像头，不导入外部路径、不自动生成录像。调用 `POST /api/camera-recordings`，逐段提交：

```json
{
  "camera_id": "替换成实际摄像头UUID",
  "video_url": "/data/videos/camera1-0900.mp4",
  "start_at": "2026-12-02T09:00:00+08:00",
  "end_at": "2026-12-02T09:05:00+08:00",
  "time_basis": "received",
  "clock_offset_seconds": 0,
  "expires_at": "2027-01-02T00:00:00+08:00"
}
```

`time_basis` 必填：`received` 表示录制时间线已与平台接收时刻对齐，`source` 表示使用摄像头源时刻。仅有接收时刻的抓拍不能用于 `source` 分段，不会猜测时钟。校准偏移按“抓拍时刻 + clock_offset_seconds”匹配录像。起点包含、终点不包含；有重叠的分段优先选择起点更晚的一段。已登记的同机位、同文件、同起点重复提交会更新已有登记。

登记仅允许视频目录中的普通文件，拒绝软链接、远端网址及目录穿越。清单中的时间范围应由录像方提供，登记不会探测文件时长或转码；文件须采用浏览器支持的编码。已知缺口、保留期过期和录像文件消失会给出不同原因，不跳到附近片段。`GET /api/camera-recordings?camera_id=...` 查看登记，`DELETE /api/camera-recordings/{id}` 仅删除登记，保留录像文件。

观察、搜索和人员结果现有的“回放”按钮直接复用该清单定位，无需额外播放器。

## 每路采样与健康

`PATCH /api/streams/{id}/sampling` 可以单独调整 `frame_interval_seconds`（0.2–3600 秒）和 `reconnect_interval_seconds`（1–300 秒）。采样间隔在下一次刷新流配置后生效，重连间隔在下一次连接开始时刷新。

流列表返回 `pipeline_health`：最近取帧、检测、入库时间，三个阶段的最近耗时，以及故障阶段和原因。取帧心跳与模型处理时间分开；没有保存抓拍时，入库时间保持最近一次实际入库时间。数据已入库不意味着向量已经可搜索，建库队列状态须另查。

合成验收覆盖三条同时运行的流：一路阻塞取帧、一路正常取帧检测入库、一路读帧失败。正常流应独立完成，故障流不产生检测和入库成功记录。运行：

```sh
.venv/bin/python -m pytest -q tests/test_persistent_tracks.py tests/test_camera_recordings.py tests/test_three_stream_pipeline.py tests/test_stream_sampling_transactions.py tests/test_video_playback.py
npm --prefix frontend run typecheck
```

这些测试使用隔离 SQLite 和合成帧，不连接真实设备，也不代表现场轨迹准确率或多路吞吐验收。

## 可选运动门控与检测预算

默认关闭，继续按既有采样间隔逐帧检测。`PATCH /api/streams/{id}/budget` 可逐路修改：

```json
{
  "motion_enabled": true,
  "motion_threshold": 3,
  "full_frame_interval_seconds": 30,
  "detection_budget_ms_per_minute": 5000
}
```

运动门控只计算 160×90 灰度图与上次执行检测的参考画面的平均像素差，缓慢变化会累积触发；静态画面可跳过模型，但到期强制全帧检测，不能永久饿死静止人员。`detection_budget_ms_per_minute=0` 关闭计算预算；正值是每路过去60秒的检测耗时软预算。周期全帧兜底优先于预算，可能超出软预算。跳过帧不会冒充完成检测或延长已知末次出现时间，健康信息显示累计跳帧和最近原因。

开启门控会降低检测频率，短时出入、细小运动和过线可能漏检，需要按现场画面验收后再启用；门控不是过线计数准确率保证。运动计算不可用时回退全帧检测。关闭运动门控并把预算设为0即可恢复原检测行为。

## 源时刻的当前边界与接入点

当前 OpenCV 解码链路没有暴露 RTCP Sender Report 的帧墙钟，实际记录的是平台接收时间和可用的解码位置偏移。[OpenCV 官方视频 I/O 文档](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html) 将 `CAP_PROP_PTS` 定义为 FPS 时基中的展示时间，将 `CAP_PROP_STREAM_OPEN_TIME_USEC` 定义为开流时刻；将开流时刻直接加 PTS 不能证明原始帧的相机采集时刻。

设备确实提供源墙钟时，应由能暴露元数据的解码适配器读取 RTCP Sender Report 的 NTP/RTP 时间对并处理时间基、回绕和重连，或读取厂商给每帧的可信采集时间。映射依据见 [RFC 3550 §6.4.1](https://www.rfc-editor.org/rfc/rfc3550#section-6.4.1)。不能把没有绝对时钟的相对 NTP、零值或单独 RTP 时间戳转换成墙钟。

子进程帧消息预留 `source_at`（带偏移的 ISO 时间）和 `source_time_basis`（`rtcp_ntp` 或 `vendor_capture`）；`CaptureProcess` 会校验、逐帧清空缺失值，实时写入会同时保存源时刻与接收时刻。当前 OpenCV 实现明确发送源时刻为空，不会因为接口预留而声称已取得相机墙钟。数据库与页面的主时间段和问答仍按接收时间统计；源时刻另存用于录像对齐和后续校验。

流的抓拍、轨迹成员、计数事件和队列任务在首个数据库提交前一起完成。人脸识别随后补齐既有计数的证据，不重复创建过线记录。无法回收解码进程时暂停该路重连并保留故障，避免同一相机叠加多个失控解码进程。
