# 图片检索、原生人体框与向量清退

`SIGHTINDEX_T04_PILOT_DIR` 支持三种本地权重布局：`<目录>/models/clip-fx16.pt`、交付树的 `<目录>/analysis/T04-PyTorch模型/clip-fx16.pt`、直接指定含 `clip-fx16.pt` 的目录。其余 T04 权重从同一目录读取；不会自动下载或访问设备。当前交付权重实路为 `FocusAI-T04-models.z6icIK/analysis/T04-PyTorch模型`。MobileCLIP 为图片编码器，不提供文本编码。

配置图片权重后，新上传整帧和处理后的人体裁剪通过现有带租约的持久队列增量编码。图片和裁剪使用独立 target，SQL 向量按模型文件 SHA256 再分版本保存；切换权重不会覆盖旧版本。查询只取当前模型版本，并兼容原 `pilot/mobileclip-{image|person_crop}.npz` 的既有版本文件，增量结果覆盖同对象的旧向量。旧 NPZ 没有模型 SHA，部署方应只配对其原来生成时的权重；替换模型时应移走或重建该旧文件。不会把图片向量写入 ReID/人脸空间。

通用 `POST /api/search/by-image` 支持 image/person_crop、机位/时间、可选 source_crop_id，多人查询需明确选择人物。排除源图自匹配并按源图去重，数据库已删除和文件已缺失的候选不返回。未配置时保留 `200 {"items":[]}` 兼容响应，并设置 `X-Search-Available:false` / `X-Search-Notice:mobileclip_not_configured`；已启用推理发生技术错误仍返回 503。搜索页显示配置和索引覆盖，可上传图搜并有界补建最近未索引对象。问图支持场景、找人、分析和英数车牌；多人时返回可点击裁剪。

上下装、车色和配送品牌的类别顺序来自 T04 原配置 `va_pipeline_default_cfg.pb.txt`，不是推测标签。人物颜色保存标签、分数和来源，低于 0.6 返回 unknown，小框/比例不合规不强行分类。车辆 body type 来自检测标签，配送品牌不充当车辆类型。国内完整车牌 OCR 适配模型缺失，英数候选不能代表完整国内车牌。真实弱光、遮挡、相近颜色及逐字读牌率仍需标注集验收。

可配置国内 OCR 服务接入点：`SIGHTINDEX_DOMESTIC_PLATE_OCR_URL=http://本地或内网服务/recognize`、可选 `SIGHTINDEX_DOMESTIC_PLATE_OCR_TOKEN`、`SIGHTINDEX_DOMESTIC_PLATE_OCR_TIMEOUT_SECONDS`（默认 5，允许 0.1–30 秒）。对已定位车牌的原始裁剪发 JSON：`{"image_base64":"PNG的base64","region":"CN","input_kind":"located_plate_crop"}`，服务返回 `{"text":"粤B12345","confidence":0.97,"model_version":"实际模型版本"}`。不会重新检测。英数头结果保留 `text/text_kind=latin_alphanumeric`，国内整牌另存 `domestic_text/domestic_confidence/domestic_ocr`，并校验省份字、长度和置信度范围。未配置、超时、响应不完整/无效均有独立 status；国内服务可在英数头缺失时工作。搜索、问图和车辆持久观察共用这个解码入口。当前只验证了模拟适配服务，尚无真实国内 OCR 模型或逐字准确率验收。

`REID_CROP_MODE=stored` 保持原来的 SapiensID 集合名和指纹公式。可选 `native` 从原图和原始检测框导出无边距、无增强的 PNG，在单图/批量入库、人物查询、多图查询及补编码缺失向量时使用完全相同的像素准备路径；导出图在成功和异常后均删除。native 向量空间加入 `native-source-box-png-v1`，不能与 stored 混用。旧抓拍缺原图/有效框时跳过 native 编码，不悄悄代用增强裁剪；回退设为 stored 可重新使用旧集合，旧集合不被删除，索引覆盖以当前版本标记为准。

孤儿向量维护入口 `POST /api/search/t04/indexes/reconcile-orphans?limit=100&offset=0&collection=...` 仅在部署 Basic Auth 已启用时可用。不删除影像，只清除源数据库对象已消失的向量。SQL 扫描与外部扫描每次最多 500 条；响应提供集合清单、next_offset、外部错误和清退统计。Milvus 精确 UUID 删除后才删除 SQL 标记，失败保留持久清退任务、错误和指数退避；重试前检查源对象，恢复后取消清退。MobileCLIP 多版本 SQL 孤儿可直接删除。当前前缀下旧 stored/native ReID 集合也在扫描范围，禁止任意外部集合名或整集合删除。

SQL/外部清退是按页对账而非定时后台任务，操作者须逐集合推进 offset，完成后从 0 重复一轮以覆盖删除导致的位置移动。每个分页的 Milvus offset 上限为 16000；大集合可传 `uuid_prefix=0` 至 `f` 分片扫描，分片仍超出上限时继续按 UUID 前缀细分，避免漏掉 16000 之后的对象。已更名的旧 VL 前缀需恢复当时配置后清理。旧 NPZ 为只读兼容文件；查询侧会过滤已删对象，但文件内的旧向量不被改写。

本地验收包括队列到通用图搜、当前模型版本隔离及保留旧版本、旧 NPZ、多人选择、同次车辆检测、认证默认关闭、边缘响应丢失补传、原生裁剪一致与临时文件异常清理、外部清退失败保留 SQL 证据/恢复后成功。还用实际交付 MobileCLIP 与四个分类器在 CPU 上完成合成色块推理，MobileCLIP 输出有限的 512 维单位向量；这不构成真实场景准确率或 RK/5090 吞吐验收。
