# 三机位排序验收与合成负载记录

本工具离线读取 `scripts/replay_reid_queries.py` 保存的真实 API 报告和人工真值，不读取媒体或数据库，不调用模型、不联网、不修改线上阈值。没有现场真值时只能验证工具功能，不产生真人准确率结论。

## 人工清单

每个到访分配固定 `visit_id`。同一次到访在三个机位的抓拍可共用一个到访号；同一到访的全部图片必须属于同一 `split`（`train` 或 `test`）。先固定划分，再调参数，不要查看测试结果后挑选查询图。当前工具强制到访隔离，不自动证明人员隔离；需要人员隔离时应由数据负责人额外核对。记录真实核对人及采集条件的私密伴随表，汇总输出不包含姓名。

清单至少覆盖三个实际机位。下面仅展示文件结构，`a1`、`b1` 等须换成真实 crop UUID，`C` 无目标也必须由人工核对目标机位完整图库后才填 `absence_reviewed=true`：

```json
{
  "schema_version": 1,
  "truth_kind": "manual",
  "crops": [
    {"crop_id": "a1", "camera_id": "A", "visit_id": "visit-001", "split": "test"},
    {"crop_id": "b1", "camera_id": "B", "visit_id": "visit-001", "split": "test"},
    {"crop_id": "b-negative", "camera_id": "B", "visit_id": "visit-002", "split": "test"},
    {"crop_id": "c-negative", "camera_id": "C", "visit_id": "visit-003", "split": "test"}
  ],
  "queries": [{
    "query_crop_id": "a1",
    "reviewed_by": "reviewer-01",
    "targets": [
      {"camera_id": "B", "present": true, "positive_crop_ids": ["b1"], "negative_crop_ids": ["b-negative"]},
      {"camera_id": "C", "present": false, "absence_reviewed": true, "negative_crop_ids": ["c-negative"]}
    ]
  }]
}
```

`truth_kind=manual` 仅用于真实人工核对的样本；合成样本使用 `synthetic`，报告会明确 `accuracy_evaluated=false`。未声明真值来源时仍可计算排序指标，但不会宣称完成准确率评估。每条查询可填 `reviewed_by` 核对人编号；报告只保留核对人数和缺失归属的查询数量。

扩充所有机位对的双向查询，以及侧面、背面、遮挡、相近穿着和无目标样本。清单中同时列出人工核对的正负候选；只列正例无法可靠计算失配。未知候选保持未核对，不自动变成负样本。真实采集和人工标注尚未完成时，请把这项现场验收记为未完成。

## 保存检索结果并离线汇总

在已有应用运行的主机保存 replay 输出，保留当时的配置、模型和索引版本。不同配置、冷启动、预热、三路并发、索引写入中的实验使用不同 `--label`。此步骤请求真实检索 API，可能预热应用缓存，不提交人工身份反馈：

```sh
.venv/bin/python scripts/replay_reid_queries.py --crop-id 实际UUID --label fixed-model-warm > data/reports/replay-warm.json
.venv/bin/python scripts/evaluate_reid_rankings.py \
  --labels data/reports/ranking-labels.json \
  --replay data/reports/replay-warm.json \
  --output data/reports/ranking-summary.json
```

可重复传 `--replay` 汇总多次实验。默认评估 `similar`，`--endpoint links` 可单独评估按机位线索接口。必须注意：若 API 只返回每机位一个候选，R@10 无法衡量完整前十排序，应使用 `similar` 并确保实际返回范围足够大。输出文件必须不存在，按 `0600` 权限创建，不覆盖旧报告；输入和输出仍应放私密目录。

报告按实验标签、train/test、源机位和目标机位统计独立查询数、正例和无目标数、R@1/R@10、首位已知负例失配、未核对首位、无目标返回候选数、可靠误关联数、查询 P50/P95。独立查询单位是“同实验／同划分／源到访／目标机位”；同一次到访重复抓拍只取报告顺序中首次响应作排序评估，不采用多次中最好结果。所有重复请求仍进入耗时统计并单独计数。未执行的标注查询在 `annotation_coverage` 中列数量，不混入已测分母；HTTP 故障单独计数，不视为无目标时的正确弃权。

默认只有 API `evidence_level=reliable` 计入“可靠误关联”；缺证据的返回候选记未知。若要用固定分数门槛对照，可显式传 `--association-min-score`，优先使用融合分数，否则使用人体分数。该参数仅影响离线统计，不改生产配置，也不等价于人工确认身份。

首次可搜延迟不能从查询耗时或队列数量推算。采集到对应事件时，可在 replay JSON 中附加：

```json
{"readiness": [{"camera_id": "B", "received_at": "2026-12-02T09:00:00+08:00", "first_searchable_at": "2026-12-02T09:00:03+08:00"}]}
```

两个时刻必须带时区偏移；缺字段记未知、负时延或无时区记无效。原始 replay 没有这些事件，报告默认明确显示未知。

## 三路合成负载

以下运行隔离 SQLite、合成捕获和模拟检测，不访问真实设备。一路阻塞、一路正常、一路读帧失败，实际记录各流取帧、检测、入库阶段的耗时与故障：

```sh
SIGHTINDEX_SYNTHETIC_LOAD_OUTPUT=/tmp/sightindex-three-streams.json \
  .venv/bin/python -m pytest -q tests/test_three_stream_pipeline.py
.venv/bin/python scripts/evaluate_reid_rankings.py \
  --labels data/reports/ranking-labels.json --replay data/reports/replay-warm.json \
  --load-log /tmp/sightindex-three-streams.json \
  --output data/reports/ranking-with-load.json
```

合成日志必须显式标记 `synthetic=true`。日志和报告都禁止覆盖已有文件；重复运行时换新路径。当前每路只有一次取帧的故障隔离实验，单样本 P95 只是这个样本的数值，不能代表持续吞吐或真实三路模型推理能力。真实硬件多路负载、冷启动和索引写入竞争仍需部署现场单独测量；没有记录的编码、向量检索、融合和取图阶段不得自行补数。
