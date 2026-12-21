# 配置文字搜图

这个功能用一句话在已建索引的人物裁剪里找候选。比如输入“穿深色上衣的人”，结果按图文相似度排序。人脸库和 ReID 使用各自的模型与接口。

## 用 CLIP 跑通中文查询

先安装 `requirements.visual.txt` 里的依赖，准备图像模型和多语言文本模型。下面是 5090 验证时使用的配置；如果模型存放位置不同，替换图像模型路径。离线部署时，把两个模型都提前下载，并填写对应的本地目录。

```dotenv
VISUAL_EMBEDDING_PROVIDER=sentence_transformers
VISUAL_EMBEDDING_MODEL=/data/SightIndex/data/models/clip-ViT-B-32
VISUAL_EMBEDDING_TEXT_MODEL=sentence-transformers/clip-ViT-B-32-multilingual-v1
VISUAL_EMBEDDING_DIM=512
VISUAL_EMBEDDING_DEVICE=cpu
MILVUS_METRIC_TYPE=COSINE
MILVUS_VISUAL_COLLECTION_PREFIX=sightindex_clip_vit_b32_v1
SEMANTIC_SEARCH_ENABLED=true
SEMANTIC_SEARCH_MIN_SCORE=0.15
VECTOR_INDEX_ON_INGEST=false
```

图像塔和文本塔必须输出到同一个向量空间，仅维度相同还不够。上面的两塔都是 512 维。设备可用 `cpu`、`cuda` 或 `cuda:0`，后两种需要安装支持 CUDA 的 PyTorch。CLIP 也可用 provider 名 `clip`。其他可选 provider 有 `qwen3_vl`、`qwen3_vl_http` 和 `dashscope_multimodal`，更换时按对应模型设置维度和连接参数。

换模型、文本塔、维度、模型指令或图片预处理时，给 `MILVUS_VISUAL_COLLECTION_PREFIX` 换一个新值，再重新建索引，避免混用旧向量。示例里的 0.15 是验证用阈值，不代表识别准确率。

## 建索引后再看搜索结果

1. 启动服务后，调用 `GET /api/search/semantic/status`，确认 `enabled` 和 `configured`，再比较 `indexed_crops` 和 `total_crops`。
2. 如果还没有索引，先小范围运行 `POST /api/search/index/rebuild?target=person_crop&limit=10`。这个接口处理最近的记录；重复调用相同的 limit 不会向后翻页。操作前先看[索引接口说明](api-core-functions.zh-CN.md#35-上传后的索引步骤由业务后端运维调用)。
3. 在搜索页选“视觉语义候选（需核验）”，输入与已索引样本相符的描述。也可以直接调用 `POST /api/search/semantic/person-crops`，请求体例如 `{"query":"穿深色上衣的人","top_k":10,"filters":{}}`。

`SEMANTIC_SEARCH_ENABLED=true` 只打开查询。示例中 `VECTOR_INDEX_ON_INGEST=false`，新裁剪不会自动进入视觉索引；如果开启，它也只处理后续入库，历史数据仍需补建。
