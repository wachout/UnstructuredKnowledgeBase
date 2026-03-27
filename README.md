# 非结构化知识库服务

基于 Agentic RAG 架构的智能知识库管理系统，支持多格式文档处理、多模态存储和智能检索。

## 功能特性

- **知识库管理**: 创建、列表、详情查看、删除知识库
- **文档处理**: 支持 PDF、Word、Excel、PowerPoint、图片等多种格式的文档上传和解析
- **多模态存储**: 集成 Elasticsearch（全文检索）、Milvus（向量存储）、Neo4j（知识图谱）、Redis（缓存）
- **智能检索**: 基于 AgenticRAG 的自适应多智能体检索系统，支持意图识别、多策略搜索和结果评估
- **流式响应**: 支持 SSE 流式输出，提升用户体验

## 技术栈

- **后端框架**: Flask 3.0+
- **文档解析**: unstructured + 外部文件转换服务
- **向量嵌入**: OpenAI API / 自定义 Embedding 服务
- **大语言模型**: Qwen / OpenAI 兼容接口
- **数据存储**:
  - Elasticsearch 8.0+ (全文检索)
  - Milvus 2.4+ (向量数据库)
  - Neo4j 5.0+ (图数据库)
  - Redis 5.0+ (缓存)

## 快速开始

### 1. 安装依赖

```bash
cd src
pip install -r requirements.txt
```

### 2. 配置环境变量

复制示例配置文件：

```bash
cp .example.env .env
```

编辑 `.env` 文件，配置以下关键参数：

```bash
# Flask 服务
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
FLASK_DEBUG=True

# 向量模型配置
EMBEDDING_API_KEY=your_api_key
EMBEDDING_BASE_URL=https://api.example.com
EMBEDDING_MODEL_ID=your_model_id
EMBEDDING_MODEL_NAME=your_model_name

# 大语言模型配置
QWEN_API_KEY=your_api_key
QWEN_BASE_URL=https://api.example.com
QWEN_MODEL_ID=your_model_id
QWEN_MODEL_NAME=your_model_name

# 存储服务配置（按需启用）
ELASTICSEARCH_URL=https://localhost:9200
ELASTICSEARCH_NAME=elastic
ELASTICSEARCH_PASSWORD=your_password

MILVUS_URL=localhost
MILVUS_PORT=19530
MILVUS_FLAG=False

NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_FLAG=False

REDIS_URL=https://localhost:6479
```

### 3. 启动服务

```bash
python app_unstructure.py
```

服务将在 `http://localhost:5000` 启动。

## API 接口

### 健康检查

```bash
GET /health
```

### 知识库管理

| 接口 | 方法 | 描述 |
|------|------|------|
| `/api/kb/create` | POST | 创建知识库 |
| `/api/kb/list` | GET | 列出所有知识库 |
| `/api/kb/{kb_id}` | GET | 获取知识库详情 |
| `/api/kb/{kb_id}` | DELETE | 删除知识库 |

### 文档处理

| 接口 | 方法 | 描述 |
|------|------|------|
| `/api/document/upload` | POST | 上传文件 |
| `/api/document/add_text` | POST | 添加文本内容 |
| `/api/document/fetch_url` | POST | 从 URL 导入 |
| `/api/document/list/{kb_id}` | GET | 列出知识库文档 |
| `/api/document/{doc_id}` | DELETE | 删除文档 |

### 检索查询

| 接口 | 方法 | 描述 |
|------|------|------|
| `/api/search/query` | POST | AgenticRAG 智能检索 |
| `/api/search/simple` | POST | 简单检索 |
| `/api/search/query_with_results` | POST | 带完整结果的检索 |

详细 API 文档请参考 [API文档.md](./API文档.md)

## 使用示例

### 创建知识库

```bash
curl -X POST http://localhost:5000/api/kb/create \
  -H "Content-Type: application/json" \
  -d '{
    "name": "产品文档库",
    "description": "存储所有产品相关文档"
  }'
```

### 上传文档

```bash
curl -X POST http://localhost:5000/api/document/upload \
  -F "kb_id=kb_abc123" \
  -F "file=@/path/to/document.pdf"
```

### 智能检索

```bash
curl -X POST http://localhost:5000/api/search/query \
  -H "Content-Type: application/json" \
  -d '{
    "kb_id": "kb_abc123",
    "question": "产品的核心功能有哪些？",
    "stream": false
  }'
```

## 项目结构

```
.
├── src/
│   ├── api/              # API 路由层
│   │   ├── knowledge_base_api.py
│   │   ├── document_api.py
│   │   └── search_api.py
│   ├── core/             # 核心业务逻辑
│   │   ├── kb_manager.py
│   │   ├── document_processor.py
│   │   └── file_handler.py
│   ├── storage/          # 存储适配层
│   │   ├── es_store.py
│   │   ├── milvus_store.py
│   │   ├── neo4j_store.py
│   │   └── redis_store.py
│   ├── llm/              # LLM 客户端
│   │   ├── embedding.py
│   │   ├── chat.py
│   │   └── multimodal.py
│   ├── rag/              # RAG 引擎
│   │   ├── agentic_rag.py
│   │   ├── lightrag_engine.py
│   │   └── retrieval_tools.py
│   ├── utils/            # 工具模块
│   ├── app_unstructure.py
│   ├── config.py
│   └── requirements.txt
└── API文档.md
```

## 支持的文件格式

- PDF (`.pdf`)
- Word (`.doc`, `.docx`)
- Excel (`.xls`, `.xlsx`)
- PowerPoint (`.ppt`, `.pptx`)
- 文本文件 (`.txt`, `.md`)
- 图片文件 (`.jpg`, `.jpeg`, `.png`)

## 许可证

MIT License
