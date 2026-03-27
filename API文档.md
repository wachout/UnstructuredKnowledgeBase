# 非结构化知识库服务 API 文档

## 概述

本文档描述非结构化知识库服务的 REST API 接口，提供知识库管理、文档处理和智能检索功能。

**基础 URL**: `http://localhost:5000`

**响应格式**: 所有接口返回 JSON 格式数据

```json
{
  "code": 200,
  "message": "success",
  "data": {}
}
```

---

## 通用接口

### 健康检查

检测服务运行状态。

- **URL**: `/health`
- **Method**: `GET`
- **Auth required**: No

#### 成功响应

```json
{
  "status": "ok",
  "message": "Service is running"
}
```

---

## 知识库管理 API

基础路径: `/api/kb`

### 1. 创建知识库

创建一个新的知识库。

- **URL**: `/api/kb/create`
- **Method**: `POST`
- **Content-Type**: `application/json`

#### 请求参数

| 参数名 | 类型 | 必填 | 描述 |
|--------|------|------|------|
| name | string | 是 | 知识库名称 |
| description | string | 否 | 知识库描述 |

#### 请求示例

```json
{
  "name": "产品文档库",
  "description": "存储所有产品相关文档"
}
```

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "kb_id": "kb_abc123",
    "name": "产品文档库",
    "description": "存储所有产品相关文档",
    "created_at": "2024-01-15T10:30:00"
  }
}
```

#### 错误响应

```json
{
  "code": 400,
  "message": "知识库名称不能为空",
  "data": null
}
```

---

### 2. 列出所有知识库

获取所有知识库的列表。

- **URL**: `/api/kb/list`
- **Method**: `GET`

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": [
    {
      "kb_id": "kb_abc123",
      "name": "产品文档库",
      "description": "存储所有产品相关文档",
      "created_at": "2024-01-15T10:30:00",
      "doc_count": 15
    }
  ]
}
```

---

### 3. 获取知识库详情

获取指定知识库的详细信息。

- **URL**: `/api/kb/{kb_id}`
- **Method**: `GET`

#### 路径参数

| 参数名 | 类型 | 描述 |
|--------|------|------|
| kb_id | string | 知识库 ID |

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "kb_id": "kb_abc123",
    "name": "产品文档库",
    "description": "存储所有产品相关文档",
    "created_at": "2024-01-15T10:30:00",
    "doc_count": 15,
    "chunk_count": 128
  }
}
```

#### 错误响应

```json
{
  "code": 404,
  "message": "知识库不存在",
  "data": null
}
```

---

### 4. 删除知识库

删除指定的知识库及其所有文档。

- **URL**: `/api/kb/{kb_id}`
- **Method**: `DELETE`

#### 路径参数

| 参数名 | 类型 | 描述 |
|--------|------|------|
| kb_id | string | 知识库 ID |

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "message": "删除成功"
  }
}
```

---

## 文档处理 API

基础路径: `/api/document`

### 1. 上传文件

上传文件到指定知识库进行处理。

- **URL**: `/api/document/upload`
- **Method**: `POST`
- **Content-Type**: `multipart/form-data`

#### 请求参数

| 参数名 | 类型 | 必填 | 描述 |
|--------|------|------|------|
| kb_id | string | 是 | 知识库 ID |
| file | file | 是 | 上传的文件 |

---

### 2. 添加文本

直接添加文本内容到知识库，无需上传文件。

- **URL**: `/api/document/add_text`
- **Method**: `POST`
- **Content-Type**: `application/json`

#### 请求参数

| 参数名 | 类型 | 必填 | 描述 |
|--------|------|------|------|
| kb_id | string | 是 | 知识库 ID |
| text | string | 是 | 文本内容 |
| title | string | 否 | 文本标题/来源名称，默认 "text_input" |

#### 请求示例

```json
{
  "kb_id": "kb_abc123",
  "text": "这是一个测试文本内容...",
  "title": "用户输入文本"
}
```

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "doc_id": "doc_xyz789",
    "title": "用户输入文本",
    "status": "completed",
    "chunks_count": 5,
    "es_indexed": 5,
    "milvus_indexed": 5
  }
}
```

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "doc_id": "doc_xyz789",
    "filename": "产品手册.pdf",
    "status": "completed",
    "chunks_count": 25,
    "es_indexed": 25,
    "milvus_indexed": 25
  }
}
```

#### 错误响应

```json
{
  "code": 404,
  "message": "知识库不存在: kb_abc123",
  "data": null
}
```

---

### 3. URL 导入

从 URL 下载文件并导入到知识库。

- **URL**: `/api/document/fetch_url`
- **Method**: `POST`
- **Content-Type**: `application/json`

#### 请求参数

| 参数名 | 类型 | 必填 | 描述 |
|--------|------|------|------|
| kb_id | string | 是 | 知识库 ID |
| url | string | 是 | 文件 URL 地址 |

#### 请求示例

```json
{
  "kb_id": "kb_abc123",
  "url": "https://example.com/document.pdf"
}
```

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "doc_id": "doc_xyz789",
    "filename": "document.pdf",
    "status": "completed",
    "url": "https://example.com/document.pdf",
    "chunks_count": 25,
    "es_indexed": 25,
    "milvus_indexed": 25
  }
}
```

---

### 4. 列出知识库文档

获取指定知识库下的所有文档列表。

- **URL**: `/api/document/list/{kb_id}`
- **Method**: `GET`

#### 路径参数

| 参数名 | 类型 | 描述 |
|--------|------|------|
| kb_id | string | 知识库 ID |

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": [
    {
      "doc_id": "doc_xyz789",
      "filename": "产品手册.pdf",
      "status": "completed",
      "created_at": "2024-01-15T10:30:00",
      "updated_at": "2024-01-15T10:35:00"
    }
  ]
}
```

---

### 5. 删除文档

删除知识库中的指定文档。

- **URL**: `/api/document/{doc_id}`
- **Method**: `DELETE`
- **Content-Type**: `application/json`

#### 路径参数

| 参数名 | 类型 | 描述 |
|--------|------|------|
| doc_id | string | 文档 ID |

#### 请求体参数

| 参数名 | 类型 | 必填 | 描述 |
|--------|------|------|------|
| kb_id | string | 是 | 知识库 ID |

#### 请求示例

```json
{
  "kb_id": "kb_abc123"
}
```

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "doc_id": "doc_xyz789",
    "es_deleted": 25,
    "message": "文档已删除"
  }
}
```

---

## 检索查询 API

基础路径: `/api/search`

### 1. AgenticRAG 智能检索

使用 AgenticRAG 进行智能问答检索，支持流式和非流式两种模式。

- **URL**: `/api/search/query`
- **Method**: `POST`
- **Content-Type**: `application/json`

#### 请求参数

| 参数名 | 类型 | 必填 | 描述 |
|--------|------|------|------|
| kb_id | string | 是 | 知识库 ID |
| question | string | 是 | 用户问题 |
| stream | boolean | 否 | 是否流式返回，默认 `false` |

#### 请求示例

```json
{
  "kb_id": "kb_abc123",
  "question": "产品的核心功能有哪些？",
  "stream": false
}
```

#### 非流式成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "answer": "根据文档内容，产品的核心功能包括...",
    "sources": ["产品手册.pdf", "功能介绍.docx"],
    "artifacts": {
      "search_results": [...],
      "reasoning_steps": [...]
    },
    "intent": {
      "type": "information_seeking",
      "confidence": 0.95
    },
    "evaluation": {
      "sufficiency": 0.9,
      "relevance": 0.92
    },
    "iterations": 2
  }
}
```

#### 流式响应 (SSE)

当 `stream: true` 时，返回 `text/event-stream` 格式：

```
data: {"type": "intent", "data": {"type": "information_seeking", "confidence": 0.95}}

data: {"type": "search", "data": {"results": [...]}}

data: {"type": "evaluation", "data": {"sufficiency": 0.9}}

data: {"type": "token", "data": "根据"}

data: {"type": "token", "data": "文档"}

data: {"type": "done", "data": {"iterations": 2}}
```

**SSE 事件类型说明**:

| 类型 | 描述 |
|------|------|
| intent | 意图识别结果 |
| search | 检索结果 |
| evaluation | 评估结果 |
| token | 生成的文本片段（流式输出） |
| done | 完成信号 |
| error | 错误信息 |

---

### 2. 简单检索

执行简单的向量、全文或图检索。

- **URL**: `/api/search/simple`
- **Method**: `POST`
- **Content-Type**: `application/json`

#### 请求参数

| 参数名 | 类型 | 必填 | 描述 |
|--------|------|------|------|
| kb_id | string | 是 | 知识库 ID |
| query | string | 是 | 查询文本 |
| search_type | string | 否 | 检索类型：`vector`/`fulltext`/`graph`，默认 `vector` |
| top_k | integer | 否 | 返回结果数量，默认 `5`，范围 1-100 |

#### 请求示例

```json
{
  "kb_id": "kb_abc123",
  "query": "产品功能介绍",
  "search_type": "vector",
  "top_k": 10
}
```

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "results": [
      {
        "content": "产品具有以下核心功能...",
        "score": 0.89,
        "source": "产品手册.pdf",
        "chunk_id": "chunk_001"
      }
    ],
    "search_type": "vector"
  }
}
```

---

### 3. 查询并返回完整检索结果

执行智能检索并返回完整的检索中间结果，适用于调试和分析场景。

- **URL**: `/api/search/query_with_results`
- **Method**: `POST`
- **Content-Type**: `application/json`

#### 请求参数

| 参数名 | 类型 | 必填 | 描述 |
|--------|------|------|------|
| kb_id | string | 是 | 知识库 ID |
| question | string | 是 | 用户问题 |

#### 请求示例

```json
{
  "kb_id": "kb_abc123",
  "question": "产品的核心功能有哪些？"
}
```

#### 成功响应

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "answer": "根据文档内容，产品的核心功能包括...",
    "retrieved_results": {
      "vector_results": [...],
      "fulltext_results": [...],
      "graph_results": [...]
    },
    "fused_results": [...],
    "intent": {
      "type": "information_seeking",
      "confidence": 0.95
    },
    "evaluation": {
      "sufficiency": 0.9,
      "relevance": 0.92
    },
    "artifacts": {
      "search_results": [...],
      "reasoning_steps": [...]
    },
    "search_strategies": ["vector_search", "fulltext_search"],
    "expansion_count": 2,
    "total_chunks_found": 15
  }
}
```

---

## 错误码说明

| 状态码 | 说明 |
|--------|------|
| 200 | 请求成功 |
| 400 | 请求参数错误 |
| 404 | 资源不存在 |
| 500 | 服务器内部错误 |

---

## 支持的文件格式

文档处理 API 支持以下文件格式：

- PDF (`.pdf`)
- Word (`.doc`, `.docx`)
- Excel (`.xls`, `.xlsx`)
- PowerPoint (`.ppt`, `.pptx`)
- 文本文件 (`.txt`, `.md`)
- 图片文件 (`.jpg`, `.jpeg`, `.png`) - 需要 OCR 支持
