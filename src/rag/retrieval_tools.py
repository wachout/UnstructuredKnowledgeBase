"""
检索工具定义

定义三个检索工具函数和对应的 OpenAI function calling schema
供 AgenticRAG 使用
"""

from typing import Dict, List

from llm.embedding import EmbeddingClient
from storage.es_store import get_es_store
from storage.milvus_store import get_milvus_store
from rag.lightrag_engine import get_lightrag_engine
from utils.logger import get_logger

logger = get_logger(__name__)


def vector_search(kb_id: str, query: str, top_k: int = 5) -> List[Dict]:
    """
    向量相似度检索
    优先使用 Milvus，当 Milvus 未启用时自动降级到 Elasticsearch 向量搜索
    
    Args:
        kb_id: 知识库 ID
        query: 查询文本
        top_k: 返回结果数量
        
    Returns:
        检索结果列表 [{chunk_id, content, score}]
    """
    try:
        # 1. 将 query 向量化
        embedding_client = EmbeddingClient()
        query_vector = embedding_client.embed(query)
        
        # 2. 检查 Milvus 是否启用
        milvus_store = get_milvus_store()
        
        if milvus_store.enabled:
            # 使用 Milvus 进行向量检索
            results = milvus_store.search(kb_id, query_vector, top_k)
            logger.debug(f"Vector search (Milvus) for kb={kb_id}, query='{query[:50]}...', got {len(results)} results")
        else:
            # Milvus 未启用，降级到 Elasticsearch 向量搜索
            logger.info(f"Milvus disabled, falling back to Elasticsearch vector search for kb={kb_id}")
            es_store = get_es_store()
            results = es_store.vector_search(kb_id, query_vector, top_k)
            logger.debug(f"Vector search (ES fallback) for kb={kb_id}, got {len(results)} results")
        
        return results
        
    except Exception as e:
        logger.error(f"Vector search failed: {e}")
        return []


def fulltext_search(kb_id: str, query: str, top_k: int = 5) -> List[Dict]:
    """
    ES BM25 全文检索
    
    Args:
        kb_id: 知识库 ID
        query: 查询文本
        top_k: 返回结果数量
        
    Returns:
        检索结果列表 [{chunk_id, content, score}]
    """
    try:
        es_store = get_es_store()
        results = es_store.search(kb_id, query, top_k)
        
        # 统一返回格式，只保留需要的字段
        formatted_results = []
        for r in results:
            formatted_results.append({
                "chunk_id": r.get("chunk_id"),
                "content": r.get("content"),
                "score": r.get("score")
            })
        
        logger.debug(f"Fulltext search for kb={kb_id}, query='{query[:50]}...', got {len(formatted_results)} results")
        return formatted_results
        
    except Exception as e:
        logger.error(f"Fulltext search failed: {e}")
        return []


def graph_search(kb_id: str, query: str, top_k: int = 5) -> Dict:
    """
    Neo4j 图谱关联检索
    
    Args:
        kb_id: 知识库 ID
        query: 查询文本
        top_k: 返回结果数量
        
    Returns:
        检索结果 {entities, relations, summary, related_chunks}
    """
    try:
        lightrag_engine = get_lightrag_engine()
        result = lightrag_engine.query_graph(kb_id, query, top_k)
        
        # 格式化输出
        entities = result.get("entities", [])
        subgraph = result.get("subgraph", {})
        summary = result.get("text_description", "")
        related_chunks = result.get("related_chunks", [])
        
        formatted_result = {
            "entities": [
                {
                    "name": e.get("name"),
                    "type": e.get("type"),
                    "description": e.get("properties", {}).get("description", "")
                }
                for e in entities
            ],
            "relations": subgraph.get("edges", []),
            "summary": summary,
            "related_chunks": related_chunks  # 新增：关联的原始文本块
        }
        
        logger.debug(f"Graph search for kb={kb_id}, query='{query[:50]}...', "
                    f"got {len(formatted_result['entities'])} entities, "
                    f"{len(related_chunks)} related chunks")
        return formatted_result
        
    except Exception as e:
        logger.error(f"Graph search failed: {e}")
        return {"entities": [], "relations": [], "summary": "", "related_chunks": []}


# OpenAI function calling schema
# 注意：不包含 kb_id 参数，由 Agent 内部传入
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "vector_search",
            "description": "语义向量检索，通过向量相似度匹配，适合模糊语义匹配、概念相关性搜索。当用户问题涉及语义理解、概念性内容时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索查询文本，可以是问题、关键词或描述性文本"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回结果数量，默认5",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fulltext_search",
            "description": "BM25 关键词全文检索，基于关键词精确匹配，适合精确关键词搜索、专有名词查找。当用户问题包含特定术语、名称时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词或短语，会进行分词匹配"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回结果数量，默认5",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "graph_search",
            "description": """知识图谱关联检索，查找实体及其关系网络，并返回关联的原始文本块。

支持三种查询模式：
1. 实体查询：用户在问具体实体（如"地铁二号线项目"、"某公司"），系统会搜索实体名称匹配
2. 维度查询：用户在问某个维度/类别（没有指明具体实体），系统会按维度属性搜索
   - 时间维度：如"2024年有哪些重大项目？"
   - 空间维度：如"西安地区的建设项目"
   - 指标维度：如"投资额超过10亿的工程"
   - 属性维度：如"所有项目的进度状态"
3. 混合查询：既有实体又有维度限定，系统会结合两种搜索结果

适合多跳推理、关系查询、因果分析、维度筛选。返回实体、关系、摘要和关联的原始文本块(related_chunks)。""",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "查询文本，会自动识别查询模式（实体/维度/混合）进行图谱搜索"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回结果数量，默认5",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    }
]


# 工具函数映射，方便 Agent 调用
TOOL_MAP = {
    "vector_search": vector_search,
    "fulltext_search": fulltext_search,
    "graph_search": graph_search
}
