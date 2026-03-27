"""
Elasticsearch 存储模块
提供全文检索、向量检索和文档块存储功能
当 Milvus 未启用时，可作为向量搜索的降级方案
"""
from typing import Optional, List
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

from config import Config
from utils.logger import get_logger


logger = get_logger(__name__)


class ElasticsearchStore:
    """Elasticsearch 存储类，封装 ES 操作"""
    
    def __init__(self):
        """初始化 ES 客户端"""
        try:
            self.client = Elasticsearch(
                Config.ELASTICSEARCH_URL,
                basic_auth=(Config.ELASTICSEARCH_NAME, Config.ELASTICSEARCH_PASSWORD),
                verify_certs=False  # 处理自签名证书
            )
            self.index_name = Config.ELASTICSEARCH_INDEX
            logger.info(f"Elasticsearch client initialized, index: {self.index_name}")
        except Exception as e:
            logger.error(f"Failed to initialize Elasticsearch client: {e}")
            raise
    
    def ensure_index(self):
        """
        确保索引存在，创建 mapping
        使用 ik_max_word 分词器，fallback 到 standard 分词器
        包含向量字段以支持向量搜索（当 Milvus 未启用时）
        """
        try:
            if self.client.indices.exists(index=self.index_name):
                logger.info(f"Index {self.index_name} already exists")
                return True
            
            # 定义 mapping，尝试使用 ik 分词器，fallback 到 standard
            # 添加向量字段以支持向量搜索降级
            vector_dim = Config.EMBEDDING_VECTOR_LENGTH
            mapping = {
                "settings": {
                    "analysis": {
                        "analyzer": {
                            "content_analyzer": {
                                "type": "custom",
                                "tokenizer": "ik_max_word",
                                "filter": ["lowercase"]
                            }
                        }
                    }
                },
                "mappings": {
                    "properties": {
                        "kb_id": {"type": "keyword"},
                        "doc_id": {"type": "keyword"},
                        "chunk_id": {"type": "keyword"},
                        "content": {
                            "type": "text",
                            "analyzer": "content_analyzer",
                            "search_analyzer": "ik_smart"
                        },
                        "vector": {
                            "type": "dense_vector",
                            "dims": vector_dim,
                            "index": True,
                            "similarity": "cosine"
                        },
                        "metadata": {"type": "object", "enabled": True}
                    }
                }
            }
            
            try:
                self.client.indices.create(index=self.index_name, body=mapping)
                logger.info(f"Index {self.index_name} created with ik analyzer and vector field (dim={vector_dim})")
            except Exception as ik_error:
                logger.warning(f"Failed to create index with ik analyzer: {ik_error}, falling back to standard")
                # Fallback 到 standard 分词器
                mapping_fallback = {
                    "mappings": {
                        "properties": {
                            "kb_id": {"type": "keyword"},
                            "doc_id": {"type": "keyword"},
                            "chunk_id": {"type": "keyword"},
                            "content": {
                                "type": "text",
                                "analyzer": "standard"
                            },
                            "vector": {
                                "type": "dense_vector",
                                "dims": vector_dim,
                                "index": True,
                                "similarity": "cosine"
                            },
                            "metadata": {"type": "object", "enabled": True}
                        }
                    }
                }
                self.client.indices.create(index=self.index_name, body=mapping_fallback)
                logger.info(f"Index {self.index_name} created with standard analyzer and vector field (dim={vector_dim})")
            
            return True
        except Exception as e:
            logger.error(f"Failed to ensure index: {e}")
            raise
    
    def index_document(self, kb_id: str, doc_id: str, chunk_id: str, 
                       content: str, metadata: Optional[dict] = None,
                       vector: Optional[List[float]] = None) -> bool:
        """
        写入单个文档块
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            chunk_id: 块 ID
            content: 文档内容
            metadata: 元数据
            vector: 向量数据（可选，当 Milvus 未启用时使用）
            
        Returns:
            是否成功
        """
        try:
            doc = {
                "kb_id": kb_id,
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "content": content,
                "metadata": metadata or {}
            }
            # 当提供向量时，存入 ES 以支持向量搜索降级
            if vector is not None:
                doc["vector"] = vector
            
            # 使用 kb_id + doc_id + chunk_id 作为文档 ID，实现幂等写入
            doc_id_es = f"{kb_id}_{doc_id}_{chunk_id}"
            self.client.index(index=self.index_name, id=doc_id_es, document=doc)
            logger.debug(f"Indexed document chunk: {chunk_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to index document chunk {chunk_id}: {e}")
            raise
    
    def bulk_index(self, kb_id: str, doc_id: str, chunks: list[dict]) -> int:
        """
        批量写入文档块
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            chunks: 文档块列表，每个包含 chunk_id, content, metadata, vector（可选）
            
        Returns:
            成功写入的数量
        """
        try:
            actions = []
            for chunk in chunks:
                chunk_id = chunk.get("chunk_id")
                doc_id_es = f"{kb_id}_{doc_id}_{chunk_id}"
                source = {
                    "kb_id": kb_id,
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "content": chunk.get("content", ""),
                    "metadata": chunk.get("metadata", {})
                }
                # 当 chunk 包含向量时，存入 ES 以支持向量搜索降级
                if "vector" in chunk and chunk["vector"] is not None:
                    source["vector"] = chunk["vector"]
                
                action = {
                    "_index": self.index_name,
                    "_id": doc_id_es,
                    "_source": source
                }
                actions.append(action)
            
            if not actions:
                return 0
            
            success_count, errors = bulk(self.client, actions, raise_on_error=False)
            if errors:
                logger.warning(f"Bulk index had {len(errors)} errors")
            logger.info(f"Bulk indexed {success_count} chunks for doc {doc_id}")
            return success_count
        except Exception as e:
            logger.error(f"Failed to bulk index: {e}")
            raise
    
    def search(self, kb_id: str, query: str, top_k: int = 10) -> list[dict]:
        """
        BM25 全文检索
        
        Args:
            kb_id: 知识库 ID
            query: 查询字符串
            top_k: 返回结果数量
            
        Returns:
            检索结果列表 [{chunk_id, content, score, metadata}]
        """
        try:
            body = {
                "query": {
                    "bool": {
                        "must": [
                            {"match": {"content": query}}
                        ],
                        "filter": [
                            {"term": {"kb_id": kb_id}}
                        ]
                    }
                },
                "size": top_k
            }
            
            response = self.client.search(index=self.index_name, body=body)
            
            results = []
            for hit in response["hits"]["hits"]:
                source = hit["_source"]
                results.append({
                    "chunk_id": source.get("chunk_id"),
                    "content": source.get("content"),
                    "score": hit["_score"],
                    "metadata": source.get("metadata", {})
                })
            
            logger.debug(f"Search returned {len(results)} results for query: {query[:50]}...")
            return results
        except Exception as e:
            logger.error(f"Failed to search: {e}")
            raise
    
    def vector_search(self, kb_id: str, query_vector: list[float], top_k: int = 10) -> list[dict]:
        """
        向量相似度检索（当 Milvus 未启用时作为降级方案）
        使用 Elasticsearch 的 dense_vector 字段和 kNN 搜索
        
        Args:
            kb_id: 知识库 ID
            query_vector: 查询向量
            top_k: 返回结果数量
            
        Returns:
            检索结果列表 [{chunk_id, content, score, metadata}]
            score 为余弦相似度（0-1，越接近1越相似）
        """
        try:
            body = {
                "query": {
                    "script_score": {
                        "query": {
                            "bool": {
                                "filter": [
                                    {"term": {"kb_id": kb_id}}
                                ]
                            }
                        },
                        "script": {
                            "source": "cosineSimilarity(params.query_vector, 'vector') + 1.0",
                            "params": {"query_vector": query_vector}
                        }
                    }
                },
                "size": top_k
            }
            
            response = self.client.search(index=self.index_name, body=body)
            
            results = []
            for hit in response["hits"]["hits"]:
                source = hit["_source"]
                # script_score 返回的是 cosineSimilarity + 1.0，需要转换回 0-1 范围
                # 或者使用 _score 直接作为相似度分数
                cosine_score = hit["_score"] - 1.0 if hit["_score"] > 1.0 else hit["_score"]
                results.append({
                    "chunk_id": source.get("chunk_id"),
                    "content": source.get("content"),
                    "score": cosine_score,
                    "metadata": source.get("metadata", {})
                })
            
            logger.debug(f"Vector search returned {len(results)} results for kb={kb_id}")
            return results
        except Exception as e:
            logger.error(f"Failed to perform vector search: {e}")
            raise
    
    def is_vector_search_available(self) -> bool:
        """
        检查是否支持向量搜索（ES 版本 >= 8.0 且索引包含 vector 字段）
        
        Returns:
            是否支持向量搜索
        """
        try:
            # 检查 ES 版本
            info = self.client.info()
            version = info.get("version", {}).get("number", "0.0.0")
            major_version = int(version.split(".")[0])
            
            if major_version < 8:
                logger.warning(f"Elasticsearch version {version} does not support dense_vector indexing")
                return False
            
            # 检查索引是否存在且有 vector 字段
            if not self.client.indices.exists(index=self.index_name):
                return True  # 索引不存在时会自动创建带 vector 字段的 mapping
            
            mapping = self.client.indices.get_mapping(index=self.index_name)
            properties = mapping.get(self.index_name, {}).get("mappings", {}).get("properties", {})
            
            if "vector" not in properties:
                logger.warning("Index exists but does not have 'vector' field")
                return False
            
            return True
        except Exception as e:
            logger.error(f"Failed to check vector search availability: {e}")
            return False
    
    def delete_by_doc(self, kb_id: str, doc_id: str) -> int:
        """
        删除指定文档的所有块
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            
        Returns:
            删除的数量
        """
        try:
            body = {
                "query": {
                    "bool": {
                        "must": [
                            {"term": {"kb_id": kb_id}},
                            {"term": {"doc_id": doc_id}}
                        ]
                    }
                }
            }
            
            response = self.client.delete_by_query(index=self.index_name, body=body)
            deleted = response.get("deleted", 0)
            logger.info(f"Deleted {deleted} chunks for doc {doc_id}")
            return deleted
        except Exception as e:
            logger.error(f"Failed to delete by doc: {e}")
            raise
    
    def delete_by_kb(self, kb_id: str) -> int:
        """
        删除整个知识库的所有数据
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            删除的数量
        """
        try:
            body = {
                "query": {
                    "term": {"kb_id": kb_id}
                }
            }
            
            response = self.client.delete_by_query(index=self.index_name, body=body)
            deleted = response.get("deleted", 0)
            logger.info(f"Deleted {deleted} chunks for kb {kb_id}")
            return deleted
        except Exception as e:
            logger.error(f"Failed to delete by kb: {e}")
            raise
    
    def count_by_kb(self, kb_id: str) -> int:
        """
        统计知识库的文档块数量
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            文档块数量
        """
        try:
            body = {
                "query": {
                    "term": {"kb_id": kb_id}
                }
            }
            
            response = self.client.count(index=self.index_name, body=body)
            count = response.get("count", 0)
            logger.debug(f"Count for kb {kb_id}: {count}")
            return count
        except Exception as e:
            logger.error(f"Failed to count by kb: {e}")
            raise


# 单例实例
_es_store_instance = None


def get_es_store() -> ElasticsearchStore:
    """获取 ElasticsearchStore 单例"""
    global _es_store_instance
    if _es_store_instance is None:
        _es_store_instance = ElasticsearchStore()
    return _es_store_instance
