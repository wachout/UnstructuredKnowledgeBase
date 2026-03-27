"""
Milvus 向量存储模块
提供向量相似度检索功能，受 MILVUS_FLAG 控制
"""
from typing import Optional

from config import Config
from utils.logger import get_logger


logger = get_logger(__name__)


class MilvusStore:
    """Milvus 向量存储类，受 Config.MILVUS_FLAG 控制"""
    
    def __init__(self):
        """初始化 Milvus 连接"""
        self.enabled = Config.MILVUS_FLAG
        self.connections = None
        self.Collection = None
        self.FieldSchema = None
        self.CollectionSchema = None
        self.DataType = None
        self.utility = None
        
        if self.enabled:
            try:
                from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
                self.connections = connections
                self.Collection = Collection
                self.FieldSchema = FieldSchema
                self.CollectionSchema = CollectionSchema
                self.DataType = DataType
                self.utility = utility
                
                # 连接 Milvus
                self.connections.connect(
                    alias="default",
                    host=Config.MILVUS_URL,
                    port=Config.MILVUS_PORT
                )
                self.vector_dim = Config.EMBEDDING_VECTOR_LENGTH
                logger.info(f"Milvus connected at {Config.MILVUS_URL}:{Config.MILVUS_PORT}")
            except Exception as e:
                logger.error(f"Failed to connect to Milvus: {e}")
                self.enabled = False
        else:
            logger.info("Milvus is disabled by MILVUS_FLAG")
    
    def _get_collection_name(self, kb_id: str) -> str:
        """
        生成 collection 名称
        处理 UUID 中的横线，取前8位
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            collection 名称
        """
        # 移除横线并取前8位
        clean_id = kb_id.replace("-", "")[:8]
        return f"kb_{clean_id}"
    
    def ensure_collection(self, kb_id: str) -> bool:
        """
        确保 collection 存在
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            是否成功
        """
        if not self.enabled:
            logger.debug("Milvus disabled, skipping ensure_collection")
            return True
        
        try:
            collection_name = self._get_collection_name(kb_id)
            
            # 检查 collection 是否存在
            if self.utility.has_collection(collection_name):
                logger.info(f"Collection {collection_name} already exists")
                return True
            
            # 创建 Schema
            fields = [
                self.FieldSchema(name="id", dtype=self.DataType.VARCHAR, is_primary=True, max_length=128),
                self.FieldSchema(name="kb_id", dtype=self.DataType.VARCHAR, max_length=64),
                self.FieldSchema(name="doc_id", dtype=self.DataType.VARCHAR, max_length=64),
                self.FieldSchema(name="chunk_id", dtype=self.DataType.VARCHAR, max_length=64),
                self.FieldSchema(name="content", dtype=self.DataType.VARCHAR, max_length=65535),
                self.FieldSchema(name="vector", dtype=self.DataType.FLOAT_VECTOR, dim=self.vector_dim)
            ]
            
            schema = self.CollectionSchema(fields=fields, description=f"Knowledge base {kb_id}")
            
            # 创建 collection
            collection = self.Collection(name=collection_name, schema=schema)
            
            # 创建 IVF_FLAT 索引
            index_params = {
                "index_type": "IVF_FLAT",
                "metric_type": "L2",
                "params": {"nlist": 128}
            }
            collection.create_index(field_name="vector", index_params=index_params)
            
            logger.info(f"Collection {collection_name} created with IVF_FLAT index")
            return True
        except Exception as e:
            logger.error(f"Failed to ensure collection: {e}")
            raise
    
    def insert(self, kb_id: str, doc_id: str, chunks: list[dict]) -> int:
        """
        批量插入向量
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            chunks: 文档块列表，每个包含 chunk_id, content, vector
            
        Returns:
            插入的数量
        """
        if not self.enabled:
            logger.debug("Milvus disabled, skipping insert")
            return 0
        
        if not chunks:
            return 0
        
        try:
            collection_name = self._get_collection_name(kb_id)
            collection = self.Collection(collection_name)
            
            # 准备数据
            ids = []
            kb_ids = []
            doc_ids = []
            chunk_ids = []
            contents = []
            vectors = []
            
            for chunk in chunks:
                chunk_id = chunk.get("chunk_id")
                # 生成唯一 ID
                unique_id = f"{kb_id}_{doc_id}_{chunk_id}"
                ids.append(unique_id)
                kb_ids.append(kb_id)
                doc_ids.append(doc_id)
                chunk_ids.append(chunk_id)
                contents.append(chunk.get("content", "")[:65535])  # 截断到最大长度
                vectors.append(chunk.get("vector", []))
            
            # 插入数据
            data = [ids, kb_ids, doc_ids, chunk_ids, contents, vectors]
            collection.insert(data)
            collection.flush()
            
            logger.info(f"Inserted {len(chunks)} vectors for doc {doc_id}")
            return len(chunks)
        except Exception as e:
            logger.error(f"Failed to insert vectors: {e}")
            raise
    
    def search(self, kb_id: str, query_vector: list[float], top_k: int = 10) -> list[dict]:
        """
        向量相似度检索
        
        Args:
            kb_id: 知识库 ID
            query_vector: 查询向量
            top_k: 返回结果数量
            
        Returns:
            检索结果列表 [{chunk_id, content, score}]
        """
        if not self.enabled:
            logger.debug("Milvus disabled, returning empty results")
            return []
        
        try:
            collection_name = self._get_collection_name(kb_id)
            
            if not self.utility.has_collection(collection_name):
                logger.warning(f"Collection {collection_name} does not exist")
                return []
            
            collection = self.Collection(collection_name)
            collection.load()
            
            # 搜索参数
            search_params = {
                "metric_type": "L2",
                "params": {"nprobe": 10}
            }
            
            # 执行搜索
            results = collection.search(
                data=[query_vector],
                anns_field="vector",
                param=search_params,
                limit=top_k,
                expr=f'kb_id == "{kb_id}"',
                output_fields=["chunk_id", "content"]
            )
            
            # 格式化结果
            formatted_results = []
            for hits in results:
                for hit in hits:
                    formatted_results.append({
                        "chunk_id": hit.entity.get("chunk_id"),
                        "content": hit.entity.get("content"),
                        "score": hit.distance  # L2 距离，越小越相似
                    })
            
            logger.debug(f"Search returned {len(formatted_results)} results")
            return formatted_results
        except Exception as e:
            logger.error(f"Failed to search vectors: {e}")
            raise
    
    def delete_by_doc(self, kb_id: str, doc_id: str) -> int:
        """
        删除指定文档的所有向量
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            
        Returns:
            删除操作是否成功（0: 失败/禁用, 1: 成功）
        """
        if not self.enabled:
            logger.debug("Milvus disabled, skipping delete_by_doc")
            return 0
        
        try:
            collection_name = self._get_collection_name(kb_id)
            
            if not self.utility.has_collection(collection_name):
                logger.warning(f"Collection {collection_name} does not exist")
                return 0
            
            collection = self.Collection(collection_name)
            
            # 删除匹配的记录
            expr = f'kb_id == "{kb_id}" and doc_id == "{doc_id}"'
            collection.delete(expr)
            collection.flush()
            
            logger.info(f"Deleted vectors for doc {doc_id} in kb {kb_id}")
            return 1
        except Exception as e:
            logger.error(f"Failed to delete by doc: {e}")
            raise
    
    def delete_by_kb(self, kb_id: str) -> bool:
        """
        删除整个 collection
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            是否成功
        """
        if not self.enabled:
            logger.debug("Milvus disabled, skipping delete_by_kb")
            return True
        
        try:
            collection_name = self._get_collection_name(kb_id)
            
            if not self.utility.has_collection(collection_name):
                logger.info(f"Collection {collection_name} does not exist, nothing to delete")
                return True
            
            self.utility.drop_collection(collection_name)
            logger.info(f"Dropped collection {collection_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete by kb: {e}")
            raise
    
    def count_by_kb(self, kb_id: str) -> int:
        """
        统计向量数量
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            向量数量
        """
        if not self.enabled:
            logger.debug("Milvus disabled, returning 0")
            return 0
        
        try:
            collection_name = self._get_collection_name(kb_id)
            
            if not self.utility.has_collection(collection_name):
                return 0
            
            collection = self.Collection(collection_name)
            count = collection.num_entities
            logger.debug(f"Count for kb {kb_id}: {count}")
            return count
        except Exception as e:
            logger.error(f"Failed to count by kb: {e}")
            raise


# 单例实例
_milvus_store_instance = None


def get_milvus_store() -> MilvusStore:
    """获取 MilvusStore 单例"""
    global _milvus_store_instance
    if _milvus_store_instance is None:
        _milvus_store_instance = MilvusStore()
    return _milvus_store_instance
