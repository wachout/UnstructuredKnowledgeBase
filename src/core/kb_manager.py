"""
知识库生命周期管理模块
提供知识库的创建、获取、列出、删除等功能
"""
import uuid
from datetime import datetime

from storage import get_es_store, get_milvus_store, get_neo4j_store, get_redis_store
from utils.logger import get_logger


logger = get_logger(__name__)


class KBManager:
    """知识库管理类，封装知识库生命周期操作"""
    
    def __init__(self):
        """初始化所有存储实例"""
        self.es_store = get_es_store()
        self.milvus_store = get_milvus_store()
        self.neo4j_store = get_neo4j_store()
        self.redis_store = get_redis_store()
        logger.info("KBManager initialized with all stores")
    
    def create(self, name: str, description: str = "") -> dict:
        """
        创建知识库
        
        Args:
            name: 知识库名称
            description: 知识库描述
            
        Returns:
            创建结果 {kb_id, name, description, created_at}
        """
        try:
            # 1. 生成唯一 ID
            kb_id = str(uuid.uuid4())
            created_at = datetime.now().isoformat()
            
            # 2. 在 Redis 保存元数据
            self.redis_store.save_kb_meta(kb_id, name, description)
            
            # 3. 确保 ES 索引存在
            self.es_store.ensure_index()
            
            # 4. 如果 Milvus 启用，创建 collection
            if self.milvus_store.enabled:
                self.milvus_store.ensure_collection(kb_id)
            
            logger.info(f"Created knowledge base: {name} ({kb_id})")
            
            return {
                "kb_id": kb_id,
                "name": name,
                "description": description,
                "created_at": created_at
            }
        except Exception as e:
            logger.error(f"Failed to create knowledge base: {e}")
            raise
    
    def get(self, kb_id: str) -> dict:
        """
        获取知识库详情
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            知识库详情 {kb_id, name, description, created_at, doc_count, chunk_count}
            
        Raises:
            ValueError: 知识库不存在
        """
        try:
            # 1. 从 Redis 获取元数据
            meta = self.redis_store.get_kb_meta(kb_id)
            if not meta:
                raise ValueError(f"知识库不存在: {kb_id}")
            
            # 2. 获取 ES 文档块数量
            chunk_count = self.es_store.count_by_kb(kb_id)
            
            return {
                "kb_id": meta.get("kb_id"),
                "name": meta.get("name"),
                "description": meta.get("description", ""),
                "created_at": meta.get("created_at"),
                "doc_count": meta.get("doc_count", 0),
                "chunk_count": chunk_count
            }
        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Failed to get knowledge base: {e}")
            raise
    
    def list_all(self) -> list:
        """
        列出所有知识库
        
        Returns:
            知识库列表 [{kb_id, name, description, created_at, doc_count}]
        """
        try:
            kb_list = self.redis_store.list_kb()
            logger.debug(f"Listed {len(kb_list)} knowledge bases")
            return kb_list
        except Exception as e:
            logger.error(f"Failed to list knowledge bases: {e}")
            raise
    
    def delete(self, kb_id: str) -> bool:
        """
        删除知识库及其所有数据
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            是否成功
        """
        try:
            # 1. 删除 ES 中该 kb_id 的所有文档
            self.es_store.delete_by_kb(kb_id)
            
            # 2. 删除 Milvus 中的 collection
            self.milvus_store.delete_by_kb(kb_id)
            
            # 3. 删除 Neo4j 中的图数据
            self.neo4j_store.delete_by_kb(kb_id)
            
            # 4. 删除 Redis 中的所有元数据（知识库 + 所有文档）
            self.redis_store.delete_kb_meta(kb_id)
            
            logger.info(f"Deleted knowledge base: {kb_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete knowledge base: {e}")
            raise


# 单例实例
_kb_manager_instance = None


def get_kb_manager() -> KBManager:
    """获取 KBManager 单例"""
    global _kb_manager_instance
    if _kb_manager_instance is None:
        _kb_manager_instance = KBManager()
    return _kb_manager_instance
