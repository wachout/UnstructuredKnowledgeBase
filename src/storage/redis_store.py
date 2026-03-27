"""
Redis 元数据存储模块
提供知识库和文档的元数据管理功能
"""
from datetime import datetime
from typing import Optional
from urllib.parse import urlparse

import redis

from config import Config
from utils.logger import get_logger


logger = get_logger(__name__)


class RedisStore:
    """Redis 元数据存储类"""
    
    # Key 命名规范
    KB_META_KEY = "kb:{kb_id}:meta"
    DOC_META_KEY = "kb:{kb_id}:doc:{doc_id}"
    KB_INDEX_KEY = "kb:index"
    
    def __init__(self):
        """初始化 Redis 客户端"""
        try:
            # 解析 Redis URL
            parsed = urlparse(Config.REDIS_URL)
            host = parsed.hostname or 'localhost'
            port = parsed.port or 6379
            
            self.client = redis.Redis(
                host=host,
                port=port,
                username=Config.REDIS_NAME if Config.REDIS_NAME else None,
                password=Config.REDIS_PASSWORD if Config.REDIS_PASSWORD else None,
                decode_responses=True  # 自动解码为字符串
            )
            # 测试连接
            self.client.ping()
            logger.info(f"Redis connected at {host}:{port}")
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
    
    def _kb_meta_key(self, kb_id: str) -> str:
        """生成知识库元数据 key"""
        return self.KB_META_KEY.format(kb_id=kb_id)
    
    def _doc_meta_key(self, kb_id: str, doc_id: str) -> str:
        """生成文档元数据 key"""
        return self.DOC_META_KEY.format(kb_id=kb_id, doc_id=doc_id)
    
    def save_kb_meta(self, kb_id: str, name: str, description: str = "") -> bool:
        """
        保存知识库元数据
        
        Args:
            kb_id: 知识库 ID
            name: 知识库名称
            description: 知识库描述
            
        Returns:
            是否成功
        """
        try:
            key = self._kb_meta_key(kb_id)
            data = {
                "kb_id": kb_id,
                "name": name,
                "description": description,
                "created_at": datetime.now().isoformat(),
                "doc_count": 0
            }
            
            # 使用 HSET 存储
            self.client.hset(key, mapping=data)
            
            # 添加到索引集合
            self.client.sadd(self.KB_INDEX_KEY, kb_id)
            
            logger.info(f"Saved kb meta: {name} ({kb_id})")
            return True
        except Exception as e:
            logger.error(f"Failed to save kb meta: {e}")
            raise
    
    def get_kb_meta(self, kb_id: str) -> Optional[dict]:
        """
        获取知识库元数据
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            元数据字典，不存在返回 None
        """
        try:
            key = self._kb_meta_key(kb_id)
            data = self.client.hgetall(key)
            
            if not data:
                return None
            
            # 转换 doc_count 为整数
            if "doc_count" in data:
                data["doc_count"] = int(data["doc_count"])
            
            return data
        except Exception as e:
            logger.error(f"Failed to get kb meta: {e}")
            raise
    
    def list_kb(self) -> list[dict]:
        """
        列出所有知识库
        
        Returns:
            知识库元数据列表
        """
        try:
            # 方法1：使用索引集合
            kb_ids = self.client.smembers(self.KB_INDEX_KEY)
            
            # 方法2：如果索引为空，尝试 key pattern 扫描
            if not kb_ids:
                keys = self.client.keys("kb:*:meta")
                kb_ids = set()
                for key in keys:
                    # 从 kb:{kb_id}:meta 中提取 kb_id
                    parts = key.split(":")
                    if len(parts) >= 3:
                        kb_ids.add(parts[1])
            
            result = []
            for kb_id in kb_ids:
                meta = self.get_kb_meta(kb_id)
                if meta:
                    result.append(meta)
            
            logger.debug(f"Listed {len(result)} knowledge bases")
            return result
        except Exception as e:
            logger.error(f"Failed to list kb: {e}")
            raise
    
    def delete_kb_meta(self, kb_id: str) -> bool:
        """
        删除知识库元数据
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            是否成功
        """
        try:
            key = self._kb_meta_key(kb_id)
            
            # 删除元数据
            self.client.delete(key)
            
            # 从索引中移除
            self.client.srem(self.KB_INDEX_KEY, kb_id)
            
            # 删除该知识库下的所有文档元数据
            doc_keys = self.client.keys(f"kb:{kb_id}:doc:*")
            if doc_keys:
                self.client.delete(*doc_keys)
            
            logger.info(f"Deleted kb meta: {kb_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete kb meta: {e}")
            raise
    
    def incr_doc_count(self, kb_id: str) -> int:
        """
        文档计数 +1
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            新的计数值
        """
        try:
            key = self._kb_meta_key(kb_id)
            count = self.client.hincrby(key, "doc_count", 1)
            logger.debug(f"Incremented doc count for kb {kb_id}: {count}")
            return count
        except Exception as e:
            logger.error(f"Failed to incr doc count: {e}")
            raise
    
    def decr_doc_count(self, kb_id: str) -> int:
        """
        文档计数 -1
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            新的计数值
        """
        try:
            key = self._kb_meta_key(kb_id)
            count = self.client.hincrby(key, "doc_count", -1)
            # 确保不会小于 0
            if count < 0:
                self.client.hset(key, "doc_count", 0)
                count = 0
            logger.debug(f"Decremented doc count for kb {kb_id}: {count}")
            return count
        except Exception as e:
            logger.error(f"Failed to decr doc count: {e}")
            raise
    
    def save_doc_meta(self, kb_id: str, doc_id: str, filename: str, 
                      status: str = "processing") -> bool:
        """
        保存文档元数据
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            filename: 文件名
            status: 处理状态
            
        Returns:
            是否成功
        """
        try:
            key = self._doc_meta_key(kb_id, doc_id)
            data = {
                "kb_id": kb_id,
                "doc_id": doc_id,
                "filename": filename,
                "status": status,
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat()
            }
            
            self.client.hset(key, mapping=data)
            logger.info(f"Saved doc meta: {filename} ({doc_id})")
            return True
        except Exception as e:
            logger.error(f"Failed to save doc meta: {e}")
            raise
    
    def get_doc_meta(self, kb_id: str, doc_id: str) -> Optional[dict]:
        """
        获取文档元数据
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            
        Returns:
            元数据字典，不存在返回 None
        """
        try:
            key = self._doc_meta_key(kb_id, doc_id)
            data = self.client.hgetall(key)
            
            if not data:
                return None
            
            return data
        except Exception as e:
            logger.error(f"Failed to get doc meta: {e}")
            raise
    
    def update_doc_status(self, kb_id: str, doc_id: str, status: str) -> bool:
        """
        更新文档处理状态
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            status: 新状态
            
        Returns:
            是否成功
        """
        try:
            key = self._doc_meta_key(kb_id, doc_id)
            
            # 检查文档是否存在
            if not self.client.exists(key):
                logger.warning(f"Doc {doc_id} not found in kb {kb_id}")
                return False
            
            self.client.hset(key, mapping={
                "status": status,
                "updated_at": datetime.now().isoformat()
            })
            
            logger.debug(f"Updated doc status: {doc_id} -> {status}")
            return True
        except Exception as e:
            logger.error(f"Failed to update doc status: {e}")
            raise
    
    def list_docs(self, kb_id: str) -> list[dict]:
        """
        列出知识库下所有文档
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            文档元数据列表
        """
        try:
            # 扫描匹配的 key
            pattern = f"kb:{kb_id}:doc:*"
            keys = self.client.keys(pattern)
            
            result = []
            for key in keys:
                data = self.client.hgetall(key)
                if data:
                    result.append(data)
            
            logger.debug(f"Listed {len(result)} docs for kb {kb_id}")
            return result
        except Exception as e:
            logger.error(f"Failed to list docs: {e}")
            raise
    
    def delete_doc_meta(self, kb_id: str, doc_id: str) -> bool:
        """
        删除文档元数据
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            
        Returns:
            是否成功
        """
        try:
            key = self._doc_meta_key(kb_id, doc_id)
            deleted = self.client.delete(key)
            
            if deleted:
                logger.info(f"Deleted doc meta: {doc_id}")
            else:
                logger.warning(f"Doc meta not found: {doc_id}")
            
            return bool(deleted)
        except Exception as e:
            logger.error(f"Failed to delete doc meta: {e}")
            raise


# 单例实例
_redis_store_instance = None


def get_redis_store() -> RedisStore:
    """获取 RedisStore 单例"""
    global _redis_store_instance
    if _redis_store_instance is None:
        _redis_store_instance = RedisStore()
    return _redis_store_instance
