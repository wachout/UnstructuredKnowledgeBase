"""
向量嵌入模型客户端

使用 OpenAI 兼容接口封装 EmbeddingClient 类
"""

import time
from typing import List

from openai import OpenAI

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingClient:
    """向量嵌入模型客户端"""
    
    def __init__(self):
        """初始化嵌入模型客户端"""
        self.api_key = Config.EMBEDDING_API_KEY
        self.base_url = Config.EMBEDDING_BASE_URL
        self.model_id = Config.EMBEDDING_MODEL_ID
        self.vector_length = Config.EMBEDDING_VECTOR_LENGTH
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        
        logger.info(f"EmbeddingClient 初始化完成，模型: {self.model_id}")
    
    def embed(self, text: str, max_retries: int = 3) -> List[float]:
        """
        单文本向量化
        
        Args:
            text: 要向量化的文本
            max_retries: 最大重试次数
        
        Returns:
            长度为 2048 的向量列表
        """
        if not text or not text.strip():
            logger.warning("输入文本为空，返回零向量")
            return [0.0] * self.vector_length
        
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.model_id,
                    input=text
                )
                
                embedding = response.data[0].embedding
                logger.debug(f"文本向量化成功，向量维度: {len(embedding)}")
                return embedding
                
            except Exception as e:
                last_exception = e
                wait_time = (2 ** attempt)  # 指数退避: 1s, 2s, 4s
                logger.warning(
                    f"向量化请求失败 (第 {attempt + 1}/{max_retries} 次): {e}，"
                    f"等待 {wait_time} 秒后重试"
                )
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
        
        logger.error(f"向量化请求最终失败: {last_exception}")
        raise last_exception
    
    def embed_batch(
        self, 
        texts: List[str], 
        batch_size: int = 10, 
        max_retries: int = 3
    ) -> List[List[float]]:
        """
        批量向量化
        
        Args:
            texts: 要向量化的文本列表
            batch_size: 每批处理的文本数量（API限制最大为10）
            max_retries: 最大重试次数
        
        Returns:
            向量列表的列表
        """
        if not texts:
            logger.warning("输入文本列表为空，返回空列表")
            return []
        
        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        logger.info(f"开始批量向量化，共 {len(texts)} 条文本，分 {total_batches} 批处理")
        
        for batch_idx in range(0, len(texts), batch_size):
            batch_texts = texts[batch_idx:batch_idx + batch_size]
            current_batch = batch_idx // batch_size + 1
            
            # 过滤空文本，记录索引
            valid_texts = []
            valid_indices = []
            for i, text in enumerate(batch_texts):
                if text and text.strip():
                    valid_texts.append(text)
                    valid_indices.append(i)
            
            # 初始化批次结果，空文本用零向量
            batch_embeddings = [[0.0] * self.vector_length] * len(batch_texts)
            
            if not valid_texts:
                logger.warning(f"批次 {current_batch} 全部为空文本，跳过")
                all_embeddings.extend(batch_embeddings)
                continue
            
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    response = self.client.embeddings.create(
                        model=self.model_id,
                        input=valid_texts
                    )
                    
                    # 将结果放回正确位置
                    for idx, data in enumerate(response.data):
                        original_idx = valid_indices[idx]
                        batch_embeddings[original_idx] = data.embedding
                    
                    logger.debug(
                        f"批次 {current_batch}/{total_batches} 向量化成功，"
                        f"处理 {len(valid_texts)} 条有效文本"
                    )
                    break
                    
                except Exception as e:
                    last_exception = e
                    wait_time = (2 ** attempt)
                    logger.warning(
                        f"批次 {current_batch} 向量化失败 "
                        f"(第 {attempt + 1}/{max_retries} 次): {e}，"
                        f"等待 {wait_time} 秒后重试"
                    )
                    if attempt < max_retries - 1:
                        time.sleep(wait_time)
            else:
                # 所有重试都失败
                logger.error(f"批次 {current_batch} 向量化最终失败: {last_exception}")
                raise last_exception
            
            all_embeddings.extend(batch_embeddings)
        
        logger.info(f"批量向量化完成，共处理 {len(all_embeddings)} 条文本")
        return all_embeddings
