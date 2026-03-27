"""
多模态模型客户端

使用 OpenAI 兼容接口封装 MultimodalClient 类，支持图片分析
"""

import base64
import os
import time
from typing import Optional

from openai import OpenAI

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class MultimodalClient:
    """多模态模型客户端"""
    
    def __init__(self):
        """初始化多模态模型客户端"""
        self.api_key = Config.MULTIMODAL_API_KEY
        self.base_url = Config.MULTIMODAL_BASE_URL
        self.model_id = Config.MULTIMODAL_MODEL_ID
        self.enabled = Config.MULTIMODAL_TYPE
        
        if self.enabled:
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            logger.info(f"MultimodalClient 初始化完成，模型: {self.model_id}")
        else:
            self.client = None
            logger.info("MultimodalClient 已禁用（MULTIMODAL_TYPE=False）")
    
    def _get_image_mime_type(self, file_path: str) -> str:
        """
        根据文件扩展名获取 MIME 类型
        
        Args:
            file_path: 文件路径
        
        Returns:
            MIME 类型字符串
        """
        ext = os.path.splitext(file_path)[1].lower()
        mime_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.webp': 'image/webp',
            '.bmp': 'image/bmp'
        }
        return mime_types.get(ext, 'image/png')
    
    def _encode_image_to_base64(self, image_path: str) -> str:
        """
        将本地图片编码为 base64
        
        Args:
            image_path: 图片文件路径
        
        Returns:
            base64 编码的字符串
        """
        with open(image_path, 'rb') as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def analyze_image(
        self, 
        image_path: str, 
        prompt: str = "请详细描述这张图片的内容，包括所有文字信息",
        max_retries: int = 3
    ) -> str:
        """
        分析本地图片文件
        
        Args:
            image_path: 本地图片文件路径
            prompt: 分析提示语
            max_retries: 最大重试次数
        
        Returns:
            图片内容的文本描述
        """
        # 优雅降级：多模态功能未启用时返回提示信息
        if not self.enabled:
            logger.warning("多模态功能未启用，跳过图片分析")
            return "[多模态功能未启用，无法分析图片]"
        
        # 检查文件是否存在
        if not os.path.exists(image_path):
            logger.error(f"图片文件不存在: {image_path}")
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        
        try:
            # 编码图片
            base64_data = self._encode_image_to_base64(image_path)
            mime_type = self._get_image_mime_type(image_path)
            
            logger.debug(f"图片已编码，路径: {image_path}，MIME: {mime_type}")
            
        except Exception as e:
            logger.error(f"图片编码失败: {e}")
            raise
        
        # 构建消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_data}"
                        }
                    }
                ]
            }
        ]
        
        return self._call_multimodal_api(messages, max_retries)
    
    def analyze_image_url(
        self, 
        image_url: str, 
        prompt: str = "请详细描述这张图片的内容，包括所有文字信息",
        max_retries: int = 3
    ) -> str:
        """
        分析网络图片
        
        Args:
            image_url: 图片 URL
            prompt: 分析提示语
            max_retries: 最大重试次数
        
        Returns:
            图片内容的文本描述
        """
        # 优雅降级：多模态功能未启用时返回提示信息
        if not self.enabled:
            logger.warning("多模态功能未启用，跳过图片分析")
            return "[多模态功能未启用，无法分析图片]"
        
        logger.debug(f"分析网络图片: {image_url}")
        
        # 构建消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    }
                ]
            }
        ]
        
        return self._call_multimodal_api(messages, max_retries)
    
    def _call_multimodal_api(
        self, 
        messages: list, 
        max_retries: int = 3
    ) -> str:
        """
        调用多模态 API
        
        Args:
            messages: 消息列表
            max_retries: 最大重试次数
        
        Returns:
            模型生成的文本内容
        """
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=messages
                )
                
                content = response.choices[0].message.content
                logger.debug(
                    f"多模态分析完成，"
                    f"输入 tokens: {response.usage.prompt_tokens}，"
                    f"输出 tokens: {response.usage.completion_tokens}"
                )
                return content
                
            except Exception as e:
                last_exception = e
                wait_time = (2 ** attempt)
                logger.warning(
                    f"多模态 API 请求失败 (第 {attempt + 1}/{max_retries} 次): {e}，"
                    f"等待 {wait_time} 秒后重试"
                )
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
        
        logger.error(f"多模态 API 请求最终失败: {last_exception}")
        raise last_exception
