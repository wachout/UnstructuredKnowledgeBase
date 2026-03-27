"""
推理大模型客户端

使用 OpenAI 兼容接口封装 ChatClient 类，支持普通对话、function calling 和流式对话
"""

import time
from typing import Dict, Generator, List, Optional

from openai import OpenAI

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class ChatClient:
    """推理大模型客户端"""
    
    def __init__(self):
        """初始化推理大模型客户端"""
        self.api_key = Config.QWEN_API_KEY
        self.base_url = Config.QWEN_BASE_URL
        self.model_id = Config.QWEN_MODEL_ID
        
        self.base_url_long = Config.QWEN_BASE_URL_LONG
        self.model_long = Config.QWEN_MODEL_LONG
        
        # 默认客户端：使用 QWEN_BASE_URL + QWEN_MODEL_ID (deepseek-v3.2)
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        
        # 长文本客户端：使用 QWEN_BASE_URL_LONG + QWEN_MODEL_LONG (qwen3.5-plus)
        self.client_long = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url_long
        )
        
        logger.info(
            f"ChatClient 初始化完成，默认模型: {self.model_id}，"
            f"长文本模型: {self.model_long}"
        )
    
    def chat(
        self, 
        messages: List[Dict], 
        temperature: float = 0.7, 
        max_tokens: int = 4096,
        use_long: bool = False,
        max_retries: int = 3
    ) -> str:
        """
        普通对话
        
        Args:
            messages: 对话消息列表
            temperature: 温度参数
            max_tokens: 最大生成 token 数
            use_long: 是否使用长文本模型
            max_retries: 最大重试次数
        
        Returns:
            模型生成的文本内容
        """
        client = self.client_long if use_long else self.client
        model = self.model_long if use_long else self.model_id
        
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                content = response.choices[0].message.content
                logger.debug(
                    f"对话完成，使用模型: {model}，"
                    f"输入 tokens: {response.usage.prompt_tokens}，"
                    f"输出 tokens: {response.usage.completion_tokens}"
                )
                return content
                
            except Exception as e:
                last_exception = e
                wait_time = (2 ** attempt)
                logger.warning(
                    f"对话请求失败 (第 {attempt + 1}/{max_retries} 次): {e}，"
                    f"等待 {wait_time} 秒后重试"
                )
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
        
        logger.error(f"对话请求最终失败: {last_exception}")
        raise last_exception
    
    def chat_with_tools(
        self, 
        messages: List[Dict], 
        tools: List[Dict], 
        temperature: float = 0.0,
        max_retries: int = 3
    ) -> Dict:
        """
        支持 function calling 的对话
        
        Args:
            messages: 对话消息列表
            tools: 工具定义列表，遵循 OpenAI function calling 规范
            temperature: 温度参数（默认 0.0 以获得确定性输出）
            max_retries: 最大重试次数
        
        Returns:
            完整的 response message（包含 tool_calls 信息）
        """
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    tools=tools,
                    temperature=temperature
                )
                
                message = response.choices[0].message
                
                # 记录日志
                if message.tool_calls:
                    tool_names = [tc.function.name for tc in message.tool_calls]
                    logger.debug(f"Function calling 完成，调用工具: {tool_names}")
                else:
                    logger.debug("Function calling 完成，无工具调用")
                
                # 返回完整的 message 对象转为字典
                result = {
                    "role": message.role,
                    "content": message.content,
                }
                
                if message.tool_calls:
                    result["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in message.tool_calls
                    ]
                
                return result
                
            except Exception as e:
                last_exception = e
                wait_time = (2 ** attempt)
                logger.warning(
                    f"Function calling 请求失败 (第 {attempt + 1}/{max_retries} 次): {e}，"
                    f"等待 {wait_time} 秒后重试"
                )
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
        
        logger.error(f"Function calling 请求最终失败: {last_exception}")
        raise last_exception
    
    def chat_stream(
        self, 
        messages: List[Dict], 
        temperature: float = 0.7,
        use_long: bool = False,
        max_retries: int = 3
    ) -> Generator[str, None, None]:
        """
        流式对话
        
        Args:
            messages: 对话消息列表
            temperature: 温度参数
            use_long: 是否使用长文本模型
            max_retries: 最大重试次数
        
        Yields:
            生成的文本片段
        """
        client = self.client_long if use_long else self.client
        model = self.model_long if use_long else self.model_id
        
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                stream = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    stream=True
                )
                
                logger.debug(f"开始流式对话，使用模型: {model}")
                
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content
                
                logger.debug("流式对话完成")
                return
                
            except Exception as e:
                last_exception = e
                wait_time = (2 ** attempt)
                logger.warning(
                    f"流式对话请求失败 (第 {attempt + 1}/{max_retries} 次): {e}，"
                    f"等待 {wait_time} 秒后重试"
                )
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
        
        logger.error(f"流式对话请求最终失败: {last_exception}")
        raise last_exception
