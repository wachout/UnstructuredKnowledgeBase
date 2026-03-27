import os
import json
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()


def parse_bool(value: str) -> bool:
    """将字符串 'True'/'False' 转为 bool"""
    if value is None:
        return False
    return value.lower() in ('true', '1', 'yes')


class Config:
    """应用配置类"""
    
    # Redis
    REDIS_URL = os.getenv('REDIS_URL', 'https://localhost:6479')
    REDIS_NAME = os.getenv('REDIS_NAME', '')
    REDIS_PASSWORD = os.getenv('REDIS_PASSWORD', '')
    
    # Neo4j
    NEO4J_URI = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
    NEO4J_USERNAME = os.getenv('NEO4J_USERNAME', 'neo4j')
    NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD', '')
    NEO4J_FLAG = parse_bool(os.getenv('NEO4J_FLAG', 'False'))
    
    # Elasticsearch
    ELASTICSEARCH_URL = os.getenv('ELASTICSEARCH_URL', 'https://localhost:9200')
    ELASTICSEARCH_NAME = os.getenv('ELASTICSEARCH_NAME', 'elastic')
    ELASTICSEARCH_PASSWORD = os.getenv('ELASTICSEARCH_PASSWORD', '')
    ELASTICSEARCH_INDEX = os.getenv('ELASTICSEARCH_INDEX', 'knowledge_base')
    
    # Milvus
    MILVUS_URL = os.getenv('MILVUS_URL', 'localhost')
    MILVUS_PORT = int(os.getenv('MILVUS_PORT', '19530'))
    MILVUS_FLAG = parse_bool(os.getenv('MILVUS_FLAG', 'False'))
    
    # 推理大模型
    QWEN_API_KEY = os.getenv('QWEN_API_KEY', '')
    QWEN_BASE_URL = os.getenv('QWEN_BASE_URL', '')
    QWEN_MODEL_ID = os.getenv('QWEN_MODEL_ID', '')
    QWEN_MODEL_NAME = os.getenv('QWEN_MODEL_NAME', '')
    QWEN_MODEL_LONG = os.getenv('QWEN_MODEL_LONG', '')
    QWEN_BASE_URL_LONG = os.getenv('QWEN_BASE_URL_LONG', '')
    QWEN_TYPE = parse_bool(os.getenv('QWEN_TYPE', 'False'))
    
    # 向量模型
    EMBEDDING_API_KEY = os.getenv('EMBEDDING_API_KEY', '')
    EMBEDDING_BASE_URL = os.getenv('EMBEDDING_BASE_URL', '')
    EMBEDDING_MODEL_ID = os.getenv('EMBEDDING_MODEL_ID', '')
    EMBEDDING_MODEL_NAME = os.getenv('EMBEDDING_MODEL_NAME', '')
    EMBEDDING_VECTOR_LENGTH = int(os.getenv('EMBEDDING_VECTOR_LENGTH', '2048'))
    
    # 多模态模型
    MULTIMODAL_API_KEY = os.getenv('MULTIMODAL_API_KEY', '')
    MULTIMODAL_BASE_URL = os.getenv('MULTIMODAL_BASE_URL', '')
    MULTIMODAL_MODEL_ID = os.getenv('MULTIMODAL_MODEL_ID', '')
    MULTIMODAL_MODEL_NAME = os.getenv('MULTIMODAL_MODEL_NAME', '')
    MULTIMODAL_TYPE = parse_bool(os.getenv('MULTIMODAL_TYPE', 'False'))
    
    # 文件转换服务
    FILE_SERVICE_URL = os.getenv('FILE_SERVICE_URL', 'http://192.168.35.125')
    FILE_SERVICE_PORT = os.getenv('FILE_SERVICE_PORT', '6393')
    
    # Flask 服务配置
    FLASK_HOST = os.getenv('FLASK_HOST', '0.0.0.0')
    FLASK_PORT = int(os.getenv('FLASK_PORT', '5000'))
    FLASK_DEBUG = parse_bool(os.getenv('FLASK_DEBUG', 'True'))
    
    # 图实体分类
    @staticmethod
    def get_entity_types() -> list:
        """获取实体类型列表，支持降级到默认值"""
        default_types = ["Person", "Organization", "Location", "Event", "Concept"]
        env_value = os.getenv('ENTITY_TYPES', '')
        if not env_value:
            return default_types
        try:
            types = json.loads(env_value)
            if isinstance(types, list) and len(types) > 0:
                return types
            return default_types
        except (json.JSONDecodeError, TypeError):
            return default_types


# 在类定义外部初始化 ENTITY_TYPES
Config.ENTITY_TYPES = Config.get_entity_types()
