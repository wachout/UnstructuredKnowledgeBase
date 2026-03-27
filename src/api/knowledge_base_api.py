"""
知识库 REST API 路由
提供知识库的增删查接口
"""
from flask import request

from api import kb_bp
from core.kb_manager import get_kb_manager
from utils.response import success, error
from utils.logger import get_logger


logger = get_logger(__name__)


@kb_bp.route('/create', methods=['POST'])
def create_knowledge_base():
    """
    创建知识库
    
    请求参数 (JSON):
        name: 知识库名称 (必需)
        description: 知识库描述 (可选)
        
    返回:
        success({kb_id, name, description, created_at})
    """
    try:
        data = request.get_json()
        if not data:
            return error("请求参数不能为空", 400)
        
        name = data.get('name')
        if not name:
            return error("知识库名称不能为空", 400)
        
        description = data.get('description', '')
        
        kb_manager = get_kb_manager()
        result = kb_manager.create(name, description)
        
        logger.info(f"API: Created knowledge base {result['kb_id']}")
        return success(result)
    except Exception as e:
        logger.error(f"API: Failed to create knowledge base: {e}", exc_info=True)
        return error("创建知识库失败，请稍后重试", 500)


@kb_bp.route('/list', methods=['GET'])
def list_knowledge_bases():
    """
    列出所有知识库
    
    返回:
        success([{kb_id, name, description, created_at, doc_count}])
    """
    try:
        kb_manager = get_kb_manager()
        kb_list = kb_manager.list_all()
        
        logger.info(f"API: Listed {len(kb_list)} knowledge bases")
        return success(kb_list)
    except Exception as e:
        logger.error(f"API: Failed to list knowledge bases: {e}", exc_info=True)
        return error("获取知识库列表失败，请稍后重试", 500)


@kb_bp.route('/<kb_id>', methods=['GET'])
def get_knowledge_base(kb_id: str):
    """
    获取知识库详情
    
    路径参数:
        kb_id: 知识库 ID
        
    返回:
        success({kb_id, name, description, created_at, doc_count, chunk_count})
    """
    try:
        kb_manager = get_kb_manager()
        result = kb_manager.get(kb_id)
        
        logger.info(f"API: Got knowledge base {kb_id}")
        return success(result)
    except ValueError as e:
        logger.warning(f"API: Knowledge base not found: {kb_id}")
        return error("知识库不存在", 404)
    except Exception as e:
        logger.error(f"API: Failed to get knowledge base: {e}", exc_info=True)
        return error("获取知识库详情失败，请稍后重试", 500)


@kb_bp.route('/<kb_id>', methods=['DELETE'])
def delete_knowledge_base(kb_id: str):
    """
    删除知识库
    
    路径参数:
        kb_id: 知识库 ID
        
    返回:
        success(message="删除成功")
    """
    try:
        kb_manager = get_kb_manager()
        kb_manager.delete(kb_id)
        
        logger.info(f"API: Deleted knowledge base {kb_id}")
        return success(message="删除成功")
    except Exception as e:
        logger.error(f"API: Failed to delete knowledge base: {e}", exc_info=True)
        return error("删除知识库失败，请稍后重试", 500)
