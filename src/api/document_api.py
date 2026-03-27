"""
文档 API 路由

提供文档上传、URL导入、列表查询和删除功能
"""

import uuid

from flask import request

from api import document_bp
from config import Config
from core.file_handler import FileHandler
from core.document_processor import DocumentProcessor
from storage import get_es_store, get_milvus_store, get_redis_store
from utils.response import success, error
from utils.logger import get_logger


logger = get_logger(__name__)


# 初始化处理器（延迟初始化，避免启动时连接所有服务）
_processor = None
_file_handler = None


def get_processor() -> DocumentProcessor:
    """获取文档处理器单例"""
    global _processor
    if _processor is None:
        _processor = DocumentProcessor()
    return _processor


def get_file_handler() -> FileHandler:
    """获取文件处理器单例"""
    global _file_handler
    if _file_handler is None:
        _file_handler = FileHandler()
    return _file_handler


@document_bp.route('/upload', methods=['POST'])
def upload_document():
    """
    上传文件
    
    参数：form-data 中 file（文件）+ kb_id（知识库ID）
    流程：验证 kb_id 存在 → 保存文件 → 生成 doc_id(UUID) → 保存文档元数据到 Redis → 同步调用 processor.process() → 返回结果
    响应：success({doc_id, filename, status})
    """
    try:
        # 获取参数
        kb_id = request.form.get('kb_id')
        file = request.files.get('file')
        
        # 参数验证
        if not kb_id:
            return error("缺少参数: kb_id", code=400)
        
        if not file or not file.filename:
            return error("缺少参数: file", code=400)
        
        # 验证知识库是否存在
        redis_store = get_redis_store()
        kb_meta = redis_store.get_kb_meta(kb_id)
        if not kb_meta:
            return error(f"知识库不存在: {kb_id}", code=404)
        
        # 保存文件到临时目录
        file_handler = get_file_handler()
        file_path = file_handler.save_upload(file)
        
        try:
            # 生成文档 ID
            doc_id = str(uuid.uuid4())
            filename = file.filename
            
            # 保存文档元数据到 Redis（初始状态为 pending）
            redis_store.save_doc_meta(kb_id, doc_id, filename, status="pending")
            
            logger.info(f"开始处理上传文件: {filename}, kb_id={kb_id}, doc_id={doc_id}")
            
            # 同步调用处理器
            processor = get_processor()
            result = processor.process(kb_id, doc_id, file_path, filename)
            
            return success({
                "doc_id": doc_id,
                "filename": filename,
                "status": result.get("status", "completed"),
                "chunks_count": result.get("chunks_count", 0),
                "es_indexed": result.get("es_indexed", 0),
                "milvus_indexed": result.get("milvus_indexed", 0)
            })
            
        finally:
            # 清理临时文件
            file_handler.cleanup(file_path)
            
    except Exception as e:
        logger.error(f"文档上传处理失败: {e}", exc_info=True)
        return error("文档处理失败，请稍后重试", code=500)


@document_bp.route('/add_text', methods=['POST'])
def add_text():
    """
    添加文本内容
    
    参数：JSON {kb_id, text, title(可选)}
    流程：验证 kb_id 存在 → 生成 doc_id(UUID) → 保存文档元数据到 Redis → 调用 processor.process_text() → 返回结果
    响应：success({doc_id, title, status})
    """
    try:
        # 获取 JSON 参数
        data = request.get_json()
        if not data:
            return error("缺少 JSON 请求体", code=400)
        
        kb_id = data.get('kb_id')
        text = data.get('text')
        title = data.get('title', 'text_input')
        
        # 参数验证
        if not kb_id:
            return error("缺少参数: kb_id", code=400)
        
        if not text:
            return error("缺少参数: text", code=400)
        
        # 验证知识库是否存在
        redis_store = get_redis_store()
        kb_meta = redis_store.get_kb_meta(kb_id)
        if not kb_meta:
            return error(f"知识库不存在: {kb_id}", code=404)
        
        # 生成文档 ID
        doc_id = str(uuid.uuid4())
        
        # 保存文档元数据到 Redis（初始状态为 pending）
        redis_store.save_doc_meta(kb_id, doc_id, title, status="pending")
        
        logger.info(f"开始处理文本内容: title={title}, kb_id={kb_id}, doc_id={doc_id}")
        
        # 调用处理器
        processor = get_processor()
        result = processor.process_text(kb_id, doc_id, text, title)
        
        return success({
            "doc_id": doc_id,
            "title": title,
            "status": result.get("status", "completed"),
            "chunks_count": result.get("chunks_count", 0),
            "es_indexed": result.get("es_indexed", 0),
            "milvus_indexed": result.get("milvus_indexed", 0)
        })
        
    except Exception as e:
        logger.error(f"文本内容处理失败: {e}", exc_info=True)
        return error("文本内容处理失败，请稍后重试", code=500)


@document_bp.route('/fetch_url', methods=['POST'])
def fetch_url():
    """
    URL 导入
    
    参数：JSON {kb_id, url}
    流程：验证 → 下载文件 → 处理（同上）
    响应：同上
    """
    try:
        # 获取 JSON 参数
        data = request.get_json()
        if not data:
            return error("缺少 JSON 请求体", code=400)
        
        kb_id = data.get('kb_id')
        url = data.get('url')
        
        # 参数验证
        if not kb_id:
            return error("缺少参数: kb_id", code=400)
        
        if not url:
            return error("缺少参数: url", code=400)
        
        # 验证知识库是否存在
        redis_store = get_redis_store()
        kb_meta = redis_store.get_kb_meta(kb_id)
        if not kb_meta:
            return error(f"知识库不存在: {kb_id}", code=404)
        
        # 从 URL 下载文件
        file_handler = get_file_handler()
        file_path = file_handler.download_from_url(url)
        
        try:
            # 生成文档 ID
            doc_id = str(uuid.uuid4())
            
            # 从 URL 或本地文件获取文件名
            filename = file_handler.get_filename_from_path(file_path)
            if not filename or filename == "unknown":
                # 尝试从 URL 获取
                from urllib.parse import urlparse
                parsed = urlparse(url)
                filename = parsed.path.split('/')[-1] or "url_imported_file"
            
            # 保存文档元数据到 Redis
            redis_store.save_doc_meta(kb_id, doc_id, filename, status="pending")
            
            logger.info(f"开始处理 URL 文件: {url}, kb_id={kb_id}, doc_id={doc_id}")
            
            # 同步调用处理器
            processor = get_processor()
            result = processor.process(kb_id, doc_id, file_path, filename)
            
            return success({
                "doc_id": doc_id,
                "filename": filename,
                "status": result.get("status", "completed"),
                "url": url,
                "chunks_count": result.get("chunks_count", 0),
                "es_indexed": result.get("es_indexed", 0),
                "milvus_indexed": result.get("milvus_indexed", 0)
            })
            
        finally:
            # 清理临时文件
            file_handler.cleanup(file_path)
            
    except Exception as e:
        logger.error(f"URL 导入处理失败: {e}", exc_info=True)
        return error("URL 导入失败，请稍后重试", code=500)


@document_bp.route('/list/<kb_id>', methods=['GET'])
def list_documents(kb_id):
    """
    列出知识库下的文档
    
    调用 redis_store.list_docs(kb_id)
    响应：success([{doc_id, filename, status, created_at}])
    """
    try:
        # 验证知识库是否存在
        redis_store = get_redis_store()
        kb_meta = redis_store.get_kb_meta(kb_id)
        if not kb_meta:
            return error(f"知识库不存在: {kb_id}", code=404)
        
        # 获取文档列表
        docs = redis_store.list_docs(kb_id)
        
        # 格式化响应
        result = []
        for doc in docs:
            result.append({
                "doc_id": doc.get("doc_id"),
                "filename": doc.get("filename"),
                "status": doc.get("status"),
                "created_at": doc.get("created_at"),
                "updated_at": doc.get("updated_at")
            })
        
        logger.debug(f"列出知识库 {kb_id} 下的 {len(result)} 个文档")
        return success(result)
        
    except Exception as e:
        logger.error(f"获取文档列表失败: {e}", exc_info=True)
        return error("获取文档列表失败，请稍后重试", code=500)


@document_bp.route('/<doc_id>', methods=['DELETE'])
def delete_document(doc_id):
    """
    删除文档
    
    参数：JSON {kb_id}
    清除 ES、Milvus、Redis 中该文档数据
    响应：success()
    """
    try:
        # 获取 JSON 参数
        data = request.get_json()
        if not data:
            return error("缺少 JSON 请求体", code=400)
        
        kb_id = data.get('kb_id')
        
        if not kb_id:
            return error("缺少参数: kb_id", code=400)
        
        # 验证知识库是否存在
        redis_store = get_redis_store()
        kb_meta = redis_store.get_kb_meta(kb_id)
        if not kb_meta:
            return error(f"知识库不存在: {kb_id}", code=404)
        
        # 验证文档是否存在
        doc_meta = redis_store.get_doc_meta(kb_id, doc_id)
        if not doc_meta:
            return error(f"文档不存在: {doc_id}", code=404)
        
        logger.info(f"开始删除文档: doc_id={doc_id}, kb_id={kb_id}")
        
        # 清除 ES 中的数据
        es_store = get_es_store()
        es_deleted = es_store.delete_by_doc(kb_id, doc_id)
        logger.info(f"ES 删除完成，删除 {es_deleted} 条")
        
        # 清除 Milvus 中的数据（如启用）
        milvus_deleted = 0
        if Config.MILVUS_FLAG:
            milvus_store = get_milvus_store()
            milvus_deleted = milvus_store.delete_by_doc(kb_id, doc_id)
            logger.info(f"Milvus 删除完成")
        
        # 清除 Redis 中的文档元数据
        redis_store.delete_doc_meta(kb_id, doc_id)
        
        # 减少知识库文档计数
        redis_store.decr_doc_count(kb_id)
        
        logger.info(f"文档删除完成: doc_id={doc_id}")
        return success({
            "doc_id": doc_id,
            "es_deleted": es_deleted,
            "message": "文档已删除"
        })
        
    except Exception as e:
        logger.error(f"删除文档失败: {e}", exc_info=True)
        return error("删除文档失败，请稍后重试", code=500)
