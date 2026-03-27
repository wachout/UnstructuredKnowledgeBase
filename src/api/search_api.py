"""
检索 API 路由

提供 AgenticRAG 智能检索和简单检索接口
支持流式 (SSE) 和非流式两种响应模式
"""

import json

from flask import request, Response, stream_with_context

from api import search_bp
from rag.agentic_rag import get_agentic_rag
from utils.response import success, error
from utils.logger import get_logger

logger = get_logger(__name__)


@search_bp.route('/query', methods=['POST'])
def agentic_query():
    """
    AgenticRAG 智能检索
    
    Request JSON:
        kb_id: 知识库 ID
        question: 用户问题
        stream: 是否流式返回，默认 False
        
    Response:
        非流式: success({answer, sources, artifacts, intent, evaluation, iterations})
        流式 (SSE): data: {type, data}\n\n
            - type: intent/search/evaluation/token/done/error
    """
    data = request.get_json()
    
    if not data:
        return error("请求体不能为空", 400)
    
    kb_id = data.get("kb_id")
    question = data.get("question")
    stream = data.get("stream", False)
    
    if not kb_id:
        return error("缺少参数: kb_id", 400)
    if not question:
        return error("缺少参数: question", 400)
    
    logger.info(f"收到智能检索请求: kb_id={kb_id}, question='{question[:50]}...', stream={stream}")
    
    if stream:
        # 流式模式 (SSE)
        def generate():
            try:
                rag = get_agentic_rag()
                for chunk in rag.query(kb_id, question, stream=True):
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            except Exception as e:
                logger.error(f"流式检索失败: {e}", exc_info=True)
                yield f"data: {json.dumps({'type': 'error', 'data': '检索失败，请稍后重试'}, ensure_ascii=False)}\n\n"
        
        return Response(
            stream_with_context(generate()),
            mimetype='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no',
                'Connection': 'keep-alive'
            }
        )
    else:
        # 非流式模式
        try:
            rag = get_agentic_rag()
            result = rag.query(kb_id, question, stream=False)
            
            logger.info(f"智能检索完成: {result.get('iterations')} 轮迭代")
            
            return success({
                "answer": result.get("answer"),
                "sources": result.get("sources"),
                "artifacts": result.get("artifacts"),
                "intent": result.get("intent"),
                "evaluation": result.get("evaluation"),
                "iterations": result.get("iterations")
            })
        except Exception as e:
            logger.error(f"智能检索失败: {e}", exc_info=True)
            return error("检索失败，请稍后重试", 500)


@search_bp.route('/simple', methods=['POST'])
def simple_search():
    """
    简单检索
    
    Request JSON:
        kb_id: 知识库 ID
        query: 查询文本
        search_type: 检索类型，可选 "vector"/"fulltext"/"graph"，默认 "vector"
        top_k: 返回结果数量，默认 5
        
    Response:
        success({results})
    """
    try:
        data = request.get_json()
        
        if not data:
            return error("请求体不能为空", 400)
        
        kb_id = data.get("kb_id")
        query = data.get("query")
        search_type = data.get("search_type", "vector")
        top_k = data.get("top_k", 5)
        
        if not kb_id:
            return error("缺少参数: kb_id", 400)
        if not query:
            return error("缺少参数: query", 400)
        
        # 验证 search_type
        valid_types = ["vector", "fulltext", "graph"]
        if search_type not in valid_types:
            return error(f"无效的 search_type，可选值: {valid_types}", 400)
        
        # 验证 top_k
        try:
            top_k = int(top_k)
            if top_k < 1 or top_k > 100:
                return error("top_k 应在 1-100 之间", 400)
        except (TypeError, ValueError):
            return error("top_k 应为整数", 400)
        
        logger.info(f"收到简单检索请求: kb_id={kb_id}, type={search_type}, query='{query[:50]}...'")
        
        # 调用简单检索
        agentic_rag = get_agentic_rag()
        result = agentic_rag.simple_search(
            kb_id=kb_id,
            query=query,
            search_type=search_type,
            top_k=top_k
        )
        
        logger.info(f"简单检索完成")
        
        return success({
            "results": result.get("results"),
            "search_type": result.get("search_type")
        })
        
    except Exception as e:
        logger.error(f"简单检索失败: {e}", exc_info=True)
        return error("检索失败，请稍后重试", 500)


@search_bp.route('/query_with_results', methods=['POST'])
def query_with_results():
    """
    查询并返回完整检索结果
    
    与 /query 不同，这个接口专注于返回检索到的所有原始数据，
    包括各检索源的原始结果、融合后的结果、以及最终回答。
    
    Request JSON:
        kb_id: 知识库 ID
        question: 用户问题
        
    Response:
        success({
            "answer": "最终回答",
            "retrieved_results": {
                "vector_results": [...],
                "fulltext_results": [...],
                "graph_results": [...]
            },
            "fused_results": [...],
            "intent": {...},
            "evaluation": {...},
            "artifacts": {...},
            "search_strategies": [...],
            "expansion_count": int,
            "total_chunks_found": int
        })
    """
    data = request.get_json()
    
    if not data:
        return error("请求体不能为空", 400)
    
    kb_id = data.get('kb_id')
    question = data.get('question')
    
    if not kb_id or not question:
        return error("缺少必要参数 kb_id 或 question", code=400)
    
    logger.info(f"收到完整检索结果请求: kb_id={kb_id}, question='{question[:50]}...'")
    
    try:
        rag = get_agentic_rag()
        result = rag.query_with_results(kb_id, question)
        
        logger.info(f"完整检索结果查询完成，共找到 {result.get('total_chunks_found', 0)} 个文本块")
        
        return success(result)
    except Exception as e:
        logger.error(f"检索失败: {e}", exc_info=True)
        return error("检索失败，请稍后重试", code=500)
