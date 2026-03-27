from flask import jsonify, Response
from typing import Any, Optional


def success(data: Optional[Any] = None, message: str = "success") -> Response:
    """
    成功响应封装
    
    Args:
        data: 响应数据
        message: 响应消息
    
    Returns:
        Flask jsonify Response
    """
    return jsonify({
        'code': 200,
        'message': message,
        'data': data
    })


def error(message: str = "error", code: int = 500, data: Optional[Any] = None) -> Response:
    """
    错误响应封装
    
    Args:
        message: 错误消息
        code: 错误码
        data: 附加数据
    
    Returns:
        Flask jsonify Response
    """
    response = jsonify({
        'code': code,
        'message': message,
        'data': data
    })
    response.status_code = code
    return response
