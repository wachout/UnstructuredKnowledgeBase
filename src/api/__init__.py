from flask import Blueprint

# 创建蓝图
kb_bp = Blueprint('kb', __name__)
document_bp = Blueprint('document', __name__)
search_bp = Blueprint('search', __name__)

# 导入路由模块以注册视图（放在蓝图定义之后）
from . import knowledge_base_api  # noqa: F401
from . import document_api        # noqa: F401
from . import search_api          # noqa: F401
