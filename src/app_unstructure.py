from flask import Flask


def create_app() -> Flask:
    """Flask 应用工厂函数"""
    app = Flask(__name__)
    
    # Health check 路由
    @app.route('/health', methods=['GET'])
    def health_check():
        return {'status': 'ok', 'message': 'Service is running'}
    
    # 延迟导入并注册蓝图，避免循环引用
    from api import kb_bp, document_bp, search_bp
    
    app.register_blueprint(kb_bp, url_prefix='/api/kb')
    app.register_blueprint(document_bp, url_prefix='/api/document')
    app.register_blueprint(search_bp, url_prefix='/api/search')
    
    return app


if __name__ == '__main__':
    from config import Config
    app = create_app()
    app.run(host=Config.FLASK_HOST, port=Config.FLASK_PORT, debug=Config.FLASK_DEBUG)
