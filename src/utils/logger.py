import logging
import sys


# 配置根日志格式
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s %(name)s: %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)


def get_logger(name: str) -> logging.Logger:
    """
    获取指定名称的 logger
    
    Args:
        name: logger 名称
    
    Returns:
        logging.Logger 实例
    """
    logger = logging.getLogger(name)
    return logger
