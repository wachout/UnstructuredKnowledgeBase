"""
文件处理模块

提供文件上传保存、URL下载、文件类型判断和临时文件清理功能
"""

import os
import tempfile
import uuid
from urllib.parse import urlparse

import requests

from utils.logger import get_logger


logger = get_logger(__name__)


class FileHandler:
    """文件处理类"""
    
    # 下载大小限制 (100MB)
    MAX_DOWNLOAD_SIZE = 100 * 1024 * 1024
    
    # 禁止访问的本机地址
    BLOCKED_HOSTS = {'127.0.0.1', 'localhost', '0.0.0.0'}
    
    # 支持的文件类型映射
    FILE_TYPE_MAP = {
        '.pdf': 'pdf',
        '.docx': 'docx',
        '.doc': 'docx',
        '.txt': 'txt',
        '.md': 'md',
        '.markdown': 'md',
        '.xlsx': 'xlsx',
        '.xls': 'xlsx',
        '.csv': 'csv',
        '.jpg': 'image',
        '.jpeg': 'image',
        '.png': 'image',
        '.gif': 'image',
        '.bmp': 'image',
        '.webp': 'image'
    }
    
    def __init__(self):
        """初始化文件处理器"""
        # 使用系统临时目录
        self.temp_dir = tempfile.gettempdir()
        logger.info(f"FileHandler 初始化完成，临时目录: {self.temp_dir}")
    
    def save_upload(self, file_storage) -> str:
        """
        保存上传的文件到临时目录
        
        Args:
            file_storage: Flask FileStorage 对象
            
        Returns:
            保存的文件路径
        """
        try:
            # 获取原始文件名
            original_filename = file_storage.filename or "unknown"
            
            # 生成唯一文件名，保留原始扩展名
            ext = os.path.splitext(original_filename)[1].lower()
            unique_filename = f"{uuid.uuid4().hex}{ext}"
            
            # 构建完整路径
            file_path = os.path.join(self.temp_dir, unique_filename)
            
            # 保存文件
            file_storage.save(file_path)
            
            logger.info(f"文件已保存: {original_filename} -> {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"保存上传文件失败: {e}")
            raise
    
    def download_from_url(self, url: str) -> str:
        """
        从 URL 下载文件到临时目录
        
        Args:
            url: 文件的 URL
            
        Returns:
            下载文件的本地路径
            
        Raises:
            ValueError: URL 不合法或存在安全风险
        """
        # URL 安全校验
        parsed_url = urlparse(url)
        
        # 限制协议为 http/https
        if parsed_url.scheme not in ('http', 'https'):
            logger.warning(f"URL 协议不允许: {parsed_url.scheme}")
            raise ValueError("仅支持 http/https 协议")
        
        # 禁止访问本机地址（防止 SSRF）
        hostname = parsed_url.hostname
        if hostname and hostname.lower() in self.BLOCKED_HOSTS:
            logger.warning(f"URL 主机不允许: {hostname}")
            raise ValueError("不允许访问本机地址")
        
        try:
            # 解析 URL 获取文件名
            url_path = parsed_url.path
            original_filename = os.path.basename(url_path) or "downloaded_file"
            
            # 生成唯一文件名
            ext = os.path.splitext(original_filename)[1].lower()
            if not ext:
                # 如果没有扩展名，尝试从 Content-Type 推断
                ext = ""
            unique_filename = f"{uuid.uuid4().hex}{ext}"
            file_path = os.path.join(self.temp_dir, unique_filename)
            
            # 下载文件
            logger.info(f"开始下载文件: {url}")
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()
            
            # 检查下载大小限制
            content_length = response.headers.get('Content-Length')
            if content_length and int(content_length) > self.MAX_DOWNLOAD_SIZE:
                logger.warning(f"文件过大: {content_length} bytes，超过限制 {self.MAX_DOWNLOAD_SIZE} bytes")
                raise ValueError(f"文件大小超过限制 (最大 {self.MAX_DOWNLOAD_SIZE // 1024 // 1024}MB)")
            
            # 如果没有扩展名，从 Content-Type 推断
            if not ext:
                content_type = response.headers.get('Content-Type', '')
                ext = self._get_ext_from_content_type(content_type)
                if ext:
                    unique_filename = f"{uuid.uuid4().hex}{ext}"
                    file_path = os.path.join(self.temp_dir, unique_filename)
            
            # 写入文件（同时检查实际下载大小）
            downloaded_size = 0
            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        downloaded_size += len(chunk)
                        if downloaded_size > self.MAX_DOWNLOAD_SIZE:
                            f.close()
                            os.remove(file_path)
                            logger.warning(f"下载中文件大小超过限制: {downloaded_size} bytes")
                            raise ValueError(f"文件大小超过限制 (最大 {self.MAX_DOWNLOAD_SIZE // 1024 // 1024}MB)")
                        f.write(chunk)
            
            logger.info(f"文件下载完成: {url} -> {file_path}")
            return file_path
            
        except requests.RequestException as e:
            logger.error(f"下载文件失败: {url}, 错误: {e}")
            raise
        except Exception as e:
            logger.error(f"下载文件时发生错误: {e}")
            raise
    
    def _get_ext_from_content_type(self, content_type: str) -> str:
        """
        根据 Content-Type 获取文件扩展名
        
        Args:
            content_type: HTTP Content-Type 头
            
        Returns:
            文件扩展名
        """
        content_type_map = {
            'application/pdf': '.pdf',
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document': '.docx',
            'application/msword': '.doc',
            'text/plain': '.txt',
            'text/markdown': '.md',
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': '.xlsx',
            'application/vnd.ms-excel': '.xls',
            'text/csv': '.csv',
            'image/jpeg': '.jpg',
            'image/png': '.png',
            'image/gif': '.gif',
            'image/webp': '.webp'
        }
        
        # 处理带有 charset 的 Content-Type
        main_type = content_type.split(';')[0].strip().lower()
        return content_type_map.get(main_type, '')
    
    def get_file_type(self, file_path: str) -> str:
        """
        根据扩展名判断文件类型
        
        Args:
            file_path: 文件路径
            
        Returns:
            文件类型: "pdf"/"docx"/"txt"/"md"/"xlsx"/"csv"/"image"/"unknown"
        """
        ext = os.path.splitext(file_path)[1].lower()
        file_type = self.FILE_TYPE_MAP.get(ext, 'unknown')
        
        logger.debug(f"文件类型判断: {file_path} -> {file_type}")
        return file_type
    
    def cleanup(self, file_path: str):
        """
        清理临时文件
        
        Args:
            file_path: 要清理的文件路径
        """
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"临时文件已清理: {file_path}")
            else:
                logger.debug(f"文件不存在，跳过清理: {file_path}")
        except Exception as e:
            logger.warning(f"清理临时文件失败: {file_path}, 错误: {e}")
    
    def get_filename_from_path(self, file_path: str) -> str:
        """
        从文件路径获取原始文件名
        
        Args:
            file_path: 文件路径
            
        Returns:
            文件名
        """
        return os.path.basename(file_path)
