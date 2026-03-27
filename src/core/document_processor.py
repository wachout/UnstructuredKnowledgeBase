"""
文档处理主管道

负责文档解析、文本分块、向量化和入库的完整流程
"""

import base64
import json
import os
import re
import uuid
from typing import Optional

import requests

from config import Config
from storage import get_es_store, get_milvus_store, get_redis_store
from llm import EmbeddingClient, MultimodalClient
from utils.logger import get_logger

from core.file_handler import FileHandler
logger = get_logger(__name__)


class DocumentProcessor:
    """文档处理器，封装完整的文档处理流程"""
    
    def __init__(self):
        """初始化各存储和 LLM 客户端实例"""
        # 存储客户端
        self.es_store = get_es_store()
        self.milvus_store = get_milvus_store()
        self.redis_store = get_redis_store()
        
        # LLM 客户端
        self.embedding_client = EmbeddingClient()
        self.multimodal_client = MultimodalClient()
        
        logger.info("DocumentProcessor 初始化完成")
    
    def process(self, kb_id: str, doc_id: str, file_path: str, filename: str) -> dict:
        """
        主处理流程
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            file_path: 文件路径
            filename: 原始文件名
            
        Returns:
            处理结果统计
        """
        try:
            logger.info(f"开始处理文档: {filename} (doc_id={doc_id})")
            
            # 1. 更新 Redis 文档状态为 "processing"
            self.redis_store.update_doc_status(kb_id, doc_id, "processing")
            
            # 2. 判断文件类型
            
            file_handler = FileHandler()
            file_type = file_handler.get_file_type(file_path)
            logger.info(f"文件类型: {file_type}")
            
            # 3. 调用对应解析器提取文本
            full_text = self._parse_document(file_path, file_type)
            
            if not full_text or not full_text.strip():
                logger.warning(f"文档内容为空: {filename}")
                self.redis_store.update_doc_status(kb_id, doc_id, "completed")
                return {
                    "doc_id": doc_id,
                    "filename": filename,
                    "file_type": file_type,
                    "chunks_count": 0,
                    "es_indexed": 0,
                    "milvus_indexed": 0,
                    "status": "completed",
                    "message": "文档内容为空"
                }
            
            # 4. 文本分块
            chunks = self._chunk_text(full_text)
            logger.info(f"文本分块完成，共 {len(chunks)} 个块")
            
            # 5. 调用 embedding 生成向量
            vectors = self.embedding_client.embed_batch(chunks)
            logger.info(f"向量化完成，共 {len(vectors)} 个向量")
            
            # 6. 准备 chunks 数据
            chunk_data_list = []
            for i, (content, vector) in enumerate(zip(chunks, vectors)):
                chunk_id = f"chunk_{i:04d}"
                chunk_data_list.append({
                    "chunk_id": chunk_id,
                    "content": content,
                    "vector": vector,
                    "metadata": {
                        "filename": filename,
                        "chunk_index": i,
                        "total_chunks": len(chunks)
                    }
                })
            
            # 7. 确保 ES 索引存在
            self.es_store.ensure_index()
            
            # 8. 写入 ES（全文块）
            es_indexed = self.es_store.bulk_index(kb_id, doc_id, chunk_data_list)
            logger.info(f"ES 写入完成，成功 {es_indexed} 条")
            
            # 9. 写入 Milvus（向量块，如启用）
            milvus_indexed = 0
            if Config.MILVUS_FLAG:
                self.milvus_store.ensure_collection(kb_id)
                milvus_indexed = self.milvus_store.insert(kb_id, doc_id, chunk_data_list)
                logger.info(f"Milvus 写入完成，成功 {milvus_indexed} 条")
            
            # 10. 条件调用 LightRAG 生成图谱（如 NEO4J_FLAG=True）
            if Config.NEO4J_FLAG:
                try:
                    from rag.lightrag_engine import LightRAGEngine
                    engine = LightRAGEngine()
                    engine.process_document(kb_id, doc_id, full_text)
                    logger.info("LightRAG 图谱生成完成")
                except Exception as e:
                    logger.warning(f"LightRAG 处理失败（非致命错误）: {e}")
            
            # 11. 更新 Redis 文档状态为 "completed"
            self.redis_store.update_doc_status(kb_id, doc_id, "completed")
            
            # 12. 更新知识库文档计数
            self.redis_store.incr_doc_count(kb_id)
            
            result = {
                "doc_id": doc_id,
                "filename": filename,
                "file_type": file_type,
                "chunks_count": len(chunks),
                "es_indexed": es_indexed,
                "milvus_indexed": milvus_indexed,
                "status": "completed"
            }
            
            logger.info(f"文档处理完成: {result}")
            return result
            
        except Exception as e:
            logger.error(f"文档处理失败: {filename}, 错误: {e}")
            
            # 更新 Redis 状态为 "failed"
            try:
                self.redis_store.update_doc_status(kb_id, doc_id, "failed")
            except Exception as redis_error:
                logger.error(f"更新 Redis 状态失败: {redis_error}")
            
            raise
    
    def process_text(self, kb_id: str, doc_id: str, text_content: str, source_name: str = "text_input") -> dict:
        """
        处理纯文本内容（跳过文件解析步骤）
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            text_content: 文本内容
            source_name: 来源名称，作为 filename 使用
            
        Returns:
            处理结果统计
        """
        try:
            logger.info(f"开始处理文本内容: {source_name} (doc_id={doc_id})")
            
            # 1. 更新 Redis 文档状态为 "processing"
            self.redis_store.update_doc_status(kb_id, doc_id, "processing")
            
            # 2. 直接使用传入的文本内容（跳过文件解析）
            full_text = text_content
            
            if not full_text or not full_text.strip():
                logger.warning(f"文本内容为空: {source_name}")
                self.redis_store.update_doc_status(kb_id, doc_id, "completed")
                return {
                    "doc_id": doc_id,
                    "filename": source_name,
                    "file_type": "text",
                    "chunks_count": 0,
                    "es_indexed": 0,
                    "milvus_indexed": 0,
                    "status": "completed",
                    "message": "文本内容为空"
                }
            
            # 3. 文本分块
            chunks = self._chunk_text(full_text)
            logger.info(f"文本分块完成，共 {len(chunks)} 个块")
            
            # 4. 调用 embedding 生成向量
            vectors = self.embedding_client.embed_batch(chunks)
            logger.info(f"向量化完成，共 {len(vectors)} 个向量")
            
            # 5. 准备 chunks 数据
            chunk_data_list = []
            for i, (content, vector) in enumerate(zip(chunks, vectors)):
                chunk_id = f"chunk_{i:04d}"
                chunk_data_list.append({
                    "chunk_id": chunk_id,
                    "content": content,
                    "vector": vector,
                    "metadata": {
                        "filename": source_name,
                        "chunk_index": i,
                        "total_chunks": len(chunks)
                    }
                })
            
            # 6. 确保 ES 索引存在
            self.es_store.ensure_index()
            
            # 7. 写入 ES（全文块）
            es_indexed = self.es_store.bulk_index(kb_id, doc_id, chunk_data_list)
            logger.info(f"ES 写入完成，成功 {es_indexed} 条")
            
            # 8. 写入 Milvus（向量块，如启用）
            milvus_indexed = 0
            if Config.MILVUS_FLAG:
                self.milvus_store.ensure_collection(kb_id)
                milvus_indexed = self.milvus_store.insert(kb_id, doc_id, chunk_data_list)
                logger.info(f"Milvus 写入完成，成功 {milvus_indexed} 条")
            
            # 9. 条件调用 LightRAG 生成图谱（如 NEO4J_FLAG=True）
            if Config.NEO4J_FLAG:
                try:
                    from rag.lightrag_engine import LightRAGEngine
                    engine = LightRAGEngine()
                    engine.process_document(kb_id, doc_id, full_text)
                    logger.info("LightRAG 图谱生成完成")
                except Exception as e:
                    logger.warning(f"LightRAG 处理失败（非致命错误）: {e}")
            
            # 10. 更新 Redis 文档状态为 "completed"
            self.redis_store.update_doc_status(kb_id, doc_id, "completed")
            
            # 11. 更新知识库文档计数
            self.redis_store.incr_doc_count(kb_id)
            
            result = {
                "doc_id": doc_id,
                "filename": source_name,
                "file_type": "text",
                "chunks_count": len(chunks),
                "es_indexed": es_indexed,
                "milvus_indexed": milvus_indexed,
                "status": "completed"
            }
            
            logger.info(f"文本处理完成: {result}")
            return result
            
        except Exception as e:
            logger.error(f"文本处理失败: {source_name}, 错误: {e}")
            
            # 更新 Redis 状态为 "failed"
            try:
                self.redis_store.update_doc_status(kb_id, doc_id, "failed")
            except Exception as redis_error:
                logger.error(f"更新 Redis 状态失败: {redis_error}")
            
            raise
    
    def _parse_document(self, file_path: str, file_type: str) -> str:
        """
        根据文件类型调用对应解析器
        
        Args:
            file_path: 文件路径
            file_type: 文件类型
            
        Returns:
            提取的文本内容
        """
        parsers = {
            'pdf': self._parse_pdf,
            'docx': self._parse_docx,
            'doc': self._parse_docx,  # .doc 文件也通过外部服务解析
            'txt': self._parse_txt,
            'md': self._parse_md,
            'xlsx': self._parse_excel,
            'xls': self._parse_excel,  # .xls 文件也通过外部服务解析
            'csv': self._parse_csv,
            'image': self._parse_image
        }
        
        parser = parsers.get(file_type)
        if parser:
            return parser(file_path)
        else:
            logger.warning(f"不支持的文件类型: {file_type}")
            return ""
    
    def _call_file_service(self, api: str, param: dict) -> str:
        """
        调用外部文件转换服务
        
        Args:
            api: API 路径
            param: 请求参数
            
        Returns:
            响应文本
        """
        url = f"{Config.FILE_SERVICE_URL}:{Config.FILE_SERVICE_PORT}{api}"
        headers = {'Content-Type': 'application/json'}
        response = requests.post(url, headers=headers, data=json.dumps(param), timeout=120)
        response.raise_for_status()
        return response.text
    
    def _decode_service_response(self, response_text: str) -> tuple:
        """
        解码文件转换服务的响应
        
        Args:
            response_text: 响应文本
            
        Returns:
            (markdown_text, raw_content) 元组
        """
        _json = json.loads(response_text)
        
        # 解码 result（markdown 格式）
        result_str = _json.get("result", "")
        markdown_text = ""
        if result_str.startswith("b'") and result_str.endswith("'") and len(result_str) > 4:
            base64_data = result_str[2:-1]  # 去掉 b' 和 '
            markdown_text = base64.b64decode(base64_data).decode('utf-8')
        
        # 解码 content（原始文本）
        content_str = _json.get("content", "")
        raw_content = ""
        if content_str.startswith("b'") and content_str.endswith("'") and len(content_str) > 4:
            base64_data = content_str[2:-1]
            raw_content = base64.b64decode(base64_data).decode('utf-8')
        
        return markdown_text, raw_content
    
    def _parse_via_service(self, file_path: str) -> str:
        """
        通过外部文件转换服务解析文件
        
        Args:
            file_path: 文件路径
            
        Returns:
            提取的 Markdown 文本内容
        """
        file_name = os.path.basename(file_path)
        file_extension = os.path.splitext(file_path)[1].lower()
        
        with open(file_path, 'rb') as f:
            file_content = f.read()
        
        base64_content = base64.b64encode(file_content).decode('utf-8')
        
        param = {
            'file_name': file_name,
            'file_content_base64': base64_content,
            'file_extension': file_extension
        }
        
        response_text = self._call_file_service("/api/read_base64_file_to_base64", param)
        markdown_text, raw_content = self._decode_service_response(response_text)
       
        # print(markdown_text)
        markdown_text = self.content_list_to_json(markdown_text)
        print(markdown_text)
        # 优先使用 markdown 格式的结果，如果为空则使用原始内容
        return markdown_text if markdown_text else raw_content

    def content_list_to_json(self, content_list):
        _json = json.loads(content_list)
        _content = ""
        for item in _json:
            _type = item["type"]
            if(_type == "text"):
                _text = item["text"]
                _content = _content + _text+ "\n"
            
            elif(_type == "table"):
                _tmpt_txt = ""
                if("text" in item.keys()):
                    _text = item["text"]
                    _tmpt_txt = _tmpt_txt + _text
                if("img_path" in item.keys()):
                    url_image = URL_IMAGES + item["img_path"]
                if("table_caption" in item.keys()):
                    table_caption = item["table_caption"]
                else:
                    table_caption = []
                if("table_footnote" in item.keys()):
                    table_footnote = item["table_footnote"]
                else:
                    table_footnote = []
                if(table_caption):
                    _caption = "caption:\n"
                    for _cap in table_caption:
                        _caption = _caption + _cap + "\n"
                    _tmpt_txt = _tmpt_txt + _caption
                modified_text = ""
                if("table_body" in item.keys()):
                    table_body = item["table_body"]
                    json_table = self.convert_xml_to_json(table_body)
                    modified_text = json_table["modified_text"]
                    _tmpt_txt = _tmpt_txt + "表格的Json格式：\n" + modified_text
                    _tmpt_txt = _tmpt_txt + "表格：\n" + table_body + "\n"
                    _tmpt_txt = _tmpt_txt + "表格的图片显示：\n" + url_image + "\n"
                if(table_footnote):
                    _footnote = "table footnote:\n"
                    for _foot in table_footnote:
                        _footnote = _footnote + _foot + "\n"
                    _tmpt_txt = _tmpt_txt + _footnote
                _content = _content + _tmpt_txt
                    
        return _content

    def convert_xml_to_json(self, content):
        all_tables_data = []
        
        def replacer(match):
            """
            This function is called for each <html>...</html> match.
            It converts the table to JSON, adds it to our master list,
            and returns the JSON string for replacement.
            """
            html_block = match.group(0)
            table_data = self.convert_html_table_to_json(html_block)
            if table_data:
                all_tables_data.extend(table_data)
                # Return a compact JSON string for in-place replacement
                return json.dumps(table_data, ensure_ascii=False)
            # If no table is found, return the original block
            return html_block
        
        modified_text = re.sub('<html>.*?</html>', replacer, content, flags=re.DOTALL)
        
        final_output = {
            "combined_json_tables": all_tables_data,
            "modified_text": modified_text
        }
        return final_output

    def convert_html_table_to_json(self, html):
        """
        Parses an HTML string, extracts the first table, and converts it to a JSON array of objects.
        The first row of the table is assumed to be the header.
        """
        soup = BeautifulSoup(html, 'html.parser')
        table = soup.find('table')
        if not table:
            # Return an empty list instead of a JSON string
            return []
    
        # Find all rows, then get the header from the first row
        rows = table.find_all('tr')
        if not rows:
            return []
        
        headers = [header.text.strip() for header in rows[0].find_all('td')]
        
        data = []
        # Process the rest of the rows
        for row in rows[1:]:
            cells = row.find_all('td')
            if len(cells) == len(headers):  # Ensure row is not malformed
                row_data = {headers[i]: cells[i].text.strip() for i in range(len(headers))}
                data.append(row_data)
        return data
    
    def _parse_pdf(self, file_path: str) -> str:
        """
        通过外部服务将 PDF 转为 Markdown
        
        Args:
            file_path: PDF 文件路径
            
        Returns:
            提取的文本内容
        """
        try:
            content = self._parse_via_service(file_path)
            logger.debug(f"PDF 解析完成（外部服务），文本长度: {len(content)}")
            return content
        except Exception as e:
            logger.warning(f"外部服务解析 PDF 失败: {e}，尝试本地 fallback")
            return self._parse_pdf_fallback(file_path)
    
    def _parse_pdf_fallback(self, file_path: str) -> str:
        """
        使用 PyPDF2 作为 PDF 解析的 fallback
        
        Args:
            file_path: PDF 文件路径
            
        Returns:
            提取的文本内容
        """
        try:
            import PyPDF2
            
            text_content = []
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_content.append(page_text)
            
            return "\n\n".join(text_content)
            
        except Exception as e:
            logger.error(f"PyPDF2 解析 PDF 失败: {e}")
            raise
    
    def _parse_docx(self, file_path: str) -> str:
        """
        通过外部服务将 Word 文档转为 Markdown
        
        Args:
            file_path: Word 文件路径（.doc 或 .docx）
            
        Returns:
            提取的文本内容
        """
        try:
            content = self._parse_via_service(file_path)
            logger.debug(f"Word 解析完成（外部服务），文本长度: {len(content)}")
            return content
        except Exception as e:
            logger.warning(f"外部服务解析 Word 失败: {e}，尝试本地 fallback")
            return self._parse_docx_fallback(file_path)
    
    def _parse_docx_fallback(self, file_path: str) -> str:
        """
        使用 python-docx 作为 DOCX 解析的 fallback
        
        Args:
            file_path: DOCX 文件路径
            
        Returns:
            提取的文本内容
        """
        try:
            from docx import Document
            
            doc = Document(file_path)
            text_content = []
            
            for para in doc.paragraphs:
                if para.text.strip():
                    text_content.append(para.text)
            
            return "\n\n".join(text_content)
            
        except Exception as e:
            logger.error(f"python-docx 解析 DOCX 失败: {e}")
            raise
    
    def _parse_txt(self, file_path: str) -> str:
        """
        直接读取文本文件
        
        Args:
            file_path: 文本文件路径
            
        Returns:
            文件内容
        """
        try:
            # 尝试多种编码
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        content = f.read()
                    logger.debug(f"TXT 读取完成，编码: {encoding}，长度: {len(content)}")
                    return content
                except UnicodeDecodeError:
                    continue
            
            # 如果所有编码都失败，使用 errors='ignore'
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
                
        except Exception as e:
            logger.error(f"读取文本文件失败: {e}")
            raise
    
    def _parse_md(self, file_path: str) -> str:
        """
        直接读取 Markdown 文件
        
        Args:
            file_path: Markdown 文件路径
            
        Returns:
            文件内容
        """
        return self._parse_txt(file_path)
    
    def _parse_excel(self, file_path: str) -> str:
        """
        通过外部服务将 Excel 转为 Markdown
        
        Args:
            file_path: Excel 文件路径（.xls 或 .xlsx）
            
        Returns:
            提取的文本内容
        """
        try:
            content = self._parse_via_service(file_path)
            logger.debug(f"Excel 解析完成（外部服务），文本长度: {len(content)}")
            return content
        except Exception as e:
            logger.warning(f"外部服务解析 Excel 失败: {e}，尝试本地 fallback")
            return self._parse_excel_fallback(file_path)
    
    def _parse_excel_fallback(self, file_path: str) -> str:
        """
        使用 pandas 作为 Excel 解析的 fallback
        
        Args:
            file_path: Excel 文件路径
            
        Returns:
            提取的文本内容
        """
        try:
            import pandas as pd
            
            # 读取所有 sheet
            excel_file = pd.ExcelFile(file_path)
            all_text = []
            
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(excel_file, sheet_name=sheet_name)
                
                # 添加 sheet 标题
                all_text.append(f"## Sheet: {sheet_name}")
                
                # 转换为文本
                sheet_text = df.to_string(index=False)
                all_text.append(sheet_text)
            
            content = "\n\n".join(all_text)
            logger.debug(f"Excel 解析完成（pandas），共 {len(excel_file.sheet_names)} 个 sheet，长度: {len(content)}")
            return content
            
        except Exception as e:
            logger.error(f"pandas 解析 Excel 失败: {e}")
            raise
    
    def _parse_csv(self, file_path: str) -> str:
        """
        使用 pandas 解析 CSV
        
        Args:
            file_path: CSV 文件路径
            
        Returns:
            提取的文本内容
        """
        try:
            import pandas as pd
            
            # 尝试多种编码
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    content = df.to_string(index=False)
                    logger.debug(f"CSV 解析完成，编码: {encoding}，长度: {len(content)}")
                    return content
                except UnicodeDecodeError:
                    continue
            
            # 如果所有编码都失败
            df = pd.read_csv(file_path, encoding='utf-8', errors='ignore')
            return df.to_string(index=False)
            
        except Exception as e:
            logger.error(f"解析 CSV 失败: {e}")
            raise
    
    def _parse_image(self, file_path: str) -> str:
        """
        调用多模态模型提取文本
        
        Args:
            file_path: 图片文件路径
            
        Returns:
            提取的文本内容
        """
        try:
            content = self.multimodal_client.analyze_image(
                image_path=file_path,
                prompt="请详细描述这张图片的所有内容，包括所有可见的文字信息。如果是文档截图，请提取所有文字。"
            )
            
            logger.debug(f"图片解析完成，内容长度: {len(content)}")
            return content
            
        except Exception as e:
            logger.error(f"解析图片失败: {e}")
            raise
    
    def _chunk_text(self, text: str, chunk_size: int = 512, overlap: int = 64) -> list:
        """
        文本分块，按字符数分割，在句子边界切分
        
        Args:
            text: 原始文本
            chunk_size: 每个块的目标大小（字符数）
            overlap: 块之间的重叠大小
            
        Returns:
            分块后的文本列表
        """
        if not text or len(text) <= chunk_size:
            return [text] if text else []
        
        # 句子分隔符
        sentence_endings = r'[。！？.!?\n]+'
        
        # 按句子分割
        sentences = re.split(f'({sentence_endings})', text)
        
        # 重新组合句子（保留分隔符）
        combined_sentences = []
        i = 0
        while i < len(sentences):
            sentence = sentences[i]
            # 如果下一个是分隔符，合并
            if i + 1 < len(sentences) and re.match(sentence_endings, sentences[i + 1]):
                sentence += sentences[i + 1]
                i += 2
            else:
                i += 1
            
            if sentence.strip():
                combined_sentences.append(sentence)
        
        # 构建块
        chunks = []
        current_chunk = ""
        
        for sentence in combined_sentences:
            # 如果当前句子本身超过 chunk_size，需要强制切分
            if len(sentence) > chunk_size:
                # 先保存当前块
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                # 强制按字符切分长句
                for j in range(0, len(sentence), chunk_size - overlap):
                    chunk_piece = sentence[j:j + chunk_size]
                    if chunk_piece.strip():
                        chunks.append(chunk_piece.strip())
                
                current_chunk = ""
                continue
            
            # 如果加上当前句子会超出限制
            if len(current_chunk) + len(sentence) > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                # 重叠处理：取上一块的末尾部分
                if overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
                    current_chunk = overlap_text + sentence
                else:
                    current_chunk = sentence
            else:
                current_chunk += sentence
        
        # 保存最后一块
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
