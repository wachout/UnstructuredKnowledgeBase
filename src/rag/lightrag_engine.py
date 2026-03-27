"""
LightRAG 图谱生成引擎

使用 LLM 进行实体/关系抽取，并将结果存入 Neo4j 图数据库
"""

import json
import re
from typing import Dict, List, Optional, Tuple

from config import Config
from llm.chat import ChatClient
from storage.neo4j_store import get_neo4j_store
from utils.logger import get_logger

logger = get_logger(__name__)


def _build_extraction_prompt(entity_types: list) -> str:
    """
    根据配置的实体类型构建抽取 prompt
    
    Args:
        entity_types: 实体类型列表，如 ["人", "组织", "地点", ...]
        
    Returns:
        构建好的 system prompt
    """
    types_str = "、".join(entity_types)
    
    return f"""你是一个专业的知识图谱构建专家。你的任务是从给定的文本中抽取实体和关系。

请仔细阅读文本，识别出所有重要的实体及其之间的关系。

## 实体类型
基础类型（包括但不限于）：{types_str}

维度类型（固定）：
- TimePeriod: 时间实体（如 "2024年"、"第一季度"、"3月份"）
- Region: 空间/地域实体（如 "西安市"、"陕西省"、"东北地区"）
- Metric: 指标实体（如 "投资额10亿"、"工期3年"、"产能100万吨"）
- Attribute: 属性实体（如 "已完工"、"在建"、"规划中"）

## 维度信息抽取
对于每个实体，请额外提取以下维度信息（如果存在）：
- time: 相关时间信息（如：2024年、第一季度、上半年）
- space: 相关空间信息（如：西安市、陕西省、华东地区）
- metrics: 相关指标（如：投资额10亿、工期3年、产能100万吨）
- attributes: 相关属性（如：已完工、在建、规划中、运营中）

## 输出格式
请以 JSON 格式输出结果：
{{
  "entities": [
    {{
      "name": "实体名称",
      "type": "实体类型",
      "description": "实体描述（简短）",
      "dimensions": {{
        "time": "相关时间信息，无则留空",
        "space": "相关空间信息，无则留空",
        "metrics": ["指标1", "指标2"],
        "attributes": ["属性1", "属性2"]
      }}
    }}
  ],
  "relations": [
    {{"source": "源实体名称", "target": "目标实体名称", "relation": "关系类型", "description": "关系描述（简短）"}}
  ]
}}

## 注意事项
1. 实体名称要精确，使用原文中的名称
2. 关系类型要简洁明确，如：属于、创建、位于、参与、管理、合作、发生于、位于等
3. 对于明确的时间、空间、指标信息，也单独抽取为独立的实体节点（type=TimePeriod/Region/Metric），并与关联的实体建立关系
4. 如果某个维度没有信息，对于字符串类型留空字符串""，对于数组类型留空数组[]
5. 只输出 JSON，不要有其他文字

## 示例
输入文本："西安市长安区2024年启动的地铁二号线延长工程，总投资约60亿元，计划工期4年，目前处于在建状态。"
期望输出：
{{
  "entities": [
    {{
      "name": "地铁二号线延长工程",
      "type": "Event",
      "description": "西安市地铁二号线延长建设项目",
      "dimensions": {{
        "time": "2024年",
        "space": "西安市长安区",
        "metrics": ["总投资60亿元", "工期4年"],
        "attributes": ["在建"]
      }}
    }},
    {{
      "name": "2024年",
      "type": "TimePeriod",
      "description": "项目启动时间",
      "dimensions": {{"time": "", "space": "", "metrics": [], "attributes": []}}
    }},
    {{
      "name": "西安市长安区",
      "type": "Region",
      "description": "项目所在地区",
      "dimensions": {{"time": "", "space": "", "metrics": [], "attributes": []}}
    }},
    {{
      "name": "总投资60亿元",
      "type": "Metric",
      "description": "项目投资指标",
      "dimensions": {{"time": "", "space": "", "metrics": [], "attributes": []}}
    }}
  ],
  "relations": [
    {{"source": "地铁二号线延长工程", "target": "2024年", "relation": "启动于", "description": "项目启动时间"}},
    {{"source": "地铁二号线延长工程", "target": "西安市长安区", "relation": "位于", "description": "项目所在地"}},
    {{"source": "地铁二号线延长工程", "target": "总投资60亿元", "relation": "投资额", "description": "项目总投资"}}
  ]
}}"""


# 实体提取的 System Prompt（用于查询）
ENTITY_EXTRACTION_PROMPT = """你是一个实体识别专家。请从用户的查询中识别出关键实体。

请以 JSON 格式输出结果：
{
  "entities": ["实体1", "实体2"]
}

只输出 JSON，不要有其他文字。如果没有识别到实体，返回空数组。"""


def _build_query_info_prompt(entity_types: list) -> str:
    """
    根据配置的实体类型构建查询信息抽取 prompt
    
    Args:
        entity_types: 实体类型列表
        
    Returns:
        构建好的 system prompt
    """
    types_str = "、".join(entity_types)
    
    return f"""你是一个查询分析专家。请分析用户的查询，提取其中的实体和维度信息。

## 任务
1. 提取查询中的具体实体名称（实体类型包括：{types_str}）
2. 提取查询中的维度限定：
   - time: 时间限定（如：2024年、上半年、第一季度）
   - space: 空间限定（如：西安、陕西省、华东地区）
   - metrics: 指标限定（如：投资额超10亿、产能最大）
   - attributes: 属性限定（如：在建、已完工、进度状态）
3. 判断查询模式：
   - entity: 用户在问具体实体
   - dimension: 用户在问某个维度/类别（没有指明具体实体）
   - mixed: 既有实体又有维度限定

## 输出格式
请以 JSON 格式输出：
{{
    "entities": ["实体名1", "实体名2"],
    "dimensions": {{
        "time": "时间限定，无则留空",
        "space": "空间限定，无则留空",
        "metrics": ["指标限定1"],
        "attributes": ["属性限定1"]
    }},
    "query_mode": "entity | dimension | mixed"
}}

## 示例
用户查询："2024年有哪些重大项目？"
输出：
{{
    "entities": [],
    "dimensions": {{
        "time": "2024年",
        "space": "",
        "metrics": [],
        "attributes": []
    }},
    "query_mode": "dimension"
}}

用户查询："投资额超过10亿的工程"
输出：
{{
    "entities": [],
    "dimensions": {{
        "time": "",
        "space": "",
        "metrics": ["投资额超过10亿"],
        "attributes": []
    }},
    "query_mode": "dimension"
}}

用户查询："西安地区的建设项目"
输出：
{{
    "entities": [],
    "dimensions": {{
        "time": "",
        "space": "西安",
        "metrics": [],
        "attributes": []
    }},
    "query_mode": "dimension"
}}

用户查询："所有项目的进度状态"
输出：
{{
    "entities": [],
    "dimensions": {{
        "time": "",
        "space": "",
        "metrics": [],
        "attributes": ["进度状态"]
    }},
    "query_mode": "dimension"
}}

用户查询："地铁二号线项目的2024年进度"
输出：
{{
    "entities": ["地铁二号线项目"],
    "dimensions": {{
        "time": "2024年",
        "space": "",
        "metrics": [],
        "attributes": ["进度"]
    }},
    "query_mode": "mixed"
}}

只输出 JSON，不要有其他文字。"""


class LightRAGEngine:
    """LightRAG 图谱生成引擎"""
    
    def __init__(self):
        """
        初始化 LightRAGEngine
        
        - 初始化 ChatClient 用于 LLM 调用
        - 通过 get_neo4j_store() 获取 Neo4jStore 实例
        - 检查 Config.NEO4J_FLAG，如果为 False 则标记为禁用
        """
        self.enabled = Config.NEO4J_FLAG
        self.chat_client = None
        self.neo4j_store = None
        
        if self.enabled:
            try:
                self.chat_client = ChatClient()
                self.neo4j_store = get_neo4j_store()
                
                # 二次检查 neo4j_store 是否真正启用
                if not self.neo4j_store.enabled:
                    logger.warning("Neo4jStore 连接失败，LightRAGEngine 将被禁用")
                    self.enabled = False
                else:
                    logger.info("LightRAGEngine 初始化完成")
            except Exception as e:
                logger.error(f"LightRAGEngine 初始化失败: {e}")
                self.enabled = False
        else:
            logger.info("LightRAGEngine 被 NEO4J_FLAG 禁用")
    
    def process_document(self, kb_id: str, doc_id: str, text: str) -> Dict:
        """
        处理文档，抽取实体和关系并存入 Neo4j
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            text: 文档文本内容
            
        Returns:
            处理统计信息 {entity_count, relation_count, status}
        """
        if not self.enabled:
            logger.debug("LightRAGEngine 已禁用，跳过文档处理")
            return {
                "entity_count": 0,
                "relation_count": 0,
                "status": "disabled"
            }
        
        if not text or not text.strip():
            logger.warning(f"文档 {doc_id} 内容为空，跳过处理")
            return {
                "entity_count": 0,
                "relation_count": 0,
                "status": "empty_content"
            }
        
        try:
            logger.info(f"开始处理文档 {doc_id}，文本长度: {len(text)}")
            
            # 1. 将长文本按段落分块
            chunks = self._split_text(text, chunk_size=2000)
            logger.debug(f"文本分割为 {len(chunks)} 个块")
            
            # 2. 对每个文本块抽取实体和关系，同时记录 chunk 信息
            all_entities = []  # 每个元素为 (entity_dict, chunk_index)
            all_relations = []  # 每个元素为 (relation_dict, chunk_index)
            
            for chunk_index, chunk in enumerate(chunks):
                try:
                    result = self._extract_entities_and_relations(chunk)
                    # 记录每个实体/关系来自哪个 chunk
                    for entity in result.get("entities", []):
                        all_entities.append((entity, chunk_index))
                    for relation in result.get("relations", []):
                        all_relations.append((relation, chunk_index))
                    logger.debug(f"块 {chunk_index+1}/{len(chunks)} 抽取完成: "
                               f"{len(result.get('entities', []))} 实体, "
                               f"{len(result.get('relations', []))} 关系")
                except Exception as e:
                    logger.warning(f"块 {chunk_index+1} 抽取失败: {e}，跳过")
                    continue
            
            # 3. 去重合并（在内存中合并同名同类型的实体，保留 chunk 信息）
            entities, relations = self._deduplicate_with_chunks(all_entities, all_relations)
            logger.info(f"去重后: {len(entities)} 实体, {len(relations)} 关系")
            
            # 4. 写入 Neo4j，传入 chunk 信息
            self._save_to_neo4j(kb_id, doc_id, entities, relations, chunks)
            
            logger.info(f"文档 {doc_id} 处理完成: "
                       f"{len(entities)} 实体, {len(relations)} 关系")
            
            return {
                "entity_count": len(entities),
                "relation_count": len(relations),
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"处理文档 {doc_id} 失败: {e}")
            return {
                "entity_count": 0,
                "relation_count": 0,
                "status": "error",
                "error": str(e)
            }
    
    def _split_text(self, text: str, chunk_size: int = 2000) -> List[str]:
        """
        将长文本分割为较小的块
        
        Args:
            text: 原始文本
            chunk_size: 每块大约字符数
            
        Returns:
            文本块列表
        """
        # 按段落分割
        paragraphs = re.split(r'\n\s*\n', text)
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # 如果当前段落本身就很长，进一步分割
            if len(para) > chunk_size:
                # 先保存当前累积的块
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                
                # 按句子分割长段落
                sentences = re.split(r'([。！？.!?])', para)
                temp_chunk = ""
                for i in range(0, len(sentences)-1, 2):
                    sentence = sentences[i] + (sentences[i+1] if i+1 < len(sentences) else "")
                    if len(temp_chunk) + len(sentence) > chunk_size:
                        if temp_chunk:
                            chunks.append(temp_chunk.strip())
                        temp_chunk = sentence
                    else:
                        temp_chunk += sentence
                if temp_chunk:
                    chunks.append(temp_chunk.strip())
            else:
                # 累积段落直到达到块大小
                if len(current_chunk) + len(para) > chunk_size:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = para
                else:
                    current_chunk += "\n\n" + para if current_chunk else para
        
        # 添加最后的块
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        # 如果没有分割成功，返回原文
        if not chunks:
            chunks = [text]
        
        return chunks
    
    def _extract_entities_and_relations(self, text: str) -> Dict:
        """
        使用 LLM 从文本中抽取实体和关系
        
        Args:
            text: 输入文本
            
        Returns:
            抽取结果 {entities: [...], relations: [...]}
        """
        # 使用配置的实体类型动态构建 prompt
        extraction_prompt = _build_extraction_prompt(Config.ENTITY_TYPES)
        
        messages = [
            {"role": "system", "content": extraction_prompt},
            {"role": "user", "content": f"请从以下文本中抽取实体和关系：\n\n{text}"}
        ]
        
        try:
            response = self.chat_client.chat(
                messages=messages,
                temperature=0.1,  # 低温度以获得更稳定的输出
                max_tokens=4096
            )
            
            # 解析 JSON 响应
            result = self._parse_json_response(response)
            return result
            
        except Exception as e:
            logger.error(f"LLM 实体抽取失败: {e}")
            raise
    
    def _parse_json_response(self, response: str) -> Dict:
        """
        健壮地解析 LLM 输出的 JSON
        
        处理各种可能的格式：
        - 纯 JSON
        - Markdown 代码块包裹的 JSON
        - 带有额外文字的 JSON
        
        Args:
            response: LLM 响应文本
            
        Returns:
            解析后的字典
        """
        if not response:
            return {"entities": [], "relations": []}
        
        # 尝试直接解析
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        
        # 尝试提取 markdown 代码块中的 JSON
        code_block_pattern = r'```(?:json)?\s*([\s\S]*?)```'
        matches = re.findall(code_block_pattern, response)
        for match in matches:
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue
        
        # 尝试找到 JSON 对象
        json_pattern = r'\{[\s\S]*\}'
        matches = re.findall(json_pattern, response)
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue
        
        # 解析失败，返回空结果
        logger.warning(f"无法解析 LLM 响应为 JSON: {response[:200]}...")
        return {"entities": [], "relations": []}
    
    def _deduplicate(self, all_entities: List[Dict], 
                     all_relations: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        去重实体和关系（旧版，保留向后兼容）
        
        Args:
            all_entities: 所有实体列表
            all_relations: 所有关系列表
            
        Returns:
            去重后的 (实体列表, 关系列表)
        """
        # 实体按 (name, type) 去重
        entity_map = {}
        for entity in all_entities:
            name = entity.get("name", "").strip()
            entity_type = entity.get("type", "Other").strip()
            
            if not name:
                continue
            
            key = (name.lower(), entity_type.lower())
            if key not in entity_map:
                entity_map[key] = {
                    "name": name,
                    "type": entity_type,
                    "description": entity.get("description", "")
                }
            else:
                # 合并描述（如果新的描述更长）
                existing_desc = entity_map[key].get("description", "")
                new_desc = entity.get("description", "")
                if len(new_desc) > len(existing_desc):
                    entity_map[key]["description"] = new_desc
        
        # 关系按 (source, target, relation) 去重
        relation_map = {}
        for relation in all_relations:
            source = relation.get("source", "").strip()
            target = relation.get("target", "").strip()
            rel_type = relation.get("relation", "").strip()
            
            if not source or not target or not rel_type:
                continue
            
            key = (source.lower(), target.lower(), rel_type.lower())
            if key not in relation_map:
                relation_map[key] = {
                    "source": source,
                    "target": target,
                    "relation": rel_type,
                    "description": relation.get("description", "")
                }
        
        return list(entity_map.values()), list(relation_map.values())
    
    def _deduplicate_with_chunks(self, all_entities: List[Tuple[Dict, int]], 
                                  all_relations: List[Tuple[Dict, int]]) -> Tuple[List[Dict], List[Dict]]:
        """
        去重实体和关系，同时保留 chunk 索引信息
        
        Args:
            all_entities: 所有实体列表，每个元素为 (entity_dict, chunk_index)
            all_relations: 所有关系列表，每个元素为 (relation_dict, chunk_index)
            
        Returns:
            去重后的 (实体列表, 关系列表)
            实体包含 chunk_indices 字段记录来源 chunk 索引
        """
        # 实体按 (name, type) 去重，保留所有来源 chunk
        entity_map = {}
        for entity, chunk_index in all_entities:
            name = entity.get("name", "").strip()
            entity_type = entity.get("type", "Other").strip()
            
            if not name:
                continue
            
            key = (name.lower(), entity_type.lower())
            if key not in entity_map:
                entity_map[key] = {
                    "name": name,
                    "type": entity_type,
                    "description": entity.get("description", ""),
                    "chunk_indices": [chunk_index]
                }
            else:
                # 合并描述（如果新的描述更长）
                existing_desc = entity_map[key].get("description", "")
                new_desc = entity.get("description", "")
                if len(new_desc) > len(existing_desc):
                    entity_map[key]["description"] = new_desc
                # 追加 chunk 索引（去重）
                if chunk_index not in entity_map[key]["chunk_indices"]:
                    entity_map[key]["chunk_indices"].append(chunk_index)
        
        # 关系按 (source, target, relation) 去重，保留所有来源 chunk
        relation_map = {}
        for relation, chunk_index in all_relations:
            source = relation.get("source", "").strip()
            target = relation.get("target", "").strip()
            rel_type = relation.get("relation", "").strip()
            
            if not source or not target or not rel_type:
                continue
            
            key = (source.lower(), target.lower(), rel_type.lower())
            if key not in relation_map:
                relation_map[key] = {
                    "source": source,
                    "target": target,
                    "relation": rel_type,
                    "description": relation.get("description", ""),
                    "chunk_indices": [chunk_index]
                }
            else:
                # 追加 chunk 索引（去重）
                if chunk_index not in relation_map[key]["chunk_indices"]:
                    relation_map[key]["chunk_indices"].append(chunk_index)
        
        return list(entity_map.values()), list(relation_map.values())
    
    def _save_to_neo4j(self, kb_id: str, doc_id: str, 
                       entities: List[Dict], relations: List[Dict],
                       source_text_chunks: Optional[List[str]] = None):
        """
        批量写入实体和关系到 Neo4j
        
        Args:
            kb_id: 知识库 ID
            doc_id: 文档 ID
            entities: 实体列表，每个实体可能包含 chunk_indices 和 dimensions 字段
            relations: 关系列表，每个关系可能包含 chunk_indices 字段
            source_text_chunks: 可选，原始文本块列表，用于关联来源信息
        """
        # 创建实体
        for entity in entities:
            try:
                # 提取维度信息
                dimensions = entity.get("dimensions", {})
                time_dim = dimensions.get("time", "") if isinstance(dimensions, dict) else ""
                space_dim = dimensions.get("space", "") if isinstance(dimensions, dict) else ""
                metrics_dim = dimensions.get("metrics", []) if isinstance(dimensions, dict) else []
                attrs_dim = dimensions.get("attributes", []) if isinstance(dimensions, dict) else []
                
                properties = {
                    "description": entity.get("description", ""),
                    "doc_id": doc_id,
                    # 新增维度属性
                    "time_dimension": time_dim,
                    "space_dimension": space_dim,
                    "metrics_dimension": json.dumps(metrics_dim, ensure_ascii=False) if metrics_dim else "[]",
                    "attributes_dimension": json.dumps(attrs_dim, ensure_ascii=False) if attrs_dim else "[]"
                }
                
                # 构建 source_chunk 信息
                source_chunk = None
                chunk_indices = entity.get("chunk_indices", [])
                if source_text_chunks and chunk_indices:
                    # 取第一个 chunk 作为主要来源（后续的会在 Neo4j 中追加）
                    first_chunk_idx = chunk_indices[0]
                    if 0 <= first_chunk_idx < len(source_text_chunks):
                        chunk_content = source_text_chunks[first_chunk_idx]
                        source_chunk = {
                            "doc_id": doc_id,
                            "chunk_id": f"chunk_{first_chunk_idx:03d}",
                            "content": chunk_content[:200]  # 截断到200字符
                        }
                
                self.neo4j_store.create_entity(
                    kb_id=kb_id,
                    entity_name=entity["name"],
                    entity_type=entity["type"],
                    properties=properties,
                    source_chunk=source_chunk
                )
                
                # 如果有多个 chunk，为后续的 chunk 也创建来源记录
                if source_text_chunks and len(chunk_indices) > 1:
                    for chunk_idx in chunk_indices[1:]:
                        if 0 <= chunk_idx < len(source_text_chunks):
                            additional_source = {
                                "doc_id": doc_id,
                                "chunk_id": f"chunk_{chunk_idx:03d}",
                                "content": source_text_chunks[chunk_idx][:200]
                            }
                            # 再次调用会通过 MERGE + ON MATCH 追加来源
                            self.neo4j_store.create_entity(
                                kb_id=kb_id,
                                entity_name=entity["name"],
                                entity_type=entity["type"],
                                properties=properties,
                                source_chunk=additional_source
                            )
                            
            except Exception as e:
                logger.warning(f"创建实体失败 [{entity.get('name')}]: {e}")
                continue
        
        # 创建关系
        for relation in relations:
            try:
                properties = {
                    "description": relation.get("description", ""),
                    "doc_id": doc_id
                }
                
                # 构建 source_chunk 信息
                source_chunk = None
                chunk_indices = relation.get("chunk_indices", [])
                if source_text_chunks and chunk_indices:
                    first_chunk_idx = chunk_indices[0]
                    if 0 <= first_chunk_idx < len(source_text_chunks):
                        chunk_content = source_text_chunks[first_chunk_idx]
                        source_chunk = {
                            "doc_id": doc_id,
                            "chunk_id": f"chunk_{first_chunk_idx:03d}",
                            "content": chunk_content[:200]
                        }
                
                self.neo4j_store.create_relation(
                    kb_id=kb_id,
                    source_name=relation["source"],
                    target_name=relation["target"],
                    relation_type=relation["relation"],
                    properties=properties,
                    source_chunk=source_chunk
                )
                
                # 如果有多个 chunk，为后续的 chunk 也创建来源记录
                if source_text_chunks and len(chunk_indices) > 1:
                    for chunk_idx in chunk_indices[1:]:
                        if 0 <= chunk_idx < len(source_text_chunks):
                            additional_source = {
                                "doc_id": doc_id,
                                "chunk_id": f"chunk_{chunk_idx:03d}",
                                "content": source_text_chunks[chunk_idx][:200]
                            }
                            self.neo4j_store.create_relation(
                                kb_id=kb_id,
                                source_name=relation["source"],
                                target_name=relation["target"],
                                relation_type=relation["relation"],
                                properties=properties,
                                source_chunk=additional_source
                            )
                            
            except Exception as e:
                logger.warning(f"创建关系失败 [{relation.get('source')} -> {relation.get('target')}]: {e}")
                continue
    
    def query_graph(self, kb_id: str, query: str, top_k: int = 10, top_n_entities: int = 3) -> Dict:
        """
        图谱查询方法，供 AgenticRAG 使用
        
        支持三种查询模式：
        - entity: 用户在问具体实体 → 走原有的实体搜索逻辑
        - dimension: 用户在问某个维度/类别 → 走 search_by_dimension
        - mixed: 既有实体又有维度限定 → 两种搜索都做，然后交叉过滤
        
        Args:
            kb_id: 知识库 ID
            query: 用户查询
            top_k: 每个查询实体搜索返回的候选数量
            top_n_entities: 相似度排序后选取的 Top N 实体数量，默认为 3
            
        Returns:
            查询结果 {
                entities: [...],           # Top N 实体（包含 similarity_score）
                subgraph: {...},           # 子图数据
                text_description: str,     # 文本描述
                related_chunks: [...],     # 关联的原始文本块
                ranking_info: {...},       # 排序信息
                query_info: {...},         # 查询信息（新增）
                status: str
            }
        """
        if not self.enabled:
            logger.debug("LightRAGEngine 已禁用，返回空结果")
            return {
                "entities": [],
                "subgraph": {"nodes": [], "edges": []},
                "text_description": "",
                "related_chunks": [],
                "ranking_info": {},
                "query_info": {},
                "status": "disabled"
            }
        
        try:
            # 1. 提取查询信息（实体和维度）
            query_info = self._extract_query_info(query)
            query_mode = query_info.get("query_mode", "entity")
            query_entities = query_info.get("entities", [])
            query_dimensions = query_info.get("dimensions", {})
            
            logger.info(f"查询模式: {query_mode}, 实体: {query_entities}, 维度: {query_dimensions}")
            
            all_matched_entities = []
            
            # 2. 根据查询模式选择搜索策略
            if query_mode == "dimension":
                # 纯维度查询：调用维度搜索
                dimension_results = self._search_by_dimensions(kb_id, query_dimensions, top_k * 2)
                all_matched_entities.extend(dimension_results)
                
            elif query_mode == "mixed":
                # 混合查询：先搜索实体，再用维度过滤
                # 2a. 搜索实体
                if not query_entities:
                    query_entities = self._extract_query_entities(query)
                    if not query_entities:
                        query_entities = [query]
                
                for entity_name in query_entities:
                    try:
                        results = self.neo4j_store.search_entities(
                            kb_id=kb_id,
                            query=entity_name,
                            top_k=top_k * 2
                        )
                        all_matched_entities.extend(results)
                    except Exception as e:
                        logger.warning(f"搜索实体 '{entity_name}' 失败: {e}")
                        continue
                
                # 2b. 维度搜索结果也加入
                dimension_results = self._search_by_dimensions(kb_id, query_dimensions, top_k)
                all_matched_entities.extend(dimension_results)
                
            else:
                # 实体查询（原有逻辑）
                if not query_entities:
                    query_entities = self._extract_query_entities(query)
                    if not query_entities:
                        query_entities = [query]
                
                for entity_name in query_entities:
                    try:
                        results = self.neo4j_store.search_entities(
                            kb_id=kb_id,
                            query=entity_name,
                            top_k=50
                        )
                        all_matched_entities.extend(results)
                    except Exception as e:
                        logger.warning(f"搜索实体 '{entity_name}' 失败: {e}")
                        continue
            
            # 3. 去重（按实体名称）
            seen_names = set()
            unique_entities = []
            for entity in all_matched_entities:
                name = entity.get("name", "")
                if name and name not in seen_names:
                    seen_names.add(name)
                    unique_entities.append(entity)
            
            total_candidates = len(unique_entities)
            logger.info(f"搜索到 {total_candidates} 个去重后的候选实体")
            
            # 4. 向量相似度排序，取 Top N
            if unique_entities:
                try:
                    top_entities = self._rank_entities_by_similarity(
                        query=query,
                        query_entities=query_entities if query_entities else [query],
                        matched_entities=unique_entities,
                        top_n=top_n_entities
                    )
                except Exception as e:
                    logger.warning(f"相似度排序失败，降级为原有逻辑: {e}")
                    top_entities = unique_entities[:top_n_entities]
                    for entity in top_entities:
                        entity["similarity_score"] = 0.0
            else:
                top_entities = []
            
            # 5. 用 Top N 实体搜索子图
            entity_names = [e.get("name") for e in top_entities if e.get("name")]
            subgraph = {"nodes": [], "edges": []}
            
            if entity_names:
                try:
                    subgraph = self.neo4j_store.get_subgraph(
                        kb_id=kb_id,
                        entity_names=entity_names,
                        depth=2
                    )
                except Exception as e:
                    logger.warning(f"获取子图失败: {e}")
            
            # 6. 收集关联的源文本 chunk
            related_chunks = self._collect_related_chunks(top_entities, subgraph)
            
            # 7. 将子图格式化为文本描述
            text_description = self._format_subgraph_as_text(top_entities, subgraph)
            
            # 8. 构建排序信息
            ranking_info = {
                "total_candidates": total_candidates,
                "selected_top_n": len(top_entities),
                "query_entities": query_entities
            }
            
            return {
                "entities": top_entities,
                "subgraph": subgraph,
                "text_description": text_description,
                "related_chunks": related_chunks,
                "ranking_info": ranking_info,
                "query_info": query_info,
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"图谱查询失败: {e}")
            return {
                "entities": [],
                "subgraph": {"nodes": [], "edges": []},
                "text_description": "",
                "related_chunks": [],
                "ranking_info": {},
                "query_info": {},
                "status": "error",
                "error": str(e)
            }
    
    def _search_by_dimensions(self, kb_id: str, dimensions: Dict, top_k: int = 20) -> List[Dict]:
        """
        根据维度信息搜索实体
        
        Args:
            kb_id: 知识库 ID
            dimensions: 维度信息 {time, space, metrics, attributes}
            top_k: 每个维度返回的数量
            
        Returns:
            匹配的实体列表
        """
        all_results = []
        
        # 时间维度搜索
        time_dim = dimensions.get("time", "")
        if time_dim:
            try:
                results = self.neo4j_store.search_by_dimension(
                    kb_id=kb_id,
                    dimension_type="time",
                    dimension_value=time_dim,
                    top_k=top_k
                )
                all_results.extend(results)
                logger.debug(f"时间维度搜索 '{time_dim}' 找到 {len(results)} 个实体")
            except Exception as e:
                logger.warning(f"时间维度搜索失败: {e}")
        
        # 空间维度搜索
        space_dim = dimensions.get("space", "")
        if space_dim:
            try:
                results = self.neo4j_store.search_by_dimension(
                    kb_id=kb_id,
                    dimension_type="space",
                    dimension_value=space_dim,
                    top_k=top_k
                )
                all_results.extend(results)
                logger.debug(f"空间维度搜索 '{space_dim}' 找到 {len(results)} 个实体")
            except Exception as e:
                logger.warning(f"空间维度搜索失败: {e}")
        
        # 指标维度搜索
        metrics_dim = dimensions.get("metrics", [])
        for metric in metrics_dim:
            if metric:
                try:
                    results = self.neo4j_store.search_by_dimension(
                        kb_id=kb_id,
                        dimension_type="metric",
                        dimension_value=metric,
                        top_k=top_k
                    )
                    all_results.extend(results)
                    logger.debug(f"指标维度搜索 '{metric}' 找到 {len(results)} 个实体")
                except Exception as e:
                    logger.warning(f"指标维度搜索失败: {e}")
        
        # 属性维度搜索
        attrs_dim = dimensions.get("attributes", [])
        for attr in attrs_dim:
            if attr:
                try:
                    results = self.neo4j_store.search_by_dimension(
                        kb_id=kb_id,
                        dimension_type="attribute",
                        dimension_value=attr,
                        top_k=top_k
                    )
                    all_results.extend(results)
                    logger.debug(f"属性维度搜索 '{attr}' 找到 {len(results)} 个实体")
                except Exception as e:
                    logger.warning(f"属性维度搜索失败: {e}")
        
        logger.info(f"维度搜索共找到 {len(all_results)} 个实体")
        return all_results
    
    def query_graph_by_dimension(self, kb_id: str, dimension_type: str, 
                                   dimension_value: str, top_k: int = 10) -> Dict:
        """
        按维度类别查询图谱
        
        当用户问题不是关于具体实体，而是关于某个维度类别时调用
        
        Args:
            kb_id: 知识库 ID
            dimension_type: 维度类型，"time" | "space" | "metric" | "attribute" | "type"
            dimension_value: 维度值（模糊匹配）
            top_k: 返回数量
            
        Returns:
            查询结果 {
                entities: [...],
                subgraph: {...},
                text_description: str,
                related_chunks: [...],
                dimension_info: {...},
                status: str
            }
        """
        if not self.enabled:
            logger.debug("LightRAGEngine 已禁用，返回空结果")
            return {
                "entities": [],
                "subgraph": {"nodes": [], "edges": []},
                "text_description": "",
                "related_chunks": [],
                "dimension_info": {},
                "status": "disabled"
            }
        
        try:
            # 1. 调用 neo4j_store.search_by_dimension()
            matched_entities = self.neo4j_store.search_by_dimension(
                kb_id=kb_id,
                dimension_type=dimension_type,
                dimension_value=dimension_value,
                top_k=top_k * 2  # 多取一些用于排序
            )
            
            logger.info(f"维度查询 [{dimension_type}={dimension_value}] 找到 {len(matched_entities)} 个实体")
            
            # 2. 对结果做相似度排序
            if matched_entities:
                try:
                    # 构造查询文本用于排序
                    query_text = f"{dimension_type}: {dimension_value}"
                    top_entities = self._rank_entities_by_similarity(
                        query=query_text,
                        query_entities=[dimension_value],
                        matched_entities=matched_entities,
                        top_n=min(top_k, len(matched_entities))
                    )
                except Exception as e:
                    logger.warning(f"相似度排序失败: {e}")
                    top_entities = matched_entities[:top_k]
                    for entity in top_entities:
                        entity["similarity_score"] = 0.0
            else:
                top_entities = []
            
            # 3. 取 Top N，搜索子图
            entity_names = [e.get("name") for e in top_entities[:3] if e.get("name")]
            subgraph = {"nodes": [], "edges": []}
            
            if entity_names:
                try:
                    subgraph = self.neo4j_store.get_subgraph(
                        kb_id=kb_id,
                        entity_names=entity_names,
                        depth=2
                    )
                except Exception as e:
                    logger.warning(f"获取子图失败: {e}")
            
            # 4. 收集 related_chunks
            related_chunks = self._collect_related_chunks(top_entities, subgraph)
            
            # 5. 格式化文本描述
            text_description = self._format_subgraph_as_text(top_entities, subgraph)
            
            # 6. 返回结果
            return {
                "entities": top_entities,
                "subgraph": subgraph,
                "text_description": text_description,
                "related_chunks": related_chunks,
                "dimension_info": {
                    "dimension_type": dimension_type,
                    "dimension_value": dimension_value,
                    "total_matched": len(matched_entities)
                },
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"维度查询失败: {e}")
            return {
                "entities": [],
                "subgraph": {"nodes": [], "edges": []},
                "text_description": "",
                "related_chunks": [],
                "dimension_info": {},
                "status": "error",
                "error": str(e)
            }
    
    def _rank_entities_by_similarity(self, query: str, query_entities: List[str], 
                                      matched_entities: List[Dict], top_n: int = 3) -> List[Dict]:
        """
        通过向量相似度对匹配的实体排序，返回 Top N
        
        Args:
            query: 用户原始查询
            query_entities: 从查询中提取的实体名称列表
            matched_entities: Neo4j 搜索到的所有匹配实体
            top_n: 返回前 N 个最相似的实体
            
        Returns:
            排序后的 Top N 实体列表，每个实体附加 similarity_score 字段
        """
        import numpy as np
        from llm.embedding import EmbeddingClient
        
        if not matched_entities:
            return []
        
        # 如果候选实体数量小于等于 top_n，直接返回并添加默认分数
        if len(matched_entities) <= top_n:
            logger.info(f"候选实体数量 ({len(matched_entities)}) <= top_n ({top_n})，直接返回全部")
            for entity in matched_entities:
                entity["similarity_score"] = 1.0  # 默认设置为最高分
            return matched_entities
        
        try:
            embedding_client = EmbeddingClient()
            
            # 构造查询文本（合并原始查询和提取的实体名称）
            query_text = query + " " + " ".join(query_entities)
            
            # 获取查询向量
            logger.debug(f"开始计算查询向量: {query_text[:100]}...")
            query_vector = embedding_client.embed(query_text)
            
            # 为每个实体构造更丰富的文本（名称 + 类型 + 描述）
            entity_texts = []
            for e in matched_entities:
                text_parts = [e.get("name", "")]
                if e.get("type"):
                    text_parts.append(e.get("type"))
                # 从 properties 中获取 description
                props = e.get("properties", {}) or {}
                description = props.get("description", "") or e.get("description", "")
                if description:
                    text_parts.append(description[:100])
                entity_texts.append(" ".join(text_parts))
            
            # 批量获取实体向量
            logger.debug(f"开始批量计算 {len(entity_texts)} 个实体的向量")
            entity_vectors = embedding_client.embed_batch(entity_texts)
            
            # 计算余弦相似度
            query_vec = np.array(query_vector)
            query_norm = np.linalg.norm(query_vec)
            
            similarities = []
            for i, entity_vec in enumerate(entity_vectors):
                vec = np.array(entity_vec)
                vec_norm = np.linalg.norm(vec)
                
                # 避免除零
                if query_norm > 1e-8 and vec_norm > 1e-8:
                    cos_sim = np.dot(query_vec, vec) / (query_norm * vec_norm)
                else:
                    cos_sim = 0.0
                
                similarities.append({
                    **matched_entities[i],
                    "similarity_score": float(cos_sim)
                })
            
            # 按相似度降序排序
            similarities.sort(key=lambda x: x["similarity_score"], reverse=True)
            
            # 返回 Top N
            top_results = similarities[:top_n]
            
            # 日志记录
            logger.info(f"实体相似度排序: 共 {len(matched_entities)} 个候选, 取 Top {top_n}")
            for r in top_results:
                logger.info(f"  - {r.get('name')} (type={r.get('type')}, score={r.get('similarity_score'):.4f})")
            
            return top_results
            
        except Exception as e:
            logger.error(f"向量相似度排序失败: {e}")
            raise
    
    def _collect_related_chunks(self, entities: List[Dict], subgraph: Dict) -> List[Dict]:
        """
        收集所有实体的 source_chunks，去重后返回
        
        Args:
            entities: 匹配的实体列表
            subgraph: 子图数据
            
        Returns:
            关联的原始文本块列表，每个元素包含:
            {
                "doc_id": "...",
                "chunk_id": "...",
                "content": "...",
                "from_entity": "..."
            }
        """
        related_chunks = []
        seen_chunk_ids = set()  # 用于去重
        
        # 从匹配的实体中收集
        for entity in entities:
            entity_name = entity.get("name", "")
            source_chunks = entity.get("source_chunks", [])
            
            for chunk in source_chunks:
                chunk_id = chunk.get("chunk_id", "")
                if chunk_id and chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(chunk_id)
                    related_chunks.append({
                        "doc_id": chunk.get("doc_id", ""),
                        "chunk_id": chunk_id,
                        "content": chunk.get("content", ""),
                        "from_entity": entity_name
                    })
        
        # 从子图节点中收集（可能包含额外的关联实体）
        for node in subgraph.get("nodes", []):
            entity_name = node.get("name", "")
            source_chunks = node.get("source_chunks", [])
            
            for chunk in source_chunks:
                chunk_id = chunk.get("chunk_id", "")
                if chunk_id and chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(chunk_id)
                    related_chunks.append({
                        "doc_id": chunk.get("doc_id", ""),
                        "chunk_id": chunk_id,
                        "content": chunk.get("content", ""),
                        "from_entity": entity_name
                    })
        
        logger.debug(f"收集到 {len(related_chunks)} 个关联文本块")
        return related_chunks
    
    def _extract_query_entities(self, query: str) -> List[str]:
        """
        使用 LLM 从查询中提取关键实体
        
        Args:
            query: 用户查询
            
        Returns:
            实体名称列表
        """
        messages = [
            {"role": "system", "content": ENTITY_EXTRACTION_PROMPT},
            {"role": "user", "content": query}
        ]
        
        try:
            response = self.chat_client.chat(
                messages=messages,
                temperature=0.1,
                max_tokens=256
            )
            
            result = self._parse_json_response(response)
            entities = result.get("entities", [])
            
            # 确保返回字符串列表
            return [str(e) for e in entities if e]
            
        except Exception as e:
            logger.warning(f"从查询提取实体失败: {e}")
            return []
    
    def _extract_query_info(self, query: str) -> Dict:
        """
        从查询中提取实体和维度信息
        
        用于判断查询模式（实体查询/维度查询/混合查询）
        
        Args:
            query: 用户查询
            
        Returns:
            {
                "entities": ["实体名1", "实体名2"],
                "dimensions": {
                    "time": "2024年",           # 如果有时间限定
                    "space": "西安",            # 如果有空间限定
                    "metrics": ["投资额"],      # 如果有指标限定
                    "attributes": ["在建"]      # 如果有属性限定
                },
                "query_mode": "entity" | "dimension" | "mixed"
            }
        """
        # 默认返回值
        default_result = {
            "entities": [],
            "dimensions": {
                "time": "",
                "space": "",
                "metrics": [],
                "attributes": []
            },
            "query_mode": "entity"
        }
        
        messages = [
            {"role": "system", "content": _build_query_info_prompt(Config.ENTITY_TYPES)},
            {"role": "user", "content": query}
        ]
        
        try:
            response = self.chat_client.chat(
                messages=messages,
                temperature=0.1,
                max_tokens=512
            )
            
            result = self._parse_json_response(response)
            
            if result:
                # 验证并填充必要字段
                result.setdefault("entities", [])
                result.setdefault("dimensions", default_result["dimensions"])
                result.setdefault("query_mode", "entity")
                
                # 确保 dimensions 结构完整
                dims = result.get("dimensions", {})
                dims.setdefault("time", "")
                dims.setdefault("space", "")
                dims.setdefault("metrics", [])
                dims.setdefault("attributes", [])
                result["dimensions"] = dims
                
                logger.debug(f"查询信息提取: mode={result['query_mode']}, "
                            f"entities={result['entities']}, dimensions={result['dimensions']}")
                return result
            else:
                logger.warning("查询信息提取失败，使用默认值")
                return default_result
                
        except Exception as e:
            logger.warning(f"查询信息提取异常: {e}，使用默认值")
            return default_result
    
    def _format_subgraph_as_text(self, entities: List[Dict], 
                                  subgraph: Dict) -> str:
        """
        将子图格式化为文本描述
        
        Args:
            entities: 匹配的实体列表
            subgraph: 子图数据
            
        Returns:
            文本描述
        """
        lines = []
        
        # 描述实体
        if entities:
            lines.append("【相关实体】")
            for entity in entities[:10]:
                name = entity.get("name", "未知")
                entity_type = entity.get("type", "未知类型")
                props = entity.get("properties", {})
                desc = props.get("description", "")
                
                line = f"- {name} ({entity_type})"
                if desc:
                    line += f": {desc}"
                lines.append(line)
                
                # 显示实体的关系
                relations = entity.get("relations", [])
                for rel in relations[:5]:
                    rel_type = rel.get("relation_type", "关联")
                    target = rel.get("target_name", "")
                    direction = rel.get("direction", "")
                    if target:
                        if direction == "outgoing":
                            lines.append(f"  → {rel_type} → {target}")
                        else:
                            lines.append(f"  ← {rel_type} ← {target}")
        
        # 描述子图中的额外关系
        edges = subgraph.get("edges", [])
        if edges:
            lines.append("\n【关系网络】")
            seen_edges = set()
            for edge in edges[:20]:
                source = edge.get("source", "")
                target = edge.get("target", "")
                rel_type = edge.get("type", "关联")
                
                edge_key = (source, target, rel_type)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    lines.append(f"- {source} --[{rel_type}]--> {target}")
        
        return "\n".join(lines) if lines else "未找到相关图谱信息"
    
    def delete_by_kb(self, kb_id: str) -> bool:
        """
        删除指定知识库的所有图数据
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            是否成功
        """
        if not self.enabled:
            logger.debug("LightRAGEngine 已禁用，跳过删除操作")
            return True
        
        try:
            self.neo4j_store.delete_by_kb(kb_id)
            logger.info(f"已删除知识库 {kb_id} 的所有图数据")
            return True
        except Exception as e:
            logger.error(f"删除知识库 {kb_id} 图数据失败: {e}")
            return False


# 单例实例
_lightrag_engine_instance: Optional[LightRAGEngine] = None


def get_lightrag_engine() -> LightRAGEngine:
    """获取 LightRAGEngine 单例"""
    global _lightrag_engine_instance
    if _lightrag_engine_instance is None:
        _lightrag_engine_instance = LightRAGEngine()
    return _lightrag_engine_instance
