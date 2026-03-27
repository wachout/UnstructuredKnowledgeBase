"""
Neo4j 图存储模块
提供实体和关系的存储和检索功能，受 NEO4J_FLAG 控制
支持智能体语义分解搜索
"""
import json
from typing import Optional

from config import Config
from utils.logger import get_logger


logger = get_logger(__name__)


class Neo4jStore:
    """Neo4j 图存储类，受 Config.NEO4J_FLAG 控制"""
    
    def __init__(self):
        """初始化 Neo4j driver"""
        self.enabled = Config.NEO4J_FLAG
        self.driver = None
        
        if self.enabled:
            try:
                from neo4j import GraphDatabase
                self.driver = GraphDatabase.driver(
                    Config.NEO4J_URI,
                    auth=(Config.NEO4J_USERNAME, Config.NEO4J_PASSWORD)
                )
                # 验证连接
                self.driver.verify_connectivity()
                logger.info(f"Neo4j connected at {Config.NEO4J_URI}")
            except Exception as e:
                logger.error(f"Failed to connect to Neo4j: {e}")
                self.enabled = False
                self.driver = None
        else:
            logger.info("Neo4j is disabled by NEO4J_FLAG")
    
    def create_entity(self, kb_id: str, entity_name: str, entity_type: str, 
                      properties: Optional[dict] = None, 
                      source_chunk: Optional[dict] = None) -> bool:
        """
        创建或更新实体节点（去重）
        
        使用 MERGE 按 kb_id + name + type 匹配实体，避免重复创建。
        如果实体已存在，更新属性并追加来源信息；如果不存在，创建新实体。
        
        Args:
            kb_id: 知识库 ID
            entity_name: 实体名称
            entity_type: 实体类型
            properties: 额外属性，包括：
                - description: 实体描述
                - doc_id: 文档 ID
                - time_dimension: 时间维度（字符串）
                - space_dimension: 空间维度（字符串）
                - metrics_dimension: 指标维度（JSON 字符串列表）
                - attributes_dimension: 属性维度（JSON 字符串列表）
            source_chunk: 来源 chunk 信息，dict 格式：
                {
                    "doc_id": "文档ID",
                    "chunk_id": "chunk_001",
                    "content": "原始文本片段（截断到200字符）"
                }
            
        Returns:
            是否成功
        """
        if not self.enabled:
            logger.debug("Neo4j disabled, skipping create_entity")
            return True
        
        try:
            props = properties or {}
            description = props.get("description", "")
            doc_id = props.get("doc_id", "")
            
            # 维度信息（新增）
            time_dimension = props.get("time_dimension", "")
            space_dimension = props.get("space_dimension", "")
            metrics_dimension = props.get("metrics_dimension", "[]")
            attributes_dimension = props.get("attributes_dimension", "[]")
            
            # 将 source_chunk 序列化为 JSON 字符串（Neo4j 列表只能存储基本类型）
            source_chunk_json = json.dumps(source_chunk, ensure_ascii=False) if source_chunk else None
            
            # 使用 MERGE 按 kb_id + name + type 去重
            # 新增维度属性的存储
            query = """
            MERGE (n:Entity {kb_id: $kb_id, name: $name, type: $type})
            ON CREATE SET 
                n.description = $description,
                n.doc_id = $doc_id,
                n.time_dimension = $time_dimension,
                n.space_dimension = $space_dimension,
                n.metrics_dimension = $metrics_dimension,
                n.attributes_dimension = $attributes_dimension,
                n.source_chunks = CASE WHEN $source_chunk_json IS NOT NULL THEN [$source_chunk_json] ELSE [] END,
                n.mention_count = 1,
                n.created_at = datetime()
            ON MATCH SET 
                n.description = CASE 
                    WHEN size(coalesce(n.description, '')) < size(coalesce($description, '')) 
                    THEN $description 
                    ELSE n.description 
                END,
                n.time_dimension = CASE 
                    WHEN size(coalesce(n.time_dimension, '')) < size(coalesce($time_dimension, '')) 
                    THEN $time_dimension 
                    ELSE n.time_dimension 
                END,
                n.space_dimension = CASE 
                    WHEN size(coalesce(n.space_dimension, '')) < size(coalesce($space_dimension, '')) 
                    THEN $space_dimension 
                    ELSE n.space_dimension 
                END,
                n.metrics_dimension = CASE 
                    WHEN size(coalesce(n.metrics_dimension, '[]')) < size(coalesce($metrics_dimension, '[]')) 
                    THEN $metrics_dimension 
                    ELSE n.metrics_dimension 
                END,
                n.attributes_dimension = CASE 
                    WHEN size(coalesce(n.attributes_dimension, '[]')) < size(coalesce($attributes_dimension, '[]')) 
                    THEN $attributes_dimension 
                    ELSE n.attributes_dimension 
                END,
                n.source_chunks = CASE 
                    WHEN $source_chunk_json IS NOT NULL 
                    THEN coalesce(n.source_chunks, []) + $source_chunk_json 
                    ELSE n.source_chunks 
                END,
                n.mention_count = coalesce(n.mention_count, 0) + 1,
                n.updated_at = datetime()
            RETURN n
            """
            
            with self.driver.session() as session:
                session.run(query, 
                           kb_id=kb_id, 
                           name=entity_name, 
                           type=entity_type,
                           description=description,
                           doc_id=doc_id,
                           time_dimension=time_dimension,
                           space_dimension=space_dimension,
                           metrics_dimension=metrics_dimension,
                           attributes_dimension=attributes_dimension,
                           source_chunk_json=source_chunk_json)
            
            logger.debug(f"Created/Updated entity: {entity_name} ({entity_type})")
            return True
        except Exception as e:
            logger.error(f"Failed to create entity: {e}")
            raise
    
    def create_relation(self, kb_id: str, source_name: str, target_name: str, 
                        relation_type: str, properties: Optional[dict] = None,
                        source_chunk: Optional[dict] = None) -> bool:
        """
        创建或更新关系（去重）
        
        使用 MERGE 按 source_name + target_name + relation_type + kb_id 去重。
        如果关系已存在，追加来源信息；如果不存在，创建新关系。
        
        Args:
            kb_id: 知识库 ID
            source_name: 源实体名称
            target_name: 目标实体名称
            relation_type: 关系类型
            properties: 关系属性
            source_chunk: 来源 chunk 信息，dict 格式：
                {
                    "doc_id": "文档ID",
                    "chunk_id": "chunk_001",
                    "content": "原始文本片段（截断到200字符）"
                }
            
        Returns:
            是否成功
        """
        if not self.enabled:
            logger.debug("Neo4j disabled, skipping create_relation")
            return True
        
        try:
            props = properties or {}
            description = props.get("description", "")
            doc_id = props.get("doc_id", "")
            
            # 清理关系类型（Neo4j 关系类型不能包含特殊字符）
            clean_rel_type = relation_type.replace(" ", "_").replace("-", "_").upper()
            
            # 将 source_chunk 序列化为 JSON 字符串
            source_chunk_json = json.dumps(source_chunk, ensure_ascii=False) if source_chunk else None
            
            query = f"""
            MATCH (a:Entity {{kb_id: $kb_id}})
            WHERE a.name CONTAINS $source_name
            MATCH (b:Entity {{kb_id: $kb_id}})
            WHERE b.name CONTAINS $target_name
            MERGE (a)-[r:{clean_rel_type} {{kb_id: $kb_id}}]->(b)
            ON CREATE SET 
                r.description = $description,
                r.doc_id = $doc_id,
                r.source_chunks = CASE WHEN $source_chunk_json IS NOT NULL THEN [$source_chunk_json] ELSE [] END,
                r.mention_count = 1,
                r.created_at = datetime()
            ON MATCH SET 
                r.description = CASE 
                    WHEN size(coalesce(r.description, '')) < size(coalesce($description, '')) 
                    THEN $description 
                    ELSE r.description 
                END,
                r.source_chunks = CASE 
                    WHEN $source_chunk_json IS NOT NULL 
                    THEN coalesce(r.source_chunks, []) + $source_chunk_json 
                    ELSE r.source_chunks 
                END,
                r.mention_count = coalesce(r.mention_count, 0) + 1,
                r.updated_at = datetime()
            RETURN r
            """
            
            with self.driver.session() as session:
                session.run(query, 
                           kb_id=kb_id, 
                           source_name=source_name, 
                           target_name=target_name,
                           description=description,
                           doc_id=doc_id,
                           source_chunk_json=source_chunk_json)
            
            logger.debug(f"Created/Updated relation: {source_name} -[{relation_type}]-> {target_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to create relation: {e}")
            raise
    
    def _analyze_query_with_agent(self, query: str) -> dict:
        """
        使用智能体分析查询，提取实体和主体
        
        Args:
            query: 用户查询
            
        Returns:
            包含 entities 和 subjects 的字典
        """
        try:
            from llm.chat import ChatClient
            
            chat_client = ChatClient()
            
            system_prompt = """你是一个语义分析专家。请分析用户的查询，提取以下信息：
1. entities: 查询中提到的具体实体名称（如人名、地名、组织名、项目名等）
2. subjects: 查询的主题或主体概念（如核心话题、关键概念等）

请以 JSON 格式返回，格式如下：
{
    "entities": ["实体1", "实体2", ...],
    "subjects": ["主题1", "主题2", ...]
}

注意：
- 只返回 JSON，不要其他解释文字
- 如果无法提取，返回空数组
- 实体和主题可以有重叠"""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"请分析以下查询：\n{query}"}
            ]
            
            response = chat_client.chat(messages, temperature=0.3, max_tokens=1024)
            
            # 解析 JSON 响应
            try:
                # 尝试直接解析
                result = json.loads(response)
            except json.JSONDecodeError:
                # 如果失败，尝试从文本中提取 JSON
                import re
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                else:
                    raise ValueError("无法解析智能体响应为 JSON")
            
            entities = result.get("entities", [])
            subjects = result.get("subjects", [])
            
            logger.info(f"智能体语义分析完成: entities={entities}, subjects={subjects}")
            return {
                "entities": entities,
                "subjects": subjects,
                "original_query": query
            }
            
        except Exception as e:
            logger.warning(f"智能体分析失败，将使用原始查询: {e}")
            # 降级到原始查询
            return {
                "entities": [query],
                "subjects": [query],
                "original_query": query
            }
    
    def search_entities(self, kb_id: str, query: str, top_k: int = 10, use_agent: bool = True) -> list[dict]:
        """
        模糊搜索实体，返回实体及其一跳关系
        支持智能体语义分解
        
        Args:
            kb_id: 知识库 ID
            query: 搜索关键词
            top_k: 返回结果数量
            use_agent: 是否使用智能体进行语义分解
            
        Returns:
            实体列表，包含实体信息、关系和 source_chunks
        """
        if not self.enabled:
            logger.debug("Neo4j disabled, returning empty results")
            return []
        
        try:
            # 使用智能体分析查询
            if use_agent:
                analysis = self._analyze_query_with_agent(query)
                search_terms = analysis["entities"] + analysis["subjects"]
                # 去重并保持顺序
                seen = set()
                unique_terms = []
                for term in search_terms:
                    if term and term not in seen:
                        seen.add(term)
                        unique_terms.append(term)
                logger.info(f"使用智能体分析结果搜索: {unique_terms}")
            else:
                unique_terms = [query]
            
            all_results = []
            seen_entities = set()
            
            # 对每个搜索词进行搜索
            for term in unique_terms:
                cypher = """
                MATCH (n:Entity {kb_id: $kb_id})
                WHERE n.name CONTAINS $search_term
                OPTIONAL MATCH (n)-[r]-(m:Entity {kb_id: $kb_id})
                WITH n, collect(DISTINCT {
                    relation_type: type(r),
                    target_name: m.name,
                    target_type: m.type,
                    direction: CASE WHEN startNode(r) = n THEN 'outgoing' ELSE 'incoming' END
                }) as relations
                RETURN n.name as name, n.type as type, properties(n) as properties, 
                       n.source_chunks as source_chunks, relations
                LIMIT $top_k
                """
                
                with self.driver.session() as session:
                    result = session.run(cypher, {
                        "kb_id": kb_id,
                        "search_term": term,
                        "top_k": top_k
                    })
                    for record in result:
                        entity_name = record["name"]
                        # 去重
                        if entity_name not in seen_entities:
                            seen_entities.add(entity_name)
                            
                            # 解析 source_chunks（JSON 字符串列表 -> dict 列表）
                            source_chunks_raw = record["source_chunks"] or []
                            source_chunks = []
                            for chunk_json in source_chunks_raw:
                                try:
                                    if isinstance(chunk_json, str):
                                        chunk = json.loads(chunk_json)
                                        source_chunks.append(chunk)
                                    elif isinstance(chunk_json, dict):
                                        source_chunks.append(chunk_json)
                                except json.JSONDecodeError as e:
                                    logger.warning(f"Failed to parse source_chunk JSON: {e}")
                                    continue
                            
                            entity = {
                                "name": entity_name,
                                "type": record["type"],
                                "properties": record["properties"],
                                "relations": [r for r in record["relations"] if r["relation_type"]],
                                "source_chunks": source_chunks,  # 新增：解析后的来源 chunks
                                "matched_by": term  # 记录匹配来源
                            }
                            all_results.append(entity)
            
            # 限制返回数量
            final_results = all_results[:top_k]
            
            logger.info(f"智能搜索返回 {len(final_results)} 个实体 (原始查询: '{query}')")
            return final_results
            
        except Exception as e:
            logger.error(f"Failed to search entities: {e}")
            raise
    
    def get_entity_relations(self, kb_id: str, entity_name: str) -> list[dict]:
        """
        获取指定实体的所有关系
        
        Args:
            kb_id: 知识库 ID
            entity_name: 实体名称
            
        Returns:
            关系列表
        """
        if not self.enabled:
            logger.debug("Neo4j disabled, returning empty results")
            return []
        
        try:
            cypher = """
            MATCH (n:Entity {kb_id: $kb_id})
            WHERE n.name CONTAINS $entity_name
            MATCH (n)-[r]-(m:Entity {kb_id: $kb_id})
            RETURN n.name as source_name, n.type as source_type,
                   type(r) as relation_type, properties(r) as relation_props,
                   m.name as target_name, m.type as target_type,
                   CASE WHEN startNode(r) = n THEN 'outgoing' ELSE 'incoming' END as direction
            """
            
            results = []
            with self.driver.session() as session:
                result = session.run(cypher, kb_id=kb_id, entity_name=entity_name)
                for record in result:
                    relation = {
                        "source_name": record["source_name"],
                        "source_type": record["source_type"],
                        "relation_type": record["relation_type"],
                        "relation_props": record["relation_props"],
                        "target_name": record["target_name"],
                        "target_type": record["target_type"],
                        "direction": record["direction"]
                    }
                    results.append(relation)
            
            logger.debug(f"Found {len(results)} relations for entity: {entity_name}")
            return results
        except Exception as e:
            logger.error(f"Failed to get entity relations: {e}")
            raise
    
    def get_entity_sources(self, kb_id: str, entity_name: str) -> list[dict]:
        """
        获取指定实体的所有来源数据 chunk
        
        Args:
            kb_id: 知识库 ID
            entity_name: 实体名称
            
        Returns:
            来源 chunk 列表，每个元素包含：
                {
                    "doc_id": "文档ID",
                    "chunk_id": "chunk_001",
                    "content": "原始文本片段"
                }
        """
        if not self.enabled:
            logger.debug("Neo4j disabled, returning empty results")
            return []
        
        try:
            cypher = """
            MATCH (n:Entity {kb_id: $kb_id, name: $entity_name})
            RETURN n.source_chunks as source_chunks, n.mention_count as mention_count
            """
            
            with self.driver.session() as session:
                result = session.run(cypher, kb_id=kb_id, entity_name=entity_name)
                record = result.single()
                
                if not record:
                    logger.debug(f"Entity not found: {entity_name}")
                    return []
                
                source_chunks_raw = record["source_chunks"] or []
                mention_count = record["mention_count"] or 0
                
                # 反序列化 JSON 字符串
                source_chunks = []
                for chunk_json in source_chunks_raw:
                    try:
                        if isinstance(chunk_json, str):
                            chunk = json.loads(chunk_json)
                            source_chunks.append(chunk)
                        elif isinstance(chunk_json, dict):
                            source_chunks.append(chunk_json)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse source_chunk JSON: {e}")
                        continue
                
                logger.debug(f"Found {len(source_chunks)} sources for entity: {entity_name} (mention_count: {mention_count})")
                return source_chunks
                
        except Exception as e:
            logger.error(f"Failed to get entity sources: {e}")
            raise
    
    def get_subgraph(self, kb_id: str, entity_names: list[str], depth: int = 2) -> dict:
        """
        获取多个实体周围的子图
        
        Args:
            kb_id: 知识库 ID
            entity_names: 实体名称列表
            depth: 扩展深度
            
        Returns:
            子图数据 {nodes: [...], edges: [...]}。
            每个 node 包含 name, type, properties, source_chunks。
        """
        if not self.enabled:
            logger.debug("Neo4j disabled, returning empty results")
            return {"nodes": [], "edges": []}
        
        try:
            # 使用可变深度路径查询
            cypher = """
            MATCH (start:Entity {kb_id: $kb_id})
            WHERE start.name IN $entity_names
            CALL apoc.path.subgraphAll(start, {
                maxLevel: $depth,
                relationshipFilter: null,
                labelFilter: '+Entity'
            })
            YIELD nodes, relationships
            UNWIND nodes as n
            WITH collect(DISTINCT {
                name: n.name, 
                type: n.type, 
                properties: properties(n),
                source_chunks: n.source_chunks
            }) as all_nodes
            MATCH (a:Entity {kb_id: $kb_id})-[r]-(b:Entity {kb_id: $kb_id})
            WHERE a.name IN $entity_names OR b.name IN $entity_names
            WITH all_nodes, collect(DISTINCT {
                source: startNode(r).name,
                target: endNode(r).name,
                type: type(r),
                properties: properties(r)
            }) as all_edges
            RETURN all_nodes as nodes, all_edges as edges
            """
            
            # 备用查询（不依赖 APOC）
            fallback_cypher = f"""
            MATCH path = (start:Entity {{kb_id: $kb_id}})-[*1..{depth}]-(end:Entity {{kb_id: $kb_id}})
            WHERE start.name IN $entity_names
            UNWIND nodes(path) as n
            WITH collect(DISTINCT n) as all_nodes
            UNWIND all_nodes as node
            OPTIONAL MATCH (node)-[r]-(other)
            WHERE other IN all_nodes
            WITH all_nodes, collect(DISTINCT r) as all_rels
            RETURN [n IN all_nodes | {{
                name: n.name, 
                type: n.type, 
                properties: properties(n),
                source_chunks: n.source_chunks
            }}] as nodes,
                   [r IN all_rels WHERE r IS NOT NULL | {{
                       source: startNode(r).name, 
                       target: endNode(r).name, 
                       type: type(r), 
                       properties: properties(r)
                   }}] as edges
            """
            
            with self.driver.session() as session:
                try:
                    result = session.run(cypher, kb_id=kb_id, entity_names=entity_names, depth=depth)
                    record = result.single()
                except Exception:
                    # Fallback 到不依赖 APOC 的查询
                    result = session.run(fallback_cypher, kb_id=kb_id, entity_names=entity_names)
                    record = result.single()
                
                if record:
                    raw_nodes = record["nodes"] or []
                    
                    # 解析每个节点的 source_chunks
                    processed_nodes = []
                    for node in raw_nodes:
                        source_chunks_raw = node.get("source_chunks") or []
                        source_chunks = []
                        for chunk_json in source_chunks_raw:
                            try:
                                if isinstance(chunk_json, str):
                                    chunk = json.loads(chunk_json)
                                    source_chunks.append(chunk)
                                elif isinstance(chunk_json, dict):
                                    source_chunks.append(chunk_json)
                            except json.JSONDecodeError:
                                continue
                        
                        processed_nodes.append({
                            "name": node.get("name"),
                            "type": node.get("type"),
                            "properties": node.get("properties"),
                            "source_chunks": source_chunks
                        })
                    
                    subgraph = {
                        "nodes": processed_nodes,
                        "edges": record["edges"] or []
                    }
                else:
                    subgraph = {"nodes": [], "edges": []}
            
            logger.debug(f"Subgraph has {len(subgraph['nodes'])} nodes and {len(subgraph['edges'])} edges")
            return subgraph
        except Exception as e:
            logger.error(f"Failed to get subgraph: {e}")
            raise
    
    def delete_by_kb(self, kb_id: str) -> bool:
        """
        删除指定知识库的所有节点和关系
        
        Args:
            kb_id: 知识库 ID
            
        Returns:
            是否成功
        """
        if not self.enabled:
            logger.debug("Neo4j disabled, skipping delete_by_kb")
            return True
        
        try:
            # 先删除关系，再删除节点
            cypher = """
            MATCH (n:Entity {kb_id: $kb_id})
            DETACH DELETE n
            """
            
            with self.driver.session() as session:
                session.run(cypher, kb_id=kb_id)
            
            logger.info(f"Deleted all nodes and relations for kb {kb_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete by kb: {e}")
            raise
    
    def search_by_dimension(self, kb_id: str, dimension_type: str, 
                            dimension_value: str, top_k: int = 20) -> list:
        """
        按维度类别查询实体
        
        当用户问题中没有指明具体实体，而是询问属性、指标、时间、空间等类别时，
        系统能按这些类别查询图数据。
        
        Args:
            kb_id: 知识库 ID
            dimension_type: 维度类型，可选 "time" | "space" | "metric" | "attribute" | "type"
            dimension_value: 维度值（模糊匹配）
            top_k: 返回数量
            
        Returns:
            匹配的实体列表，每个实体包含:
                - name: 实体名称
                - type: 实体类型
                - description: 描述
                - source_chunks: 来源文本块
                - dimensions: 维度信息
                - relations: 一跳关联实体
        """
        if not self.enabled:
            logger.debug("Neo4j disabled, returning empty results")
            return []
        
        if not dimension_value:
            logger.warning("dimension_value is empty, returning empty results")
            return []
        
        try:
            # 根据维度类型构建不同的查询条件
            dimension_conditions = {
                "time": "(n.time_dimension CONTAINS $dim_value OR (n.type = 'TimePeriod' AND n.name CONTAINS $dim_value))",
                "space": "(n.space_dimension CONTAINS $dim_value OR (n.type = 'Region' AND n.name CONTAINS $dim_value))",
                "metric": "(n.metrics_dimension CONTAINS $dim_value OR (n.type = 'Metric' AND n.name CONTAINS $dim_value))",
                "attribute": "(n.attributes_dimension CONTAINS $dim_value OR n.type = 'Attribute')",
                "type": "n.type = $dim_value"
            }
            
            condition = dimension_conditions.get(dimension_type)
            if not condition:
                logger.warning(f"Unknown dimension_type: {dimension_type}, using default name search")
                condition = "n.name CONTAINS $dim_value"
            
            # 查询实体及其一跳关联
            cypher = f"""
            MATCH (n:Entity {{kb_id: $kb_id}})
            WHERE {condition}
            OPTIONAL MATCH (n)-[r]-(m:Entity {{kb_id: $kb_id}})
            WITH n, collect(DISTINCT {{
                relation_type: type(r),
                target_name: m.name,
                target_type: m.type,
                direction: CASE WHEN startNode(r) = n THEN 'outgoing' ELSE 'incoming' END
            }}) as relations
            RETURN n.name as name, 
                   n.type as type, 
                   n.description as description,
                   n.source_chunks as source_chunks,
                   n.time_dimension as time_dimension,
                   n.space_dimension as space_dimension,
                   n.metrics_dimension as metrics_dimension,
                   n.attributes_dimension as attributes_dimension,
                   relations
            LIMIT $top_k
            """
            
            results = []
            with self.driver.session() as session:
                result = session.run(cypher, {
                    "kb_id": kb_id,
                    "dim_value": dimension_value,
                    "top_k": top_k
                })
                
                for record in result:
                    # 解析 source_chunks
                    source_chunks_raw = record["source_chunks"] or []
                    source_chunks = []
                    for chunk_json in source_chunks_raw:
                        try:
                            if isinstance(chunk_json, str):
                                chunk = json.loads(chunk_json)
                                source_chunks.append(chunk)
                            elif isinstance(chunk_json, dict):
                                source_chunks.append(chunk_json)
                        except json.JSONDecodeError:
                            continue
                    
                    # 解析 metrics_dimension 和 attributes_dimension
                    metrics_dim = []
                    attrs_dim = []
                    try:
                        metrics_raw = record["metrics_dimension"] or "[]"
                        metrics_dim = json.loads(metrics_raw) if isinstance(metrics_raw, str) else metrics_raw
                    except json.JSONDecodeError:
                        pass
                    try:
                        attrs_raw = record["attributes_dimension"] or "[]"
                        attrs_dim = json.loads(attrs_raw) if isinstance(attrs_raw, str) else attrs_raw
                    except json.JSONDecodeError:
                        pass
                    
                    entity = {
                        "name": record["name"],
                        "type": record["type"],
                        "description": record["description"] or "",
                        "source_chunks": source_chunks,
                        "dimensions": {
                            "time": record["time_dimension"] or "",
                            "space": record["space_dimension"] or "",
                            "metrics": metrics_dim,
                            "attributes": attrs_dim
                        },
                        "relations": [r for r in record["relations"] if r.get("relation_type")],
                        "matched_by_dimension": dimension_type
                    }
                    results.append(entity)
            
            logger.info(f"search_by_dimension: type={dimension_type}, value='{dimension_value}', found {len(results)} entities")
            return results
            
        except Exception as e:
            logger.error(f"Failed to search by dimension: {e}")
            raise
    
    def search_by_entity_type(self, kb_id: str, entity_type: str, top_k: int = 20) -> list:
        """
        按实体类型查询所有实体
        
        Args:
            kb_id: 知识库 ID
            entity_type: 实体类型（如 Person, Organization, TimePeriod, Region, Metric, Attribute 等）
            top_k: 返回数量
            
        Returns:
            匹配的实体列表
        """
        if not self.enabled:
            logger.debug("Neo4j disabled, returning empty results")
            return []
        
        try:
            cypher = """
            MATCH (n:Entity {kb_id: $kb_id, type: $entity_type})
            OPTIONAL MATCH (n)-[r]-(m:Entity {kb_id: $kb_id})
            WITH n, collect(DISTINCT {
                relation_type: type(r),
                target_name: m.name,
                target_type: m.type,
                direction: CASE WHEN startNode(r) = n THEN 'outgoing' ELSE 'incoming' END
            }) as relations
            RETURN n.name as name, 
                   n.type as type, 
                   n.description as description,
                   n.source_chunks as source_chunks,
                   n.time_dimension as time_dimension,
                   n.space_dimension as space_dimension,
                   n.metrics_dimension as metrics_dimension,
                   n.attributes_dimension as attributes_dimension,
                   relations
            LIMIT $top_k
            """
            
            results = []
            with self.driver.session() as session:
                result = session.run(cypher, {
                    "kb_id": kb_id,
                    "entity_type": entity_type,
                    "top_k": top_k
                })
                
                for record in result:
                    # 解析 source_chunks
                    source_chunks_raw = record["source_chunks"] or []
                    source_chunks = []
                    for chunk_json in source_chunks_raw:
                        try:
                            if isinstance(chunk_json, str):
                                chunk = json.loads(chunk_json)
                                source_chunks.append(chunk)
                            elif isinstance(chunk_json, dict):
                                source_chunks.append(chunk_json)
                        except json.JSONDecodeError:
                            continue
                    
                    # 解析 metrics_dimension 和 attributes_dimension
                    metrics_dim = []
                    attrs_dim = []
                    try:
                        metrics_raw = record["metrics_dimension"] or "[]"
                        metrics_dim = json.loads(metrics_raw) if isinstance(metrics_raw, str) else metrics_raw
                    except json.JSONDecodeError:
                        pass
                    try:
                        attrs_raw = record["attributes_dimension"] or "[]"
                        attrs_dim = json.loads(attrs_raw) if isinstance(attrs_raw, str) else attrs_raw
                    except json.JSONDecodeError:
                        pass
                    
                    entity = {
                        "name": record["name"],
                        "type": record["type"],
                        "description": record["description"] or "",
                        "source_chunks": source_chunks,
                        "dimensions": {
                            "time": record["time_dimension"] or "",
                            "space": record["space_dimension"] or "",
                            "metrics": metrics_dim,
                            "attributes": attrs_dim
                        },
                        "relations": [r for r in record["relations"] if r.get("relation_type")]
                    }
                    results.append(entity)
            
            logger.info(f"search_by_entity_type: type={entity_type}, found {len(results)} entities")
            return results
            
        except Exception as e:
            logger.error(f"Failed to search by entity type: {e}")
            raise
    
    def close(self):
        """关闭 driver"""
        if self.driver:
            try:
                self.driver.close()
                logger.info("Neo4j driver closed")
            except Exception as e:
                logger.error(f"Failed to close Neo4j driver: {e}")


# 单例实例
_neo4j_store_instance = None


def get_neo4j_store() -> Neo4jStore:
    """获取 Neo4jStore 单例"""
    global _neo4j_store_instance
    if _neo4j_store_instance is None:
        _neo4j_store_instance = Neo4jStore()
    return _neo4j_store_instance
