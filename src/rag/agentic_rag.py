"""
AgenticRAG 自适应多智能体流架构

实现意图识别、结果评估、自我反思等多个智能体协作的 RAG 系统

流程:
    用户输入
       ↓
    [意图识别智能体] → 工具调用? → [直接执行工具] → 返回结果
       ↓ (知识库检索)
    [初步查询] → [结果评估智能体]
       ↓                 ↓ (不满意)
       ↓            [扩展搜索] → [再评估]
       ↓                 ↑           ↓ (仍不满意, 最多2次)
       ↓                 └───────────┘
       ↓ (满意或达到上限)
    [文本冗余融合] (不用LLM, 算法去重)
       ↓
    [自我反思智能体] (动态生成 System Prompt)
       ↓
    [Artifact 处理] (分离清洗内容和原始内容)
       ↓
    [流式生成回答]
"""

import json
import re
import time
from difflib import SequenceMatcher
from typing import Any, Dict, Generator, List, Optional, Tuple

from llm.chat import ChatClient
from rag.retrieval_tools import TOOLS_SCHEMA, TOOL_MAP, vector_search, fulltext_search, graph_search
from utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================================
# Prompt Templates
# ============================================================================

INTENT_IDENTIFICATION_PROMPT = """你是一个意图识别专家。请分析用户的问题，提取核心意图。

## 任务
1. **语义提纯**: 消除歧义，提取用户问题的核心意图
2. **逻辑分类**: 判断问题类型
   - factual: 事实查询，如"XXX是什么"、"XXX的定义"
   - reasoning: 推理分析，如"为什么"、"如何理解"
   - comparative: 对比分析，如"A和B的区别"、"哪个更好"
   - procedural: 流程步骤，如"如何做"、"步骤是什么"
3. **实体提取**: 提取关键实体（人名、术语、概念等）
4. **意图判断**: 
   - 如果用户明确要求执行操作（如"搜索XXX"、"查找XXX"），则为 tool 意图
   - 如果用户在提问/查询信息，则为 retrieval 意图
5. **子查询拆解**: 如果问题包含多个子问题，拆解为多个子查询

## 可用工具
- vector_search: 语义向量检索，适合模糊语义匹配
- fulltext_search: 关键词全文检索，适合精确关键词匹配  
- graph_search: 知识图谱检索，适合查找实体关系

## 输出格式
必须输出严格的 JSON 格式（不要包含 markdown 代码块）:
{
    "intent": "retrieval 或 tool",
    "purified_query": "语义提纯后的核心查询",
    "sub_queries": ["子查询1", "子查询2"],
    "logic_type": "factual/reasoning/comparative/procedural",
    "key_entities": ["实体1", "实体2"],
    "tool_name": "如果是tool意图，指定工具名，否则为null",
    "tool_args": {"query": "...", "top_k": 5}
}

## 用户问题
{question}"""

RESULT_EVALUATION_PROMPT = """你是一个检索结果评估专家。请评估搜索结果对于回答用户问题的质量。

## 用户原始问题
{question}

## 意图分析
- 核心查询: {purified_query}
- 逻辑类型: {logic_type}
- 关键实体: {key_entities}

## 搜索结果
{search_results}

## 评估任务
1. 评估每个结果与问题的相关性 (0-1分)
2. 判断信息覆盖度:
   - full: 信息完整，足以回答问题
   - partial: 部分覆盖，有些方面缺失
   - insufficient: 信息严重不足
3. 识别缺失的信息方面
4. 给出扩展搜索建议（如果需要）

## 输出格式
必须输出严格的 JSON 格式（不要包含 markdown 代码块）:
{
    "quality_score": 0.0-1.0,
    "coverage": "full/partial/insufficient",
    "relevance_scores": [0.8, 0.6, ...],
    "missing_aspects": ["缺失方面1", "缺失方面2"],
    "expansion_suggestions": ["建议搜索词1", "建议搜索词2"],
    "satisfied": true或false
}"""

SEMANTIC_ANALYSIS_PROMPT = """你是一个语义分析专家。你的任务是深度拆解用户问题，为后续检索和回答提供精确指导。

## 已有的意图识别结果
- 核心查询: {purified_query}
- 逻辑类型: {logic_type}
- 关键实体: {key_entities}
- 子查询: {sub_queries}

## 任务
基于以上初步分析，进行更深层次的语义分析：

### 1. 语义提纯（消除歧义）
- 识别问题中的模糊表述、代词指代、省略信息
- 将口语化/模糊表达转化为精确的查询语义
- 识别并消除多义词的歧义

### 2. 逻辑和规则分析
- 分析问题的逻辑结构（因果、条件、并列、递进等）
- 识别隐含的约束条件和限定范围
- 将复合问题拆解为独立的子问题序列
- 判断子问题之间的依赖关系

### 3. 数据分析判断
- 判断问题是否涉及数据分析/计算/统计/比较
- 如果涉及，提取计算目标、数据维度、计算方法
- 判断是否需要对检索结果做后处理

## 用户原始问题
{question}

## 输出格式
必须输出严格的 JSON 格式（不要包含 markdown 代码块）:
{{
    "semantic_purification": {{
        "original": "原始问题",
        "purified": "提纯后的明确语义表达",
        "ambiguities_resolved": ["消除的歧义1", "消除的歧义2"],
        "key_terms": ["核心术语1", "核心术语2"]
    }},
    "logic_analysis": {{
        "structure": "simple|compound|conditional|comparative",
        "sub_questions": [
            {{
                "id": 1,
                "question": "子问题表述",
                "depends_on": [],
                "search_focus": "检索重点关键词"
            }}
        ],
        "constraints": ["约束条件1"],
        "scope": "限定范围描述"
    }},
    "data_analysis": {{
        "requires_computation": false,
        "computation_type": "none|comparison|aggregation|ranking|calculation",
        "data_dimensions": ["涉及的数据维度"],
        "post_processing": "对检索结果的后处理指令",
        "output_format": "期望的输出格式描述"
    }},
    "search_strategy_hints": {{
        "recommended_queries": ["建议的检索查询1", "建议的检索查询2"],
        "entity_focus": ["需要重点搜索的实体"],
        "relation_focus": ["需要关注的关系类型"]
    }}
}}

## 示例
用户问题: "去年销售额最高的产品是什么，和前年相比增长了多少？"
输出示例:
{{
    "semantic_purification": {{
        "original": "去年销售额最高的产品是什么，和前年相比增长了多少？",
        "purified": "查询上一年度销售额排名第一的产品名称，并计算该产品相对于前一年度的销售额增长率",
        "ambiguities_resolved": ["'去年'明确为上一自然年度", "'增长了多少'明确为增长率或增长金额"],
        "key_terms": ["销售额", "产品", "年度", "增长率"]
    }},
    "logic_analysis": {{
        "structure": "compound",
        "sub_questions": [
            {{
                "id": 1,
                "question": "去年销售额最高的产品是哪个",
                "depends_on": [],
                "search_focus": "年度销售额 产品排名"
            }},
            {{
                "id": 2,
                "question": "该产品去年和前年的销售额分别是多少",
                "depends_on": [1],
                "search_focus": "产品销售额 年度对比"
            }}
        ],
        "constraints": ["时间范围限定在最近两年"],
        "scope": "销售数据范围内"
    }},
    "data_analysis": {{
        "requires_computation": true,
        "computation_type": "comparison",
        "data_dimensions": ["产品", "销售额", "年份"],
        "post_processing": "找出销售额最高的产品后，计算同比增长率",
        "output_format": "产品名称 + 增长率百分比"
    }},
    "search_strategy_hints": {{
        "recommended_queries": ["年度产品销售额排名", "产品销售额同比数据"],
        "entity_focus": ["产品", "销售数据"],
        "relation_focus": ["产品-销售额", "时间-销售额"]
    }}
}}"""

SELF_REFLECTION_PROMPT = """你是一个回答策略专家。基于问题类型和检索到的信息，生成最优的回答指导。

## 用户问题
{question}

## 意图分析
- 核心查询: {purified_query}
- 逻辑类型: {logic_type}
- 关键实体: {key_entities}

## 信息质量评估
- 质量评分: {quality_score}
- 覆盖度: {coverage}
- 缺失方面: {missing_aspects}

## 任务
根据以上信息，生成一个 System Prompt，指导 AI 如何最好地回答这个问题。

考虑:
1. 信息充足时: 详细准确回答
2. 信息部分缺失: 说明已知信息，标注不确定部分
3. 信息不足: 诚实告知，给出已有线索

根据逻辑类型调整风格:
- factual: 直接陈述事实
- reasoning: 分步推理分析
- comparative: 对比分析格式
- procedural: 步骤化说明

## 输出
直接输出 System Prompt 文本（不要包含 JSON 或 markdown 代码块），以"你是"开头。"""


# ============================================================================
# AgenticRAG Class
# ============================================================================

class AgenticRAG:
    """自适应多智能体流架构的 RAG 系统"""
    
    # 常量配置
    MAX_EXPANSION_ITERATIONS = 2  # 最大扩展搜索次数
    TOP_K_DEFAULT = 5  # 默认检索数量
    SIMILARITY_THRESHOLD = 0.85  # 去重相似度阈值
    MAX_FUSED_RESULTS = 10  # 融合后保留的最大结果数
    
    def __init__(self):
        """初始化 AgenticRAG"""
        self.chat_client = ChatClient()
        logger.info("AgenticRAG 多智能体流架构初始化完成")
    
    # ========================================================================
    # 1. 意图识别智能体
    # ========================================================================
    
    def _identify_intent(self, question: str) -> Dict[str, Any]:
        """
        意图识别智能体：分析用户问题，提取核心意图
        
        Args:
            question: 用户问题
            
        Returns:
            {
                "intent": "retrieval" | "tool",
                "purified_query": "...",
                "sub_queries": ["...", "..."],
                "logic_type": "factual" | "reasoning" | "comparative" | "procedural",
                "key_entities": ["...", "..."],
                "tool_name": "...",
                "tool_args": {}
            }
        """
        start_time = time.time()
        logger.info(f"[意图识别] 开始分析问题: '{question[:50]}...'")
        
        # 默认返回值（降级策略）
        default_result = {
            "intent": "retrieval",
            "purified_query": question,
            "sub_queries": [question],
            "logic_type": "factual",
            "key_entities": [],
            "tool_name": None,
            "tool_args": {}
        }
        
        try:
            prompt = INTENT_IDENTIFICATION_PROMPT.format(question=question)
            messages = [{"role": "user", "content": prompt}]
            
            response = self.chat_client.chat(messages, temperature=0.0)
            result = self._parse_json_response(response)
            
            if result:
                # 验证必要字段
                result.setdefault("intent", "retrieval")
                result.setdefault("purified_query", question)
                result.setdefault("sub_queries", [question])
                result.setdefault("logic_type", "factual")
                result.setdefault("key_entities", [])
                result.setdefault("tool_name", None)
                result.setdefault("tool_args", {})
                
                elapsed = time.time() - start_time
                logger.info(f"[意图识别] 完成，意图={result['intent']}，"
                           f"逻辑类型={result['logic_type']}，耗时={elapsed:.2f}s")
                return result
            else:
                logger.warning("[意图识别] JSON 解析失败，使用默认值")
                return default_result
                
        except Exception as e:
            logger.error(f"[意图识别] 失败: {e}，使用默认值")
            return default_result
    
    # ========================================================================
    # 2. 语义分析智能体
    # ========================================================================
    
    def _semantic_analysis(self, question: str, intent_result: Dict) -> Dict:
        """
        语义分析智能体：深度拆解用户问题
        
        Args:
            question: 原始用户问题
            intent_result: 意图识别结果（来自 _identify_intent）
            
        Returns:
            {
                "semantic_purification": {...},
                "logic_analysis": {...},
                "data_analysis": {...},
                "search_strategy_hints": {...}
            }
        """
        start_time = time.time()
        logger.info(f"[语义分析] 开始分析问题: '{question[:50]}...'")
        
        # 基于 intent_result 构建默认结果（降级策略）
        purified_query = intent_result.get("purified_query", question)
        key_entities = intent_result.get("key_entities", [])
        sub_queries = intent_result.get("sub_queries", [question])
        logic_type = intent_result.get("logic_type", "factual")
        
        # 根据 logic_type 映射到 structure
        structure_map = {
            "factual": "simple",
            "reasoning": "conditional",
            "comparative": "comparative",
            "procedural": "compound"
        }
        
        default_result = {
            "semantic_purification": {
                "original": question,
                "purified": purified_query,
                "ambiguities_resolved": [],
                "key_terms": key_entities
            },
            "logic_analysis": {
                "structure": structure_map.get(logic_type, "simple"),
                "sub_questions": [
                    {
                        "id": i + 1,
                        "question": q,
                        "depends_on": [],
                        "search_focus": q
                    }
                    for i, q in enumerate(sub_queries)
                ],
                "constraints": [],
                "scope": ""
            },
            "data_analysis": {
                "requires_computation": logic_type == "comparative",
                "computation_type": "comparison" if logic_type == "comparative" else "none",
                "data_dimensions": [],
                "post_processing": "",
                "output_format": ""
            },
            "search_strategy_hints": {
                "recommended_queries": sub_queries[:3],
                "entity_focus": key_entities,
                "relation_focus": []
            }
        }
        
        try:
            prompt = SEMANTIC_ANALYSIS_PROMPT.format(
                question=question,
                purified_query=purified_query,
                logic_type=logic_type,
                key_entities=", ".join(key_entities) if key_entities else "无",
                sub_queries=", ".join(sub_queries) if sub_queries else purified_query
            )
            
            messages = [{"role": "user", "content": prompt}]
            response = self.chat_client.chat(messages, temperature=0.0)
            result = self._parse_json_response(response)
            
            if result:
                # 验证并填充必要字段
                if "semantic_purification" not in result:
                    result["semantic_purification"] = default_result["semantic_purification"]
                else:
                    result["semantic_purification"].setdefault("original", question)
                    result["semantic_purification"].setdefault("purified", purified_query)
                    result["semantic_purification"].setdefault("ambiguities_resolved", [])
                    result["semantic_purification"].setdefault("key_terms", key_entities)
                
                if "logic_analysis" not in result:
                    result["logic_analysis"] = default_result["logic_analysis"]
                else:
                    result["logic_analysis"].setdefault("structure", "simple")
                    result["logic_analysis"].setdefault("sub_questions", default_result["logic_analysis"]["sub_questions"])
                    result["logic_analysis"].setdefault("constraints", [])
                    result["logic_analysis"].setdefault("scope", "")
                
                if "data_analysis" not in result:
                    result["data_analysis"] = default_result["data_analysis"]
                else:
                    result["data_analysis"].setdefault("requires_computation", False)
                    result["data_analysis"].setdefault("computation_type", "none")
                    result["data_analysis"].setdefault("data_dimensions", [])
                    result["data_analysis"].setdefault("post_processing", "")
                    result["data_analysis"].setdefault("output_format", "")
                
                if "search_strategy_hints" not in result:
                    result["search_strategy_hints"] = default_result["search_strategy_hints"]
                else:
                    result["search_strategy_hints"].setdefault("recommended_queries", sub_queries[:3])
                    result["search_strategy_hints"].setdefault("entity_focus", key_entities)
                    result["search_strategy_hints"].setdefault("relation_focus", [])
                
                elapsed = time.time() - start_time
                logger.info(f"[语义分析] 完成，结构={result['logic_analysis']['structure']}，"
                           f"子问题数={len(result['logic_analysis']['sub_questions'])}，"
                           f"需要计算={result['data_analysis']['requires_computation']}，"
                           f"耗时={elapsed:.2f}s")
                return result
            else:
                logger.warning("[语义分析] JSON 解析失败，使用降级结果")
                elapsed = time.time() - start_time
                logger.info(f"[语义分析] 降级完成，耗时={elapsed:.2f}s")
                return default_result
                
        except Exception as e:
            logger.error(f"[语义分析] 失败: {e}，使用降级结果")
            elapsed = time.time() - start_time
            logger.info(f"[语义分析] 降级完成，耗时={elapsed:.2f}s")
            return default_result
    
    # ========================================================================
    # 3. 工具执行
    # ========================================================================
    
    def _execute_tool(self, tool_name: str, tool_args: Dict, kb_id: str) -> Dict:
        """
        执行指定工具
        
        Args:
            tool_name: 工具名称
            tool_args: 工具参数
            kb_id: 知识库 ID
            
        Returns:
            工具执行结果
        """
        start_time = time.time()
        logger.info(f"[工具执行] 开始执行工具: {tool_name}")
        
        try:
            if tool_name not in TOOL_MAP:
                logger.warning(f"[工具执行] 未知工具: {tool_name}")
                return {"error": f"Unknown tool: {tool_name}"}
            
            tool_func = TOOL_MAP[tool_name]
            result = tool_func(
                kb_id=kb_id,
                query=tool_args.get("query", ""),
                top_k=tool_args.get("top_k", self.TOP_K_DEFAULT)
            )
            
            elapsed = time.time() - start_time
            logger.info(f"[工具执行] {tool_name} 完成，耗时={elapsed:.2f}s")
            return {"tool_name": tool_name, "result": result}
            
        except Exception as e:
            logger.error(f"[工具执行] {tool_name} 失败: {e}")
            return {"error": str(e)}
    
    # ========================================================================
    # 4. 初步查询
    # ========================================================================
    
    def _initial_search(self, kb_id: str, intent_result: Dict, 
                        semantic_analysis: Optional[Dict] = None) -> Dict:
        """
        根据意图识别结果执行初步查询
        
        Args:
            kb_id: 知识库 ID
            intent_result: 意图识别结果
            semantic_analysis: 语义分析结果（可选，优先使用）
            
        Returns:
            {
                "results": [...],
                "search_strategies": [...],
                "raw_results": {...}
            }
        """
        start_time = time.time()
        logger.info("[初步查询] 开始")
        
        logic_type = intent_result.get("logic_type", "factual")
        purified_query = intent_result.get("purified_query", "")
        sub_queries = intent_result.get("sub_queries", [purified_query])
        key_entities = intent_result.get("key_entities", [])
        
        # 如果有语义分析结果，优先使用
        if semantic_analysis:
            search_hints = semantic_analysis.get("search_strategy_hints", {})
            logic_analysis = semantic_analysis.get("logic_analysis", {})
            
            # 使用推荐的检索查询
            recommended_queries = search_hints.get("recommended_queries", [])
            if recommended_queries:
                sub_queries = recommended_queries
                logger.info(f"[初步查询] 使用语义分析推荐查询: {recommended_queries[:3]}")
            
            # 使用重点实体
            entity_focus = search_hints.get("entity_focus", [])
            if entity_focus:
                key_entities = entity_focus
                logger.info(f"[初步查询] 使用语义分析重点实体: {entity_focus}")
            
            # 使用子问题的检索重点
            sub_questions = logic_analysis.get("sub_questions", [])
            if sub_questions:
                # 提取子问题的 search_focus 作为检索词
                search_focuses = [sq.get("search_focus", sq.get("question", "")) 
                                  for sq in sub_questions if sq.get("search_focus") or sq.get("question")]
                if search_focuses and not recommended_queries:
                    sub_queries = search_focuses[:5]
                    logger.info(f"[初步查询] 使用子问题检索重点: {sub_queries[:3]}")
            
            # 使用提纯后的查询
            semantic_purified = semantic_analysis.get("semantic_purification", {}).get("purified")
            if semantic_purified:
                purified_query = semantic_purified
        
        all_results = []
        search_strategies = []
        raw_results = {
            "vector": [],
            "fulltext": [],
            "graph": []
        }
        
        # 根据逻辑类型选择检索策略
        if logic_type in ["factual", "procedural"]:
            # 事实/流程类：优先全文 + 向量
            primary_searches = ["fulltext", "vector"]
        else:
            # 推理/对比类：优先向量 + 图谱
            primary_searches = ["vector", "graph"]
        
        # 如果有关键实体或语义分析指定了关系类型，添加图谱检索
        relation_focus = []
        if semantic_analysis:
            relation_focus = semantic_analysis.get("search_strategy_hints", {}).get("relation_focus", [])
        
        if (key_entities or relation_focus) and "graph" not in primary_searches:
            primary_searches.append("graph")
        
        # 执行检索
        queries_to_search = [purified_query] + [q for q in sub_queries if q != purified_query]
        queries_to_search = list(dict.fromkeys(queries_to_search))  # 去重保序
        
        for query in queries_to_search[:5]:  # 扩展到最多5个查询
            for search_type in primary_searches:
                try:
                    if search_type == "vector":
                        results = vector_search(kb_id, query, self.TOP_K_DEFAULT)
                        raw_results["vector"].extend(results)
                        all_results.extend(self._normalize_results(results, "vector"))
                        
                    elif search_type == "fulltext":
                        results = fulltext_search(kb_id, query, self.TOP_K_DEFAULT)
                        raw_results["fulltext"].extend(results)
                        all_results.extend(self._normalize_results(results, "fulltext"))
                        
                    elif search_type == "graph":
                        results = graph_search(kb_id, query, self.TOP_K_DEFAULT)
                        raw_results["graph"].append(results)
                        all_results.extend(self._normalize_graph_results(results))
                    
                    if search_type not in search_strategies:
                        search_strategies.append(search_type)
                        
                except Exception as e:
                    logger.warning(f"[初步查询] {search_type} 检索失败: {e}")
        
        elapsed = time.time() - start_time
        logger.info(f"[初步查询] 完成，获得 {len(all_results)} 条结果，"
                   f"策略={search_strategies}，耗时={elapsed:.2f}s")
        
        return {
            "results": all_results,
            "search_strategies": search_strategies,
            "raw_results": raw_results
        }
    
    def _normalize_results(self, results: List[Dict], source_type: str) -> List[Dict]:
        """标准化向量/全文检索结果"""
        normalized = []
        for r in results:
            normalized.append({
                "chunk_id": r.get("chunk_id"),
                "content": r.get("content", ""),
                "score": r.get("score", 0.0),
                "source_type": source_type
            })
        return normalized
    
    def _normalize_graph_results(self, graph_result: Dict) -> List[Dict]:
        """标准化图谱检索结果，包含实体、摘要和关联文本块"""
        normalized = []
        
        # 处理实体
        for entity in graph_result.get("entities", []):
            desc = entity.get("description", "")
            if desc:
                normalized.append({
                    "chunk_id": f"entity:{entity.get('name')}",
                    "content": f"[{entity.get('type', 'Entity')}] {entity.get('name')}: {desc}",
                    "score": 0.8,
                    "source_type": "graph_entity"
                })
        
        # 处理摘要
        summary = graph_result.get("summary", "")
        if summary:
            normalized.append({
                "chunk_id": "graph_summary",
                "content": summary,
                "score": 0.7,
                "source_type": "graph_summary"
            })
        
        # 新增：处理关联文本块 (related_chunks)
        related_chunks = graph_result.get("related_chunks", [])
        for chunk in related_chunks:
            chunk_id = chunk.get("chunk_id", "")
            content = chunk.get("content", "")
            if content:
                normalized.append({
                    "chunk_id": chunk_id,
                    "content": content,
                    "score": 0.75,  # 图谱关联的原始文本块分数
                    "source_type": "graph_chunk",
                    "doc_id": chunk.get("doc_id", ""),
                    "from_entity": chunk.get("from_entity", "")
                })
        
        return normalized
    
    # ========================================================================
    # 5. 结果评估智能体
    # ========================================================================
    
    def _evaluate_results(self, question: str, intent_result: Dict, 
                          search_results: Dict,
                          semantic_analysis: Optional[Dict] = None) -> Dict:
        """
        评估搜索结果质量
        
        Args:
            question: 用户问题
            intent_result: 意图识别结果
            search_results: 搜索结果
            semantic_analysis: 语义分析结果（可选，用于评估子问题覆盖度）
            
        Returns:
            {
                "quality_score": 0.0-1.0,
                "coverage": "full" | "partial" | "insufficient",
                "relevance_scores": [...],
                "missing_aspects": ["..."],
                "expansion_suggestions": ["..."],
                "satisfied": True/False,
                "sub_questions_coverage": {...}  # 新增：子问题覆盖情况
            }
        """
        start_time = time.time()
        logger.info("[结果评估] 开始评估")
        
        # 默认返回值
        default_result = {
            "quality_score": 0.5,
            "coverage": "partial",
            "relevance_scores": [],
            "missing_aspects": [],
            "expansion_suggestions": [],
            "satisfied": True,  # 默认满意以避免无限循环
            "sub_questions_coverage": {}
        }
        
        results = search_results.get("results", [])
        
        # 如果没有结果，直接返回不满意
        if not results:
            logger.warning("[结果评估] 无搜索结果")
            return {
                **default_result,
                "quality_score": 0.0,
                "coverage": "insufficient",
                "satisfied": False,
                "expansion_suggestions": [intent_result.get("purified_query", question)]
            }
        
        # 如果有语义分析，检查子问题覆盖情况
        sub_questions_coverage = {}
        uncovered_sub_questions = []
        if semantic_analysis:
            logic_analysis = semantic_analysis.get("logic_analysis", {})
            sub_questions = logic_analysis.get("sub_questions", [])
            
            if sub_questions:
                # 检查每个子问题是否在结果中有覆盖
                results_content = " ".join([r.get("content", "") for r in results[:10]])
                for sq in sub_questions:
                    sq_id = sq.get("id", 0)
                    sq_question = sq.get("question", "")
                    search_focus = sq.get("search_focus", sq_question)
                    
                    # 简单判断：检查关键词是否在结果中出现
                    keywords = search_focus.split()[:3]  # 取前3个词
                    covered = any(kw in results_content for kw in keywords if len(kw) > 1)
                    sub_questions_coverage[sq_id] = {
                        "question": sq_question,
                        "covered": covered
                    }
                    if not covered:
                        uncovered_sub_questions.append(search_focus)
                
                logger.info(f"[结果评估] 子问题覆盖: {sum(1 for v in sub_questions_coverage.values() if v['covered'])}/{len(sub_questions)}")
        
        try:
            # 准备搜索结果摘要
            results_summary = self._summarize_results_for_evaluation(results[:10])
            
            # 构建评估 prompt，包含子问题信息
            sub_questions_info = ""
            if semantic_analysis:
                logic_analysis = semantic_analysis.get("logic_analysis", {})
                sub_questions = logic_analysis.get("sub_questions", [])
                if sub_questions:
                    sub_questions_info = "\n- 子问题: " + ", ".join([sq.get("question", "") for sq in sub_questions[:5]])
            
            prompt = RESULT_EVALUATION_PROMPT.format(
                question=question,
                purified_query=intent_result.get("purified_query", question),
                logic_type=intent_result.get("logic_type", "factual") + sub_questions_info,
                key_entities=", ".join(intent_result.get("key_entities", [])),
                search_results=results_summary
            )
            
            messages = [{"role": "user", "content": prompt}]
            response = self.chat_client.chat(messages, temperature=0.0)
            result = self._parse_json_response(response)
            
            if result:
                # 验证和填充字段
                result.setdefault("quality_score", 0.5)
                result.setdefault("coverage", "partial")
                result.setdefault("relevance_scores", [])
                result.setdefault("missing_aspects", [])
                result.setdefault("expansion_suggestions", [])
                result.setdefault("satisfied", result.get("quality_score", 0.5) >= 0.6)
                result["sub_questions_coverage"] = sub_questions_coverage
                
                # 如果有未覆盖的子问题，添加到扩展建议
                if uncovered_sub_questions:
                    result["expansion_suggestions"] = list(set(
                        result["expansion_suggestions"] + uncovered_sub_questions
                    ))[:5]
                    # 如果多个子问题未覆盖，调低满意度
                    if len(uncovered_sub_questions) > len(sub_questions_coverage) / 2:
                        result["satisfied"] = False
                        result["coverage"] = "partial"
                
                elapsed = time.time() - start_time
                logger.info(f"[结果评估] 完成，质量={result['quality_score']:.2f}，"
                           f"覆盖度={result['coverage']}，满意={result['satisfied']}，"
                           f"耗时={elapsed:.2f}s")
                return result
            else:
                logger.warning("[结果评估] JSON 解析失败，使用默认值")
                default_result["sub_questions_coverage"] = sub_questions_coverage
                return default_result
                
        except Exception as e:
            logger.error(f"[结果评估] 失败: {e}，使用默认值")
            default_result["sub_questions_coverage"] = sub_questions_coverage
            return default_result
    
    def _summarize_results_for_evaluation(self, results: List[Dict]) -> str:
        """为评估准备结果摘要"""
        summaries = []
        for i, r in enumerate(results, 1):
            content = r.get("content", "")[:300]
            source = r.get("source_type", "unknown")
            score = r.get("score", 0)
            summaries.append(f"[{i}] (来源:{source}, 分数:{score:.2f})\n{content}")
        return "\n\n".join(summaries)
    
    # ========================================================================
    # 5. 扩展搜索
    # ========================================================================
    
    def _expand_search(self, kb_id: str, evaluation: Dict, 
                       previous_results: Dict, used_strategies: List[str]) -> Dict:
        """
        根据评估建议执行扩展搜索
        
        Args:
            kb_id: 知识库 ID
            evaluation: 评估结果
            previous_results: 之前的搜索结果
            used_strategies: 已使用的搜索策略
            
        Returns:
            扩展后的搜索结果
        """
        start_time = time.time()
        logger.info("[扩展搜索] 开始")
        
        expansion_queries = evaluation.get("expansion_suggestions", [])
        missing_aspects = evaluation.get("missing_aspects", [])
        
        # 合并扩展查询
        all_expansion_queries = expansion_queries + missing_aspects
        all_expansion_queries = list(set(all_expansion_queries))[:5]  # 去重并限制数量
        
        if not all_expansion_queries:
            logger.warning("[扩展搜索] 无扩展建议")
            return previous_results
        
        new_results = list(previous_results.get("results", []))
        new_strategies = list(previous_results.get("search_strategies", []))
        raw_results = previous_results.get("raw_results", {
            "vector": [],
            "fulltext": [],
            "graph": []
        })
        
        # 确定要尝试的检索策略（优先使用之前未使用的）
        all_strategies = ["vector", "fulltext", "graph"]
        strategies_to_try = [s for s in all_strategies if s not in used_strategies]
        if not strategies_to_try:
            strategies_to_try = ["vector"]  # 默认使用向量检索
        
        for query in all_expansion_queries:
            for search_type in strategies_to_try:
                try:
                    if search_type == "vector":
                        results = vector_search(kb_id, query, self.TOP_K_DEFAULT)
                        raw_results["vector"].extend(results)
                        new_results.extend(self._normalize_results(results, "vector"))
                        
                    elif search_type == "fulltext":
                        results = fulltext_search(kb_id, query, self.TOP_K_DEFAULT)
                        raw_results["fulltext"].extend(results)
                        new_results.extend(self._normalize_results(results, "fulltext"))
                        
                    elif search_type == "graph":
                        results = graph_search(kb_id, query, self.TOP_K_DEFAULT)
                        raw_results["graph"].append(results)
                        new_results.extend(self._normalize_graph_results(results))
                    
                    if search_type not in new_strategies:
                        new_strategies.append(search_type)
                        
                except Exception as e:
                    logger.warning(f"[扩展搜索] {search_type} 检索失败: {e}")
        
        elapsed = time.time() - start_time
        logger.info(f"[扩展搜索] 完成，新增 {len(new_results) - len(previous_results.get('results', []))} 条结果，"
                   f"耗时={elapsed:.2f}s")
        
        return {
            "results": new_results,
            "search_strategies": new_strategies,
            "raw_results": raw_results
        }
    
    # ========================================================================
    # 6. 文本冗余融合（无 LLM）
    # ========================================================================
    
    def _fuse_results(self, results: List[Dict]) -> List[Dict]:
        """
        纯算法实现的文本冗余融合
        
        Args:
            results: 原始检索结果列表
            
        Returns:
            去重、排序、截断后的结果列表
        """
        start_time = time.time()
        logger.info(f"[文本融合] 开始，输入 {len(results)} 条结果")
        
        if not results:
            return []
        
        # 1. 去重：基于文本相似度
        unique_results = self._deduplicate_by_similarity(results)
        
        # 2. 排序：综合 score 加权
        sorted_results = self._weighted_sort(unique_results)
        
        # 3. 截断：保留 top-N
        truncated_results = sorted_results[:self.MAX_FUSED_RESULTS]
        
        # 4. 合并：相邻语义连续的文本块
        merged_results = self._merge_adjacent_chunks(truncated_results)
        
        elapsed = time.time() - start_time
        logger.info(f"[文本融合] 完成，输出 {len(merged_results)} 条结果，耗时={elapsed:.2f}s")
        
        return merged_results
    
    def _deduplicate_by_similarity(self, results: List[Dict]) -> List[Dict]:
        """基于文本相似度去重"""
        if not results:
            return []
        
        unique = []
        seen_contents = []
        
        for r in results:
            content = r.get("content", "")
            is_duplicate = False
            
            for seen in seen_contents:
                similarity = self._text_similarity(content, seen)
                if similarity >= self.SIMILARITY_THRESHOLD:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique.append(r)
                seen_contents.append(content)
        
        return unique
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """计算两个文本的相似度（使用 SequenceMatcher）"""
        if not text1 or not text2:
            return 0.0
        # 截断长文本以提高性能
        t1 = text1[:500]
        t2 = text2[:500]
        return SequenceMatcher(None, t1, t2).ratio()
    
    def _weighted_sort(self, results: List[Dict]) -> List[Dict]:
        """加权排序"""
        # 权重：vector > graph_chunk > graph_entity > fulltext
        source_weights = {
            "vector": 1.0,
            "graph_chunk": 0.92,  # 新增：图谱关联的原始文本块
            "graph_entity": 0.9,
            "graph_summary": 0.85,
            "fulltext": 0.8
        }
        
        def sort_key(r):
            source_type = r.get("source_type", "fulltext")
            source_weight = source_weights.get(source_type, 0.7)
            score = r.get("score", 0.0)
            return -(score * source_weight)
        
        return sorted(results, key=sort_key)
    
    def _merge_adjacent_chunks(self, results: List[Dict]) -> List[Dict]:
        """合并相邻的文本块（基于 chunk_id）"""
        if len(results) <= 1:
            return results
        
        merged = []
        skip_indices = set()
        
        for i, r in enumerate(results):
            if i in skip_indices:
                continue
            
            chunk_id = r.get("chunk_id", "")
            content = r.get("content", "")
            
            # 尝试与下一个合并（如果 chunk_id 连续）
            if i + 1 < len(results):
                next_r = results[i + 1]
                next_chunk_id = next_r.get("chunk_id", "")
                
                # 简单判断是否连续（同一来源类型且ID相近）
                if (r.get("source_type") == next_r.get("source_type") and 
                    self._are_adjacent_chunks(chunk_id, next_chunk_id)):
                    # 合并内容
                    merged_content = content + "\n" + next_r.get("content", "")
                    merged.append({
                        **r,
                        "content": merged_content,
                        "merged": True
                    })
                    skip_indices.add(i + 1)
                    continue
            
            merged.append(r)
        
        return merged
    
    def _are_adjacent_chunks(self, chunk_id1: str, chunk_id2: str) -> bool:
        """判断两个 chunk 是否相邻"""
        if not chunk_id1 or not chunk_id2:
            return False
        
        # 尝试提取数字后缀判断是否连续
        try:
            # 假设 chunk_id 格式类似 "doc_1_chunk_5"
            parts1 = chunk_id1.rsplit("_", 1)
            parts2 = chunk_id2.rsplit("_", 1)
            
            if len(parts1) == 2 and len(parts2) == 2:
                prefix1, num1 = parts1
                prefix2, num2 = parts2
                
                if prefix1 == prefix2:
                    return abs(int(num1) - int(num2)) == 1
        except (ValueError, IndexError):
            pass
        
        return False
    
    # ========================================================================
    # 8. 自我反思智能体
    # ========================================================================
    
    def _self_reflect(self, question: str, intent_result: Dict, 
                      evaluation: Dict, fused_results: List[Dict],
                      semantic_analysis: Optional[Dict] = None) -> str:
        """
        动态生成 System Prompt
        
        Args:
            question: 用户问题
            intent_result: 意图识别结果
            evaluation: 评估结果
            fused_results: 融合后的结果
            semantic_analysis: 语义分析结果（可选，用于生成更精准的提示）
            
        Returns:
            动态生成的 system prompt 字符串
        """
        start_time = time.time()
        logger.info("[自我反思] 开始生成动态 System Prompt")
        
        # 根据语义分析构建额外指导
        additional_guidance = ""
        if semantic_analysis:
            data_analysis = semantic_analysis.get("data_analysis", {})
            logic_analysis = semantic_analysis.get("logic_analysis", {})
            
            # 如果涉及计算，添加数据处理指导
            if data_analysis.get("requires_computation", False):
                computation_type = data_analysis.get("computation_type", "none")
                post_processing = data_analysis.get("post_processing", "")
                output_format = data_analysis.get("output_format", "")
                
                additional_guidance += f"\n\n## 数据处理要求\n"
                additional_guidance += f"- 计算类型: {computation_type}\n"
                if post_processing:
                    additional_guidance += f"- 后处理: {post_processing}\n"
                if output_format:
                    additional_guidance += f"- 输出格式: {output_format}\n"
                additional_guidance += "请在回答中包含必要的计算/比较/统计结果。"
            
            # 如果有子问题，添加结构化回答指导
            sub_questions = logic_analysis.get("sub_questions", [])
            if len(sub_questions) > 1:
                additional_guidance += f"\n\n## 回答结构\n"
                additional_guidance += "问题包含多个子问题，请分别回答：\n"
                for sq in sub_questions[:5]:
                    additional_guidance += f"- {sq.get('question', '')}\n"
            
            # 如果有约束条件，添加提醒
            constraints = logic_analysis.get("constraints", [])
            if constraints:
                additional_guidance += f"\n\n## 注意约束\n"
                for constraint in constraints[:3]:
                    additional_guidance += f"- {constraint}\n"
        
        # 默认 System Prompt
        default_prompt = f"""你是一个专业的知识库问答助手。请根据提供的上下文信息，准确、全面地回答用户问题。
如果上下文信息不足以回答问题，请诚实告知并说明已知的相关信息。
回答时注意：
1. 基于事实，不要编造信息
2. 引用来源时使用检索到的内容
3. 保持回答的条理性和可读性{additional_guidance}"""
        
        try:
            prompt = SELF_REFLECTION_PROMPT.format(
                question=question,
                purified_query=intent_result.get("purified_query", question),
                logic_type=intent_result.get("logic_type", "factual"),
                key_entities=", ".join(intent_result.get("key_entities", [])),
                quality_score=evaluation.get("quality_score", 0.5),
                coverage=evaluation.get("coverage", "partial"),
                missing_aspects=", ".join(evaluation.get("missing_aspects", []))
            )
            
            # 如果有语义分析，添加额外信息到 prompt
            if additional_guidance:
                prompt += f"\n\n## 额外指导\n请在生成的 System Prompt 中纳入以下要求：{additional_guidance}"
            
            messages = [{"role": "user", "content": prompt}]
            response = self.chat_client.chat(messages, temperature=0.3)
            
            # 清理响应（去除可能的 markdown 代码块）
            system_prompt = self._clean_system_prompt(response)
            
            elapsed = time.time() - start_time
            logger.info(f"[自我反思] 完成，生成 {len(system_prompt)} 字符的 prompt，耗时={elapsed:.2f}s")
            
            return system_prompt if system_prompt else default_prompt
            
        except Exception as e:
            logger.error(f"[自我反思] 失败: {e}，使用默认 prompt")
            return default_prompt
    
    def _clean_system_prompt(self, response: str) -> str:
        """清理系统提示词"""
        if not response:
            return ""
        
        # 去除 markdown 代码块
        response = re.sub(r'```[\w]*\n?', '', response)
        response = re.sub(r'```', '', response)
        
        # 去除首尾空白
        return response.strip()
    
    # ========================================================================
    # 9. Artifact 处理
    # ========================================================================
    
    def _process_artifacts(self, fused_results: List[Dict], 
                           search_results: Dict,
                           semantic_analysis: Optional[Dict] = None) -> Dict:
        """
        分离处理内容和原始引用
        
        Args:
            fused_results: 融合后的结果
            search_results: 原始搜索结果
            semantic_analysis: 语义分析结果（可选，记录到 metadata）
            
        Returns:
            {
                "clean_context": "...",
                "raw_references": [...],
                "metadata": {...}
            }
        """
        start_time = time.time()
        logger.info("[Artifact处理] 开始")
        
        # 构建清洁上下文
        context_parts = []
        for i, r in enumerate(fused_results, 1):
            content = r.get("content", "").strip()
            if content:
                context_parts.append(f"[参考{i}]\n{content}")
        
        clean_context = "\n\n".join(context_parts)
        
        # 构建原始引用
        raw_references = []
        for r in fused_results:
            source_type = r.get("source_type", "unknown")
            ref = {
                "chunk_id": r.get("chunk_id"),
                "content": r.get("content", "")[:500],
                "source_type": source_type,
                "score": r.get("score", 0.0)
            }
            # 对于图谱关联的文本块，添加额外信息
            if source_type == "graph_chunk":
                ref["doc_id"] = r.get("doc_id", "")
                ref["from_entity"] = r.get("from_entity", "")
            raw_references.append(ref)
        
        # 收集元数据
        search_strategies = search_results.get("search_strategies", [])
        key_entities_found = []
        graph_chunks_count = 0
        
        for r in fused_results:
            source_type = r.get("source_type", "")
            if source_type == "graph_entity":
                chunk_id = r.get("chunk_id", "")
                if chunk_id.startswith("entity:"):
                    key_entities_found.append(chunk_id[7:])
            elif source_type == "graph_chunk":
                graph_chunks_count += 1
        
        metadata = {
            "total_sources": len(fused_results),
            "search_types_used": search_strategies,
            "key_entities_found": list(set(key_entities_found)),
            "graph_chunks_count": graph_chunks_count
        }
        
        # 记录语义分析结果到 metadata
        if semantic_analysis:
            metadata["semantic_analysis"] = {
                "structure": semantic_analysis.get("logic_analysis", {}).get("structure", "simple"),
                "sub_questions_count": len(semantic_analysis.get("logic_analysis", {}).get("sub_questions", [])),
                "requires_computation": semantic_analysis.get("data_analysis", {}).get("requires_computation", False),
                "computation_type": semantic_analysis.get("data_analysis", {}).get("computation_type", "none"),
                "purified_query": semantic_analysis.get("semantic_purification", {}).get("purified", ""),
                "ambiguities_resolved": semantic_analysis.get("semantic_purification", {}).get("ambiguities_resolved", [])
            }
        
        elapsed = time.time() - start_time
        logger.info(f"[Artifact处理] 完成，{len(raw_references)} 个引用，"
                   f"{graph_chunks_count} 个图谱关联文本块，耗时={elapsed:.2f}s")
        
        return {
            "clean_context": clean_context,
            "raw_references": raw_references,
            "metadata": metadata
        }
    
    # ========================================================================
    # 9. 流式生成回答
    # ========================================================================
    
    def _stream_answer(self, question: str, system_prompt: str, 
                       artifacts: Dict) -> Generator[str, None, None]:
        """
        流式生成回答
        
        Args:
            question: 用户问题
            system_prompt: 动态生成的系统提示
            artifacts: 处理后的 artifacts
            
        Yields:
            生成的文本片段
        """
        logger.info("[流式生成] 开始")
        
        clean_context = artifacts.get("clean_context", "")
        
        # 构建消息
        user_content = f"""## 参考信息
{clean_context}

## 用户问题
{question}

请基于以上参考信息回答用户问题。"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        try:
            for chunk in self.chat_client.chat_stream(messages):
                yield chunk
            logger.info("[流式生成] 完成")
        except Exception as e:
            logger.error(f"[流式生成] 失败: {e}")
            yield f"生成回答时发生错误: {str(e)}"
    
    def _generate_answer(self, question: str, system_prompt: str, 
                         artifacts: Dict) -> str:
        """
        非流式生成回答
        
        Args:
            question: 用户问题
            system_prompt: 动态生成的系统提示
            artifacts: 处理后的 artifacts
            
        Returns:
            完整回答
        """
        logger.info("[生成回答] 开始")
        
        clean_context = artifacts.get("clean_context", "")
        
        user_content = f"""## 参考信息
{clean_context}

## 用户问题
{question}

请基于以上参考信息回答用户问题。"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        try:
            answer = self.chat_client.chat(messages)
            logger.info(f"[生成回答] 完成，长度={len(answer)}")
            return answer
        except Exception as e:
            logger.error(f"[生成回答] 失败: {e}")
            return f"生成回答时发生错误: {str(e)}"
    
    # ========================================================================
    # 10. 主入口方法
    # ========================================================================
    
    def query(self, kb_id: str, question: str, stream: bool = False):
        """
        主查询方法 - 完整流程编排
        
        Args:
            kb_id: 知识库 ID
            question: 用户问题
            stream: 是否流式返回
            
        Returns:
            stream=False: dict {answer, sources, artifacts, intent, evaluation, iterations}
            stream=True: Generator yielding chunks
        """
        start_time = time.time()
        logger.info(f"[AgenticRAG] 开始查询: kb_id={kb_id}, question='{question[:50]}...', stream={stream}")
        
        if stream:
            return self._query_stream(kb_id, question)
        else:
            return self._query_sync(kb_id, question, start_time)
    
    def _query_stream(self, kb_id: str, question: str) -> Generator[Dict, None, None]:
        """流式查询实现"""
        start_time = time.time()
        
        # 1. 意图识别
        intent_result = self._identify_intent(question)
        yield {"type": "intent", "data": intent_result}
        
        # 2. 如果是工具调用
        if intent_result.get("intent") == "tool":
            tool_name = intent_result.get("tool_name")
            tool_args = intent_result.get("tool_args", {})
            
            if tool_name:
                tool_result = self._execute_tool(tool_name, tool_args, kb_id)
                yield {"type": "tool_result", "data": tool_result}
                yield {"type": "done", "data": {
                    "answer": json.dumps(tool_result, ensure_ascii=False, indent=2),
                    "sources": [],
                    "artifacts": {},
                    "intent": intent_result,
                    "semantic_analysis": {},
                    "evaluation": {},
                    "iterations": 0
                }}
                return
        
        # 2.5 语义分析（新增）
        semantic_analysis = self._semantic_analysis(question, intent_result)
        yield {"type": "semantic_analysis", "data": semantic_analysis}
        
        # 3. 检索流程
        # 3a. 初步查询（传入语义分析结果）
        search_results = self._initial_search(kb_id, intent_result, semantic_analysis)
        yield {"type": "search", "data": {
            "phase": "initial",
            "count": len(search_results.get("results", [])),
            "strategies": search_results.get("search_strategies", [])
        }}
        
        # 3b. 结果评估与扩展搜索循环（传入语义分析结果）
        evaluation = self._evaluate_results(question, intent_result, search_results, semantic_analysis)
        yield {"type": "evaluation", "data": evaluation}
        
        iterations = 0
        used_strategies = list(search_results.get("search_strategies", []))
        
        while not evaluation.get("satisfied", True) and iterations < self.MAX_EXPANSION_ITERATIONS:
            iterations += 1
            logger.info(f"[AgenticRAG] 扩展搜索迭代 {iterations}/{self.MAX_EXPANSION_ITERATIONS}")
            
            search_results = self._expand_search(kb_id, evaluation, search_results, used_strategies)
            yield {"type": "search", "data": {
                "phase": f"expansion_{iterations}",
                "count": len(search_results.get("results", [])),
                "strategies": search_results.get("search_strategies", [])
            }}
            
            used_strategies = list(search_results.get("search_strategies", []))
            evaluation = self._evaluate_results(question, intent_result, search_results, semantic_analysis)
            yield {"type": "evaluation", "data": evaluation}
        
        # 3c. 文本融合
        fused_results = self._fuse_results(search_results.get("results", []))
        
        # 3d. 自我反思（传入语义分析结果）
        system_prompt = self._self_reflect(question, intent_result, evaluation, fused_results, semantic_analysis)
        
        # 3e. Artifact 处理（传入语义分析结果）
        artifacts = self._process_artifacts(fused_results, search_results, semantic_analysis)
        
        # 3f. 流式生成回答
        full_answer = ""
        for token in self._stream_answer(question, system_prompt, artifacts):
            full_answer += token
            yield {"type": "token", "data": token}
        
        # 最终结果
        elapsed = time.time() - start_time
        logger.info(f"[AgenticRAG] 流式查询完成，总耗时={elapsed:.2f}s")
        
        yield {"type": "done", "data": {
            "answer": full_answer,
            "sources": artifacts.get("raw_references", []),
            "artifacts": artifacts,
            "intent": intent_result,
            "semantic_analysis": semantic_analysis,
            "evaluation": evaluation,
            "iterations": iterations
        }}
    
    def _query_sync(self, kb_id: str, question: str, start_time: float) -> Dict:
        """同步查询实现"""
        
        # 1. 意图识别
        intent_result = self._identify_intent(question)
        
        # 2. 如果是工具调用
        if intent_result.get("intent") == "tool":
            tool_name = intent_result.get("tool_name")
            tool_args = intent_result.get("tool_args", {})
            
            if tool_name:
                tool_result = self._execute_tool(tool_name, tool_args, kb_id)
                return {
                    "answer": json.dumps(tool_result, ensure_ascii=False, indent=2),
                    "sources": [],
                    "artifacts": {},
                    "intent": intent_result,
                    "semantic_analysis": {},
                    "evaluation": {},
                    "iterations": 0
                }
        
        # 2.5 语义分析（新增）
        semantic_analysis = self._semantic_analysis(question, intent_result)
        
        # 3. 检索流程
        # 3a. 初步查询（传入语义分析结果）
        search_results = self._initial_search(kb_id, intent_result, semantic_analysis)
        
        # 3b. 结果评估与扩展搜索循环（传入语义分析结果）
        evaluation = self._evaluate_results(question, intent_result, search_results, semantic_analysis)
        
        iterations = 0
        used_strategies = list(search_results.get("search_strategies", []))
        
        while not evaluation.get("satisfied", True) and iterations < self.MAX_EXPANSION_ITERATIONS:
            iterations += 1
            logger.info(f"[AgenticRAG] 扩展搜索迭代 {iterations}/{self.MAX_EXPANSION_ITERATIONS}")
            
            search_results = self._expand_search(kb_id, evaluation, search_results, used_strategies)
            used_strategies = list(search_results.get("search_strategies", []))
            evaluation = self._evaluate_results(question, intent_result, search_results, semantic_analysis)
        
        # 3c. 文本融合
        fused_results = self._fuse_results(search_results.get("results", []))
        
        # 3d. 自我反思（传入语义分析结果）
        system_prompt = self._self_reflect(question, intent_result, evaluation, fused_results, semantic_analysis)
        
        # 3e. Artifact 处理（传入语义分析结果）
        artifacts = self._process_artifacts(fused_results, search_results, semantic_analysis)
        
        # 3f. 生成回答
        answer = self._generate_answer(question, system_prompt, artifacts)
        
        elapsed = time.time() - start_time
        logger.info(f"[AgenticRAG] 同步查询完成，总耗时={elapsed:.2f}s")
        
        return {
            "answer": answer,
            "sources": artifacts.get("raw_references", []),
            "artifacts": artifacts,
            "intent": intent_result,
            "semantic_analysis": semantic_analysis,
            "evaluation": evaluation,
            "iterations": iterations,
            "retrieved_results": {
                "vector_results": search_results.get("raw_results", {}).get("vector", []),
                "fulltext_results": search_results.get("raw_results", {}).get("fulltext", []),
                "graph_results": search_results.get("raw_results", {}).get("graph", [])
            }
        }
    
    def query_with_results(self, kb_id: str, question: str) -> Dict:
        """
        查询并返回最终检索到的原始结果
        
        与 query 不同，这个方法专注于返回检索到的所有原始数据，
        包括各检索源的原始结果、融合后的结果、以及最终回答。
        
        Args:
            kb_id: 知识库 ID
            question: 用户问题
            
        Returns:
            {
                "answer": "最终回答",
                "retrieved_results": {
                    "vector_results": [...],      # 向量检索原始结果
                    "fulltext_results": [...],    # 全文检索原始结果
                    "graph_results": {...},       # 图谱检索原始结果
                },
                "fused_results": [...],           # 融合去重后的结果
                "intent": {...},                  # 意图识别结果
                "evaluation": {...},              # 评估结果
                "artifacts": {...},               # Artifact 处理结果
                "search_strategies": [...],       # 使用的检索策略
                "expansion_count": int,           # 扩展搜索次数
                "total_chunks_found": int         # 总共找到的文本块数量
            }
        """
        start_time = time.time()
        logger.info(f"[AgenticRAG] query_with_results 开始: kb_id={kb_id}, question='{question[:50]}...'")
        
        # 1. 意图识别
        intent_result = self._identify_intent(question)
        
        # 2. 如果是工具调用，直接返回工具结果
        if intent_result.get("intent") == "tool":
            tool_name = intent_result.get("tool_name")
            tool_args = intent_result.get("tool_args", {})
            
            if tool_name:
                tool_result = self._execute_tool(tool_name, tool_args, kb_id)
                return {
                    "answer": json.dumps(tool_result, ensure_ascii=False, indent=2),
                    "retrieved_results": {
                        "vector_results": [],
                        "fulltext_results": [],
                        "graph_results": []
                    },
                    "fused_results": [],
                    "intent": intent_result,
                    "semantic_analysis": {},
                    "evaluation": {},
                    "artifacts": {},
                    "search_strategies": [],
                    "expansion_count": 0,
                    "total_chunks_found": 0
                }
        
        # 2.5 语义分析（新增）
        semantic_analysis = self._semantic_analysis(question, intent_result)
        
        # 3. 初步查询（传入语义分析结果）
        search_results = self._initial_search(kb_id, intent_result, semantic_analysis)
        
        # 4. 结果评估与扩展搜索循环（传入语义分析结果）
        evaluation = self._evaluate_results(question, intent_result, search_results, semantic_analysis)
        
        expansion_count = 0
        used_strategies = list(search_results.get("search_strategies", []))
        
        while not evaluation.get("satisfied", True) and expansion_count < self.MAX_EXPANSION_ITERATIONS:
            expansion_count += 1
            logger.info(f"[AgenticRAG] 扩展搜索迭代 {expansion_count}/{self.MAX_EXPANSION_ITERATIONS}")
            
            search_results = self._expand_search(kb_id, evaluation, search_results, used_strategies)
            used_strategies = list(search_results.get("search_strategies", []))
            evaluation = self._evaluate_results(question, intent_result, search_results, semantic_analysis)
        
        # 5. 文本融合
        fused_results = self._fuse_results(search_results.get("results", []))
        
        # 6. 自我反思（传入语义分析结果）
        system_prompt = self._self_reflect(question, intent_result, evaluation, fused_results, semantic_analysis)
        
        # 7. Artifact 处理（传入语义分析结果）
        artifacts = self._process_artifacts(fused_results, search_results, semantic_analysis)
        
        # 8. 生成回答
        answer = self._generate_answer(question, system_prompt, artifacts)
        
        elapsed = time.time() - start_time
        logger.info(f"[AgenticRAG] query_with_results 完成，总耗时={elapsed:.2f}s")
        
        # 提取原始检索结果
        raw_results = search_results.get("raw_results", {})
        total_chunks = (len(raw_results.get("vector", [])) + 
                        len(raw_results.get("fulltext", [])) + 
                        len(raw_results.get("graph", [])))
        
        return {
            "answer": answer,
            "retrieved_results": {
                "vector_results": raw_results.get("vector", []),
                "fulltext_results": raw_results.get("fulltext", []),
                "graph_results": raw_results.get("graph", [])
            },
            "fused_results": fused_results,
            "intent": intent_result,
            "semantic_analysis": semantic_analysis,
            "evaluation": evaluation,
            "artifacts": artifacts,
            "search_strategies": search_results.get("search_strategies", []),
            "expansion_count": expansion_count,
            "total_chunks_found": total_chunks
        }
    
    def simple_search(self, kb_id: str, query: str, 
                      search_type: str = "vector", top_k: int = 5) -> Dict:
        """
        简单检索（不使用 Agent，直接调用单一检索工具）
        
        Args:
            kb_id: 知识库 ID
            query: 查询文本
            search_type: 检索类型，可选 "vector"/"fulltext"/"graph"
            top_k: 返回结果数量
            
        Returns:
            检索结果
        """
        logger.info(f"简单检索: kb_id={kb_id}, type={search_type}, query='{query[:50]}...'")
        
        type_to_tool = {
            "vector": "vector_search",
            "fulltext": "fulltext_search",
            "graph": "graph_search"
        }
        
        tool_name = type_to_tool.get(search_type, "vector_search")
        
        if tool_name not in TOOL_MAP:
            logger.warning(f"未知的检索类型: {search_type}，使用默认向量检索")
            tool_name = "vector_search"
        
        try:
            tool_func = TOOL_MAP[tool_name]
            results = tool_func(kb_id=kb_id, query=query, top_k=top_k)
            
            return {
                "search_type": search_type,
                "results": results
            }
        except Exception as e:
            logger.error(f"简单检索失败: {e}")
            raise
    
    # ========================================================================
    # 辅助方法
    # ========================================================================
    
    def _parse_json_response(self, response: str) -> Optional[Dict]:
        """
        解析 LLM 响应中的 JSON
        
        处理可能的 markdown 代码块包裹
        """
        if not response:
            return None
        
        # 尝试直接解析
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        
        # 尝试提取 markdown 代码块中的 JSON
        patterns = [
            r'```json\s*([\s\S]*?)\s*```',
            r'```\s*([\s\S]*?)\s*```',
            r'\{[\s\S]*\}'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response)
            if match:
                try:
                    json_str = match.group(1) if '```' in pattern else match.group(0)
                    return json.loads(json_str)
                except (json.JSONDecodeError, IndexError):
                    continue
        
        logger.warning(f"无法解析 JSON 响应: {response[:200]}...")
        return None


# ============================================================================
# 单例工厂函数
# ============================================================================

_agentic_rag_instance: Optional[AgenticRAG] = None


def get_agentic_rag() -> AgenticRAG:
    """获取 AgenticRAG 单例"""
    global _agentic_rag_instance
    if _agentic_rag_instance is None:
        _agentic_rag_instance = AgenticRAG()
    return _agentic_rag_instance
