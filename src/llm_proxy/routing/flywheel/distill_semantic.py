"""Offline distillation of the folded semantic head (Signal C) from Model2Vec.

Development-only CLI: fetches/caches public datasets, generates synthetic
prompts, decontaminates against eval corpora, fits tier/escalation/task linear
heads on online-identical mean-pooled embeddings, and packs ``W @ e_t`` rows as
int16 into the bundled asset. numpy/model2vec/scikit-learn stay function-local
and are never runtime dependencies.
"""

import argparse
import ast
import csv
import gzip
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import platformdirs

from llm_proxy.routing.semantic_local import (
    ESC_LOGIT_IDX,
    N_LOGITS,
    N_TIER_LOGITS,
    TASK_OFFSET,
    LocalSemanticSignal,
    VocabView,
    extract_lexical_units,
    lookup_keys,
    pack_folded_asset,
)
from llm_proxy.routing.types import LEGACY_TASK_TYPE_ALIASES, TASK_TYPES

TIER_NAMES: tuple[str, ...] = ("SIMPLE", "MEDIUM", "COMPLEX")
TASK_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(TASK_TYPES)}
CODING = TASK_INDEX["coding"]
FRONTEND = TASK_INDEX["frontend_ui"]
GRAPHICS_3D = TASK_INDEX["graphics_3d"]
MATH = TASK_INDEX["math_reasoning"]
FACTUAL = TASK_INDEX["factual_qa"]
CREATIVE_WRITING = TASK_INDEX["creative_writing"]
TRANSLATION = TASK_INDEX["translation"]
EXTRACT = TASK_INDEX["extraction_format"]
ANALYSIS = TASK_INDEX["analysis_strategy"]
GENERAL = TASK_INDEX["general"]

SIMPLE = 0
MEDIUM = 1
COMPLEX = 2

MAX_CHARS = 16000
EVAL_PROMPT_PREFIX = 120
EVAL_PROMPT_PREFIX_LONG = 150

REPO_ROOT = Path(__file__).resolve().parents[4]
EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
ASSET_OUT = Path(__file__).resolve().parents[1] / "assets" / "semantic_head.bin"
CACHE_DIR = Path(platformdirs.user_cache_dir("llm-proxy", "llm-proxy")) / "routing-distill" / "raw"
REPORT_OUT = CACHE_DIR.parent / "distill_report.json"
FLYWHEEL_DIR = Path("~/.local/share/llm-proxy/routing-flywheel").expanduser()

# Eval corpora provenance (eval/README.md + corpus/README.md, builders):
# open-source-103 draws from google/simpleqa-verified, openai/gsm8k test,
# openai/openai_humaneval test, google/boolq train, stanfordnlp/coqa train,
# NousResearch/hermes-function-calling-v1; complex-situations-98 adds
# openai/mrcr, hotpotqa/hotpot_qa distractor validation,
# nmayorga7/multichallenge, zai-org/LongBench-v2, HuggingFaceH4/MATH-500 and
# AI-MO/aimo-validation-aime. Training sources below avoid every one of those
# dataset+split combinations; prompt text overlap is filtered again below.
DATASET_SOURCES: tuple[dict[str, Any], ...] = (
    # Modern multi-domain / real user prompts (2024-2026)
    {
        "name": "tulu3",
        "dataset": "allenai/tulu-3-sft-mixture",
        "config": "default",
        "split": "train",
        "pages": 16,
    },
    {
        "name": "smol_everyday",
        "dataset": "HuggingFaceTB/smoltalk",
        "config": "everyday-conversations",
        "split": "train",
        "pages": 12,
    },
    {
        "name": "smol_constraints",
        "dataset": "HuggingFaceTB/smoltalk",
        "config": "smol-constraints",
        "split": "train",
        "pages": 10,
    },
    {
        "name": "smol_rewrite",
        "dataset": "HuggingFaceTB/smoltalk",
        "config": "smol-rewrite",
        "split": "train",
        "pages": 10,
    },
    {
        "name": "smol_summarize",
        "dataset": "HuggingFaceTB/smoltalk",
        "config": "smol-summarize",
        "split": "train",
        "pages": 8,
    },
    {
        "name": "smol_apigen",
        "dataset": "HuggingFaceTB/smoltalk",
        "config": "apigen-80k",
        "split": "train",
        "pages": 12,
    },
    # Coding & debugging
    {
        "name": "codefeedback",
        "dataset": "m-a-p/CodeFeedback-Filtered-Instruction",
        "config": "default",
        "split": "train",
        "pages": 14,
    },
    {
        "name": "sql",
        "dataset": "b-mc2/sql-create-context",
        "config": "default",
        "split": "train",
        "pages": 8,
    },
    {
        "name": "ultrainteract",
        "dataset": "openbmb/UltraInteract_sft",
        "config": "default",
        "split": "train",
        "pages": 6,
    },
    # Frontend UI
    {
        "name": "websight",
        "dataset": "HuggingFaceM4/WebSight",
        "config": "v0.2",
        "split": "train",
        "pages": 12,
    },
    # 3D modeling / Blender / Three.js / CAD
    {
        "name": "blender_bpy",
        "dataset": "naazimsnh02/blender-bpy-scripts",
        "config": "freeform",
        "split": "train",
        "pages": 12,
    },
    {
        "name": "threejs_scenes",
        "dataset": "ccore/ThreeJS-3D-Scenes-v2",
        "config": "default",
        "split": "train",
        "pages": 12,
    },
    {
        "name": "cad_coder",
        "dataset": "gudo7208/CAD-Coder",
        "config": "default",
        "split": "train",
        "pages": 8,
    },
    # Math & Factual QA
    {
        "name": "dolly",
        "dataset": "databricks/databricks-dolly-15k",
        "config": "default",
        "split": "train",
        "pages": 12,
    },
    {
        "name": "trivia",
        "dataset": "mandarjoshi/trivia_qa",
        "config": "rc.nocontext",
        "split": "validation",
        "pages": 36,
    },
    {
        "name": "squad",
        "dataset": "rajpurkar/squad",
        "config": "plain_text",
        "split": "train",
        "pages": 20,
    },
    {
        "name": "gsm8k",
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "pages": 16,
    },
    {
        "name": "openmath",
        "dataset": "nvidia/OpenMathReasoning",
        "config": "default",
        "split": "cot",
        "pages": 14,
    },
    # Creative writing & Translation (2024 human-verified WMT24++ + WMT19)
    {
        "name": "writingprompts",
        "dataset": "euclaise/writingprompts",
        "config": "default",
        "split": "train",
        "pages": 10,
    },
    {
        "name": "wmt24pp_zh",
        "dataset": "google/wmt24pp",
        "config": "en-zh_CN",
        "split": "train",
        "pages": 10,
    },
    {
        "name": "wmt24pp_ja",
        "dataset": "google/wmt24pp",
        "config": "en-ja_JP",
        "split": "train",
        "pages": 8,
    },
    {
        "name": "wmt24pp_fr",
        "dataset": "google/wmt24pp",
        "config": "en-fr_FR",
        "split": "train",
        "pages": 8,
    },
    {
        "name": "wmt19_zh_en",
        "dataset": "wmt/wmt19",
        "config": "zh-en",
        "split": "train",
        "pages": 10,
    },
    # Finance / Legal analysis & Structured extraction
    {
        "name": "sujet_finance",
        "dataset": "sujet-ai/Sujet-Finance-Instruct-177k",
        "config": "default",
        "split": "train",
        "pages": 16,
    },
    {
        "name": "legal_qa",
        "dataset": "dzunggg/legal-qa-v1",
        "config": "default",
        "split": "train",
        "pages": 10,
    },
    # High-quality Chinese corpora (COIG-CQIA splits + Evol-ZH)
    {
        "name": "coig_zhihu",
        "dataset": "m-a-p/COIG-CQIA",
        "config": "zhihu",
        "split": "train",
        "pages": 12,
    },
    {
        "name": "coig_segmentfault",
        "dataset": "m-a-p/COIG-CQIA",
        "config": "segmentfault",
        "split": "train",
        "pages": 10,
    },
    {
        "name": "coig_finance",
        "dataset": "m-a-p/COIG-CQIA",
        "config": "finance",
        "split": "train",
        "pages": 8,
    },
    {
        "name": "coig_xhs",
        "dataset": "m-a-p/COIG-CQIA",
        "config": "xhs",
        "split": "train",
        "pages": 8,
    },
    {
        "name": "coig_exam",
        "dataset": "m-a-p/COIG-CQIA",
        "config": "exam",
        "split": "train",
        "pages": 6,
    },
    {
        "name": "evol_zh",
        "dataset": "FreedomIntelligence/evol-instruct-chinese",
        "config": "default",
        "split": "train",
        "pages": 12,
    },
)


@dataclass(slots=True)
class Example:
    prompt: str
    tier: int
    task: int
    source: str


@dataclass(slots=True)
class SoftExample:
    """External supervision row: preference / judge probabilities, not one-hots."""

    prompt: str
    tier_probs: tuple[float, ...] | None
    task_probs: tuple[float, ...] | None
    escalation_prob: float | None
    source: str
    weight: float = 1.0


@dataclass(slots=True)
class SoftLabel:
    """Normalized target of one external record before per-prompt averaging."""

    prompt: str
    tier_probs: tuple[float, ...] | None
    task_probs: tuple[float, ...] | None
    escalation_prob: float | None
    tier_probs_explicit: bool = False


# ---------------------------------------------------------------------------
# Text / label heuristics
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")

_EN_3D_RE = re.compile(
    r"\b(?:blender|bpy|geometry nodes?|three\.?js|webgl|webgpu|glsl|hlsl|shader|"
    r"openscad|cadquery|cad[- ]query|3d model\w*|3d scene|3d mesh|3d render\w*|"
    r"pbr material|uv unwrap\w*|retopology|rigging|armature|subdivision surface|"
    r"boolean modifier|bevel modifier|extrude|low[- ]poly|voxel|raymarching|"
    r"ray ?tracing|babylon\.?js|react three fiber|r3f|unity3d|unreal engine|"
    r"godot|houdini|maya|cinema 4d|zbrush|glb|gltf|obj mesh|stl mesh|cycles|eevee)\b",
    re.I,
)
_EN_3D_HARD_RE = re.compile(
    r"\b(?:procedural|geometry nodes?|custom shader|glsl|hlsl|raymarching|pbr|"
    r"retopology|rigging|inverse kinematics|armature|weight paint|baking|cycles|"
    r"animation|instancing|scatter|terrain|architecture|parametric|assembly|"
    r"exploded view|boolean|physics|cloth simulation|fluid simulation|headless|"
    r"lighting setup|camera rig|multi[- ]part|subdivision)\b",
    re.I,
)
_EN_FRONTEND_RE = re.compile(
    r"\b(?:html|css|scss|sass|tailwind|react|vue|svelte|next\.js|nuxt|jsx|tsx|dom|"
    r"ui component|web app|webapp|landing page|homepage|navbar|sidebar|modal|dialog|"
    r"dropdown|tooltip|flexbox|css grid|responsive layout|dark mode|wireframe|stylesheet|"
    r"svg|canvas|d3\.js|recharts|echarts|chart\.js|data visualization|dataviz|"
    r"dashboard ui|frontend|front[- ]end|accessibility|aria|keyframes|hover state)\b",
    re.I,
)
_EN_FRONTEND_HARD_RE = re.compile(
    r"\b(?:design system|interactive dashboard|virtualiz\w*|drag[- ]and[- ]drop|"
    r"accessibility|wcag|keyboard navigation|state machine|real[- ]time chart|"
    r"responsive grid|micro[- ]interaction|theme tokens?|multi[- ]view|animation|"
    r"component library|ssr|hydration|performance budget|cross[- ]browser)\b",
    re.I,
)
_EN_CODE_RE = re.compile(
    r"\b(?:python|java|javascript|typescript|c\+\+|rust|golang|sql|bash|"
    r"django|flask|numpy|pandas|function|method|class|code|program|script|algorithm|"
    r"implementation|implement|debug|refactor|regex|api|endpoint|unit test|unit tests|"
    r"parser|compiler|library|module|cli|database|schema|docker|kubernetes|git|query)\b",
    re.I,
)
_EN_CODE_HARD_RE = re.compile(
    r"\b(?:thread[- ]safe|thread safe|concurrent|deadlock|race condition|distributed|"
    r"system design|architecture|production|unit tests|test suite|benchmark|optimize|"
    r"migrat\w*|end[- ]to[- ]end|scheduler|rate limiter|lru cache|ttl|multi[- ]tenant|"
    r"fault[- ]tolerant|backpressure|pipeline|event[- ]driven|microservice|sharding|"
    r"idempoten\w*|rollback|failover|harden\w*|scalab\w+|high[- ]availability)\b",
    re.I,
)
_EN_TRANSLATE_RE = re.compile(
    r"\b(?:translate|translation|localize|localise|localization|localisation|bilingual|"
    r"(?:in|into|to) (?:chinese|mandarin|spanish|french|german|japanese|korean|"
    r"russian|italian|portuguese|arabic|english))\b",
    re.I,
)
_EN_TRANSLATE_HARD_RE = re.compile(
    r"\b(?:terminology|glossary|idioms?|nuances?|register|formal tone|style guide|"
    r"localiz\w+|localis\w+|preserve .* formatting|cultural adaptation|footnotes?|"
    r"two audiences|bilingual glossary)\b",
    re.I,
)
_EN_SUMMARIZE_RE = re.compile(
    r"\b(?:summarize|summarise|summary|tl;dr|condense|abstract|key points|bullet points)\b",
    re.I,
)
_EN_WRITING_RE = re.compile(
    r"\b(?:write|compose|draft|create|generate|produce|rewrite|polish)\b.*\b(?:poem|story|essay|"
    r"letter|email|post|blog|article|song|dialogue|report|paragraph|sentence|summary|headline|"
    r"caption|speech|script|novel|tweet|message|proposal|memo|copy|outline|plan|narrative)\b",
    re.I,
)
_EN_WRITING_HARD_RE = re.compile(
    r"\b(?:at least \d+ words|\d{3,}[- ]word|in \d{3,} words|citations?|references|"
    r"executive summary|sections?|appendix|report|whitepaper|case study|"
    r"style guide|tone and style|multiple audiences)\b",
    re.I,
)
_EN_MATH_RE = re.compile(
    r"\b(?:solve|calculate|compute|evaluate|derive|prove|equation|algebra|geometry|"
    r"probability|integral|derivative|limit|series|sum of|product of|prime|factorial|"
    r"combinatorial|permutation|modulo|polynomial|matrix|eigenvalue|theorem|lemma|"
    r"conjecture|percentage|percent|ratio|speed|distance|interest|area|volume|perimeter|"
    r"average|mean|median|variance|sequence|recurrence|optimization|maximize|minimize)\b",
    re.I,
)
_EN_MATH_HARD_RE = re.compile(
    r"\b(?:prove|derive|theorem|lemma|integral|derivative|combinatorial|probability|"
    r"olympiad|competition|recurrence|eigenvalue|polynomial|maximize|minimize|"
    r"step[- ]by[- ]step|justify|closed form|converg\w+|irrational|prime|limit)\b",
    re.I,
)
_EN_EXTRACT_RE = re.compile(
    r"\b(?:extract|classify|categorize|categorise|convert|format|parse|json|csv|yaml|"
    r"markdown|table|list the|identify|sentiment|label|tag|normalize|structured|"
    r"schema|fields?|attributes?|entities)\b",
    re.I,
)
_EN_EXTRACT_HARD_RE = re.compile(
    r"\b(?:heterogeneous|reconcile|reconciliation|multi[- ]table|multiple sources|"
    r"schema migration|normalize|canonical|deduplicat\w+|cross[- ]reference|"
    r"audit trail|validation rules|mapping rules|nested|graph)\b",
    re.I,
)
_EN_FACTUAL_RE = re.compile(
    r"^(?:who|what|when|where|which|why|how|define|explain|describe|name|tell me|"
    r"is |are |did |does |can )|"
    r"\b(?:define|explain|describe|difference between|how does|how do|why does)\b",
    re.I,
)
_EN_FACTUAL_HARD_RE = re.compile(
    r"\b(?:analy[sz]e|historical causes|consequences|compare .* (?:systems?|economies|"
    r"approaches|frameworks?|movements?)|scholarly|cite|in depth|comprehensive|"
    r"multi[- ](?:step|hop|source|faceted)|three regions|three interpretations|"
    r"long[- ]term|implications)\b",
    re.I,
)
_EN_ANALYSIS_RE = re.compile(
    r"\b(?:strategy|strategic|business plan|business model|swot|competitive analysis|"
    r"market entry|market sizing|pricing strategy|financial analysis|roi|ebitda|"
    r"gross margin|operating margin|valuation|due diligence|risk assessment|"
    r"risk matrix|governance framework|policy analysis|regulatory|compliance|"
    r"legal review|contract risk|30-60-90|decision framework|cost[- ]benefit|"
    r"stakeholder|okr|kpi|supply chain|go[- ]to[- ]market|unit economics|"
    r"sensitivity analysis|operational roadmap)\b",
    re.I,
)
_EN_ANALYSIS_HARD_RE = re.compile(
    r"\b(?:governance framework|30-60-90|multi[- ]stage|sensitivity analysis|"
    r"due diligence|regulatory|compliance|risk matrix|scenario analysis|"
    r"stakeholder|capital allocation|trade[- ]offs?|unit economics|m&a|"
    r"counterexamples?|under uncertainty|reversal criteria|go[- ]to[- ]market)\b",
    re.I,
)
_EN_GENERAL = re.compile(r"\b(?:hello|hi|hey|thanks|thank you|good morning|good night)\b", re.I)
_EN_TOOL_ACTION_RE = re.compile(
    r"^\s*(?:set|turn|adjust|open|close|click|rename|move|copy|delete|continue|schedule|"
    r"toggle|start|stop|play|pause|check|show|hide|add|remove|update|change|print|resume)\b",
    re.I,
)
_EN_GENERAL_HARD_RE = re.compile(
    r"\b(?:system design|disaster recovery|multi[- ]region|governance framework|"
    r"30-60-90|strategy|architecture|migrate|migration|trade[- ]offs?|failover|"
    r"multi[- ]constraint|resourcing|stakeholder|evaluate .* claim|"
    r"causal chain|counterexample|assumptions)\b",
    re.I,
)

_ZH_3D_RE = re.compile(
    r"blender|bpy|几何节点|三维|3d\s*(?:建模|模型|场景|渲染|动画|网格|打印|视图)|"
    r"three\.?js|webgl|webgpu|glsl|hlsl|着色器|shader|openscad|cadquery|参数化建模|"
    r"拓扑|重布线|uv\s*展开|材质|pbr|绑定|骨骼|蒙皮|细分曲面|布尔运算|倒角|挤出|"
    r"低多边形|low[- ]poly|体素|光线追踪|godot|unity|虚幻引擎|houdini|maya|c4d|"
    r"gltf|glb|cycles|eevee",
    re.I,
)
_ZH_3D_HARD_RE = re.compile(
    r"程序化|几何节点|自定义着色器|glsl|hlsl|光线追踪|pbr|拓扑|重布线|骨骼|反向动力学|"
    r"蒙皮|烘焙|渲染管线|实例化|建筑|参数化|装配|爆炸图|布尔|物理模拟|布料模拟|流体|"
    r"多部件|灯光布置|动画绑定",
    re.I,
)
_ZH_FRONTEND_RE = re.compile(
    r"前端|界面|网页|着陆页|官网|组件|样式|布局|响应式|导航栏|侧边栏|弹窗|对话框|"
    r"卡片|暗色模式|深色模式|可视化|图表|仪表盘界面|动效|动画|无障碍|css|html|"
    r"tailwind|react|vue|svelte|flexbox|grid|svg|echarts|recharts|d3",
    re.I,
)
_ZH_FRONTEND_HARD_RE = re.compile(
    r"设计系统|虚拟滚动|拖拽排序|无障碍|键盘导航|实时图表|多视图|交互式仪表盘|"
    r"主题变量|组件库|状态机|性能优化|跨浏览器|响应式网格|动效规范",
)
_ZH_CODE_RE = re.compile(
    r"代码|函数|程序|算法|脚本|调试|单元测试|重构|解析器|编译器|数据库|并发|线程|分布式|"
    r"系统设计|架构|缓存|限流|调度器|命令行|源代码|编程语言|数据结构|正则表达式|微服务|"
    r"python|java|sql|javascript|typescript|golang|rust|docker|kubernetes|\bapi\b",
    re.I,
)
_ZH_CODE_HARD_RE = re.compile(
    r"线程安全|高并发|并发|分布式|死锁|竞态|单元测试|完整实现|生产环境|迁移|重构|优化|"
    r"调度器|限流|缓存|高可用|容错|多租户|端到端|解析器|编译器|管道|要求|约束|"
    r"系统设计|架构|微服务|分片|幂等|回滚|故障转移",
)
_ZH_MATH_RE = re.compile(
    r"计算|求解|方程|证明|概率|积分|导数|极限|级数|数列|几何|代数|多项式|矩阵|质数|"
    r"因数|余数|排列|组合|百分比|比例|速度|距离|面积|体积|平均数|中位数|方差|最值|"
    r"不等式|三角函数|微积分|线性代数",
)
_ZH_MATH_HARD_RE = re.compile(
    r"证明|推导|积分|导数|极限|级数|排列组合|概率|奥数|竞赛|多项式|矩阵|最值|闭合形式|"
    r"每一步|归纳法|反证法|不等式|解析几何",
)
_ZH_TRANSLATE_RE = re.compile(
    r"翻译|译成|译为|中译英|英译中|日译中|中译日|本地化|双语对照|"
    r"翻成(?:中文|英文|英语|日语|法语|德语|韩语|西班牙语)"
)
_ZH_TRANSLATE_HARD_RE = re.compile(
    r"术语表?|专业术语|保留格式|文化适配|本地化|语气|受众|注释|成语|惯用语|双语对照|风格指南"
)
_ZH_WRITING_RE = re.compile(
    r"总结|摘要|概括|改写|润色|作文|邮件|文案|故事|诗歌|文章|报告|剧本|演讲稿|"
    r"段落|字数|撰写|起草|创作|README|博客|新闻稿|说明文|小说|散文",
    re.I,
)
_ZH_WRITING_HARD_RE = re.compile(
    r"\d{3,}\s*字|至少\s*\d+\s*字|章节|附录|参考文献|引用|citation|executive summary|"
    r"多(?:个|种)约束|格式要求|语气|受众",
    re.I,
)
_ZH_EXTRACT_RE = re.compile(
    r"提取|抽取|分类|归类|转换|格式化|解析|表格|列出|识别|判断|标注|整理|归纳|映射|"
    r"结构化|json|csv|yaml|字段|属性|实体|清洗",
    re.I,
)
_ZH_EXTRACT_HARD_RE = re.compile(
    r"多表|异构|核对|对账|规范化|去重|跨表|关联|审计|校验规则|映射规则|嵌套|图谱|"
    r"冲突|合并|迁移",
)
_ZH_FACTUAL_RE = re.compile(
    r"什么是|是谁|哪一年|哪年|哪个|哪里|为什么|为何|介绍|解释|说明|定义|历史|位于|首都|"
    r"作者|原理|区别|如何|怎样|有什么|产生|影响|原因|作用|特点|哪些",
)
_ZH_FACTUAL_HARD_RE = re.compile(
    r"分析|比较.*(?:体系|经济|制度|方法|框架|运动)|历史原因|深远影响|综合|全面|"
    r"多角度|长期|文献|学术|三点|三个方面|来龙去脉",
)
_ZH_ANALYSIS_RE = re.compile(
    r"战略|策略|商业分析|商业计划|商业模式|市场分析|市场进入|竞品分析|财务分析|"
    r"投资回报|定价策略|毛利率|净利率|估值|尽职调查|风险评估|风险矩阵|治理框架|"
    r"政策分析|监管|合规|法务|合同风险|30-60-90|决策框架|成本效益|干系人|"
    r"供应链|单位经济|敏感性分析|运营路线图|swot|roi|kpi|okr",
    re.I,
)
_ZH_ANALYSIS_HARD_RE = re.compile(
    r"治理框架|30-60-90|多阶段|敏感性分析|尽职调查|监管|合规|风险矩阵|情景分析|"
    r"资本配置|权衡取舍|单位经济|并购|反例|不确定性|回退条件|市场进入策略",
)
_ZH_GENERAL_RE = re.compile(
    r"^(?:你好|您好|嗨|谢谢|再见|早上好|晚上好|晚安|在吗|哈喽)[！!。.,\s]*$"
)
_ZH_TOOL_ACTION_RE = re.compile(
    r"^\s*(?:设置|打开|关闭|调整|点击|重命名|移动|复制|删除|继续|安排|切换|开始|停止|"
    r"播放|暂停|查看|显示|添加|移除|更新|修改|打印|恢复)"
)
_ZH_GENERAL_HARD_RE = re.compile(
    r"系统设计|容灾|跨区域|治理框架|30-60-90|策略|架构|迁移|取舍|故障转移|"
    r"多约束|资源投入|评估.*观点|因果链|反例|假设|步骤.*推理"
)

_EN_FINANCE_FILTER_RE = re.compile(
    r"\b(?:financ\w*|invest\w*|stock|stocks|bond|bonds|equity|debt|credit|loan|mortgage|"
    r"tax|taxes|401\(k\)|ira|roth|retirement|portfolio|dividend|etf|mutual fund|hedge fund|"
    r"valuation|ebitda|revenue|profit|margin|cash flow|balance sheet|income statement|"
    r"accounting|audit|budget\w*|inflation|recession|interest rate|fed|gdp|market|pricing|"
    r"startup|business|company|shareholder|ipo|m&a|acquisition|risk|insurance|bank\w*|"
    r"crypto\w*|bitcoin|economy|economic|asset|liability|roi|irr|npv|capital|hedge)\b",
    re.I,
)
_EN_REACT_UI_FILTER_RE = re.compile(
    r"\b(?:react|vue|svelte|next\.js|nuxt|html|css|tailwind|scss|jsx|tsx|frontend|"
    r"front[- ]end|ui|ux|web ?app|website|landing page|homepage|dashboard|component|"
    r"navbar|sidebar|modal|dialog|button|card|table|form|dropdown|tooltip|carousel|"
    r"chart|graph|svg|canvas|animation|layout|responsive|dark mode|theme|grid|flexbox|"
    r"page|portfolio|kanban|calendar|widget|slider|menu|header|footer|pricing)\b",
    re.I,
)
_OPUS_NOISE_RE = re.compile(r"%\d|%[sdif]|\{\d+\}|[♪♫]|^[-–—•*]\s*$")
_WP_NSFW_RE = re.compile(r"\b(?:nsfw|suicide|suicides|rape|molest|gore)\b", re.I)
_WP_PUNCT_SPACE_RE = re.compile(r"\s+([,.;:!?])")
_WP_APOSTROPHE_SPACE_RE = re.compile(r"\s+'(s|t|re|ve|ll|d|m)\b")
_ZH_ACTION_OR_Q_RE = re.compile(
    r"[？?]|请|如何|怎么|怎样|为什么|什么|哪些|是否|能否|列出|写|生成|翻译|解释|说明|"
    r"比较|分析|计算|求|帮我|给出|设计|总结|改写|润色|推荐|建议|描述|介绍|定义|提取"
)
_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_KEY_RE = re.compile(r"[a-z0-9][a-z0-9_'-]*")


def _normalize_prompt(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _is_zh(text: str) -> bool:
    return bool(_ZH_RE.search(text))


def _count_constraints(low: str) -> int:
    return len(
        re.findall(
            r"\b(?:must|should|ensure|include|support|handle|require[sd]?|as well as)\b", low
        )
    )


def _zh_constraint_count(text: str) -> int:
    return len(re.findall(r"要求|必须|需要|包括|包含|约束|确保|覆盖", text))


def _en_label(instruction: str, input_text: str = "", source_kind: str = "") -> tuple[int, int]:
    inst = instruction.strip()
    inp = input_text.strip()
    if not inst and not inp:
        return MEDIUM, GENERAL
    text = f"{inst}\n{inp}".strip() if inp else inst
    low = text.lower()
    length = len(text)
    if source_kind == "greeting":
        return SIMPLE, GENERAL

    # Explicit translation first: "translate this code comment" is translation.
    if _EN_TRANSLATE_RE.search(low):
        constraints = _count_constraints(low)
        if _EN_TRANSLATE_HARD_RE.search(low) and (length > 180 or constraints >= 2):
            return COMPLEX, TRANSLATION
        if length < 110 and not _EN_TRANSLATE_HARD_RE.search(low):
            return SIMPLE, TRANSLATION
        return MEDIUM, TRANSLATION

    # Explicit summarization next: "summarize this code" is creative_writing.
    if _EN_SUMMARIZE_RE.search(low):
        if length < 120 and "sentence" in low:
            return SIMPLE, CREATIVE_WRITING
        if _EN_WRITING_HARD_RE.search(low) and length > 250:
            return COMPLEX, CREATIVE_WRITING
        return MEDIUM, CREATIVE_WRITING

    if _EN_3D_RE.search(low):
        hard = bool(_EN_3D_HARD_RE.search(low))
        constraints = _count_constraints(low)
        if (hard and (constraints >= 1 or length > 140)) or (constraints >= 2 and length > 260):
            return COMPLEX, GRAPHICS_3D
        if length < 80 and not hard and "?" in text:
            return SIMPLE, GRAPHICS_3D
        return MEDIUM, GRAPHICS_3D

    if _EN_FRONTEND_RE.search(low):
        hard = bool(_EN_FRONTEND_HARD_RE.search(low))
        constraints = _count_constraints(low)
        if (hard and (constraints >= 2 or length > 200)) or (constraints >= 3 and length > 380):
            return COMPLEX, FRONTEND
        if hard and length > 460:
            return COMPLEX, FRONTEND
        if length < 85 and not hard:
            return SIMPLE, FRONTEND
        return MEDIUM, FRONTEND

    if _EN_CODE_RE.search(low) or "```" in text:
        hard = bool(_EN_CODE_HARD_RE.search(low))
        constraints = _count_constraints(low)
        if (hard and (constraints >= 2 or length > 220)) or (constraints >= 3 and length > 420):
            return COMPLEX, CODING
        if hard and length > 520:
            return COMPLEX, CODING
        if length < 70 and re.search(r"\bone[- ]liner\b|single line|hello world", low):
            return SIMPLE, CODING
        return MEDIUM, CODING

    if _EN_WRITING_RE.search(low) or "in " in low and re.search(r"\d+\s+words?\b", low):
        constraints = _count_constraints(low)
        if _EN_WRITING_HARD_RE.search(low) and (length > 260 or constraints >= 2):
            return COMPLEX, CREATIVE_WRITING
        if constraints >= 3 and length > 420:
            return COMPLEX, CREATIVE_WRITING
        if length < 80 and not re.search(r"\b(?:essay|report|article|chapter|sections?)\b", low):
            return SIMPLE, CREATIVE_WRITING
        return MEDIUM, CREATIVE_WRITING

    if (
        _EN_MATH_RE.search(low)
        or re.search(r"\d+\s*[+\-*/=^]\s*\d+", text)
        or re.search(r"\bwhat is \d", low)
        or "$" in text
        or "\\frac" in text
    ):
        hard_hits = len(_EN_MATH_HARD_RE.findall(low))
        constraints = _count_constraints(low)
        if (
            hard_hits >= 2
            or (
                hard_hits >= 1
                and (
                    length > 120
                    or re.search(
                        r"\b(?:prove|derive|theorem|lemma|irrational|olympiad|"
                        r"competition|justify|proof)\b",
                        low,
                    )
                )
            )
            or (constraints >= 2 and length > 500)
        ):
            return COMPLEX, MATH
        if length < 60 and re.search(r"\d+\s*[+\-*/=^]\s*\d+", text) and hard_hits == 0:
            return SIMPLE, MATH
        return MEDIUM, MATH

    if _EN_EXTRACT_RE.search(low):
        constraints = _count_constraints(low)
        if _EN_EXTRACT_HARD_RE.search(low) and (length > 240 or constraints >= 2):
            return COMPLEX, EXTRACT
        if constraints >= 3 and length > 450:
            return COMPLEX, EXTRACT
        if length < 70 and re.search(r"\b(?:convert|uppercase|lowercase|format)\b", low):
            return SIMPLE, EXTRACT
        return MEDIUM, EXTRACT

    if _EN_ANALYSIS_RE.search(low):
        constraints = _count_constraints(low)
        if _EN_ANALYSIS_HARD_RE.search(low) and (length > 180 or constraints >= 2):
            return COMPLEX, ANALYSIS
        if constraints >= 3 and length > 360:
            return COMPLEX, ANALYSIS
        if length < 95 and not _EN_ANALYSIS_HARD_RE.search(low):
            return SIMPLE, ANALYSIS
        return MEDIUM, ANALYSIS

    if _EN_FACTUAL_RE.search(low) or "?" in text:
        if _EN_FACTUAL_HARD_RE.search(low) and (length > 220 or _count_constraints(low) >= 2):
            return COMPLEX, FACTUAL
        if (
            length < 130
            and "?" in text
            and not re.search(r"\b(?:explain|describe|compare|prove|derive)\b", low)
        ):
            return SIMPLE, FACTUAL
        return MEDIUM, FACTUAL

    if _EN_TOOL_ACTION_RE.match(inst) and length < 260:
        return SIMPLE, GENERAL

    if _EN_GENERAL.search(low) or length < 45:
        return SIMPLE, GENERAL

    constraints = _count_constraints(low)
    if _EN_GENERAL_HARD_RE.search(low) and (constraints >= 2 or length > 240):
        return COMPLEX, GENERAL
    if constraints >= 3 and length > 420:
        return COMPLEX, GENERAL
    return MEDIUM, GENERAL


def _zh_label(instruction: str, input_text: str = "", context_hint: str = "") -> tuple[int, int]:
    inst = instruction.strip()
    inp = input_text.strip()
    text = f"{inst}\n{inp}".strip() if inp else inst
    if not text:
        return MEDIUM, GENERAL
    length = len(text)
    if _ZH_GENERAL_RE.match(text):
        return SIMPLE, GENERAL

    if _ZH_TRANSLATE_RE.search(text):
        constraints = _zh_constraint_count(text)
        if _ZH_TRANSLATE_HARD_RE.search(text) and (length > 140 or constraints >= 2):
            return COMPLEX, TRANSLATION
        if length < 75 and not _ZH_TRANSLATE_HARD_RE.search(text):
            return SIMPLE, TRANSLATION
        return MEDIUM, TRANSLATION

    if _ZH_3D_RE.search(text):
        hard = bool(_ZH_3D_HARD_RE.search(text))
        constraints = _zh_constraint_count(text)
        if (hard and (constraints >= 1 or length > 40)) or (constraints >= 2 and length > 120):
            return COMPLEX, GRAPHICS_3D
        if length < 40 and not hard and ("？" in text or "?" in text or "快捷键" in text):
            return SIMPLE, GRAPHICS_3D
        return MEDIUM, GRAPHICS_3D

    if _ZH_FRONTEND_RE.search(text):
        hard = bool(_ZH_FRONTEND_HARD_RE.search(text))
        constraints = _zh_constraint_count(text)
        if (hard and (constraints >= 2 or length > 150)) or (constraints >= 3 and length > 280):
            return COMPLEX, FRONTEND
        if hard and length > 360:
            return COMPLEX, FRONTEND
        if length < 55 and not hard:
            return SIMPLE, FRONTEND
        return MEDIUM, FRONTEND

    if _ZH_CODE_RE.search(text) or re.search(
        r"\b(?:python|java|sql|javascript|rust)\b", text, re.I
    ):
        hard = bool(_ZH_CODE_HARD_RE.search(text))
        constraints = _zh_constraint_count(text)
        if (hard and (constraints >= 2 or length > 180)) or (constraints >= 3 and length > 320):
            return COMPLEX, CODING
        if hard and len(_ZH_CODE_HARD_RE.findall(text)) >= 2 and length > 130:
            return COMPLEX, CODING
        if length < 40 and re.search(r"一行|单行|表达式", text):
            return SIMPLE, CODING
        return MEDIUM, CODING

    if _ZH_WRITING_RE.search(text) or context_hint in {"作文", "写作", "续写"}:
        constraints = _zh_constraint_count(text)
        if _ZH_WRITING_HARD_RE.search(text) and (length > 200 or constraints >= 2):
            return COMPLEX, CREATIVE_WRITING
        if constraints >= 3 and length > 350:
            return COMPLEX, CREATIVE_WRITING
        if length < 45 and ("改写" in text or "润色" in text):
            return SIMPLE, CREATIVE_WRITING
        if context_hint in {"语文", "英语"} and not _ZH_CODE_RE.search(text):
            return MEDIUM, CREATIVE_WRITING
        return MEDIUM, CREATIVE_WRITING

    if _ZH_MATH_RE.search(text) or re.search(r"\d+\s*[+\-*/=^]\s*\d+", text):
        hard_hits = len(_ZH_MATH_HARD_RE.findall(text))
        if (
            hard_hits >= 1 and (length > 80 or re.search(r"证明|推导|最值|收敛", text))
        ) or hard_hits >= 2:
            return COMPLEX, MATH
        if length < 45 and re.search(r"\d+\s*[+\-*/=^]\s*\d+", text):
            return SIMPLE, MATH
        if context_hint == "数学" and length > 160:
            return COMPLEX, MATH
        return MEDIUM, MATH

    if _ZH_EXTRACT_RE.search(text):
        constraints = _zh_constraint_count(text)
        if _ZH_EXTRACT_HARD_RE.search(text) and (length > 180 or constraints >= 2):
            return COMPLEX, EXTRACT
        if constraints >= 3 and length > 350:
            return COMPLEX, EXTRACT
        if length < 50 and ("转换" in text or "格式化" in text):
            return SIMPLE, EXTRACT
        return MEDIUM, EXTRACT

    if _ZH_ANALYSIS_RE.search(text):
        constraints = _zh_constraint_count(text)
        if _ZH_ANALYSIS_HARD_RE.search(text) and (length > 140 or constraints >= 2):
            return COMPLEX, ANALYSIS
        if constraints >= 3 and length > 300:
            return COMPLEX, ANALYSIS
        if length < 60 and not _ZH_ANALYSIS_HARD_RE.search(text):
            return SIMPLE, ANALYSIS
        return MEDIUM, ANALYSIS

    if _ZH_FACTUAL_RE.search(text) or "？" in text or "?" in text:
        if _ZH_FACTUAL_HARD_RE.search(text) and length > 160:
            return COMPLEX, FACTUAL
        if context_hint in {"语文", "历史", "地理"} and length > 200:
            return MEDIUM, FACTUAL
        if length < 60:
            return SIMPLE, FACTUAL
        return MEDIUM, FACTUAL

    if _ZH_TOOL_ACTION_RE.match(inst) and length < 140:
        return SIMPLE, GENERAL
    if length < 40:
        return SIMPLE, GENERAL
    constraints = _zh_constraint_count(text)
    if _ZH_GENERAL_HARD_RE.search(text) and (constraints >= 2 or length > 180):
        return COMPLEX, GENERAL
    if constraints >= 3 and length > 350:
        return COMPLEX, GENERAL
    return MEDIUM, GENERAL


def _label_text(instruction: str, input_text: str = "", hint: str = "") -> tuple[int, int]:
    text = f"{instruction}\n{input_text}".strip()
    if _is_zh(text):
        return _zh_label(instruction, input_text, hint)
    return _en_label(instruction, input_text, hint)


# ---------------------------------------------------------------------------
# Dataset fetching (datasets-server rows API, disk cached)
# ---------------------------------------------------------------------------


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def _cache_path(cache_dir: Path, dataset: str, config: str, split: str, offset: int) -> Path:
    return cache_dir / f"{_slug(dataset)}__{_slug(config)}__{_slug(split)}__{offset}_100.json.gz"


def _fetch_page(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    cache_dir: Path,
    *,
    no_network: bool = False,
) -> dict[str, Any] | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, dataset, config, split, offset)
    if path.exists():
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception:
            pass
    if no_network:
        return None
    url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": 100}
    )
    headers = {"User-Agent": "llm-proxy-distill/1.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token.strip()}"
    request = urllib.request.Request(url, headers=headers)
    last_error: Exception | None = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = json.loads(response.read())
            if "rows" not in payload:
                raise RuntimeError(f"datasets-server error: {payload.get('error')!r}")
            result = {
                "rows": [entry["row"] for entry in payload["rows"]],
                "num_rows_total": payload.get("num_rows_total"),
            }
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as handle:
                json.dump(result, handle)
            tmp.replace(path)
            return result
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = float(retry_after) if retry_after else 3.0 * (2**attempt)
                except ValueError:
                    delay = 3.0 * (2**attempt)
                time.sleep(min(45.0, max(2.0, delay)))
                continue
            time.sleep(1.0 + 1.5 * attempt)
        except Exception as exc:  # noqa: BLE001 - network retry loop
            last_error = exc
            time.sleep(1.0 + 1.5 * attempt)
    print(f"[warn] fetch failed {dataset}/{config}/{split} @{offset}: {last_error}")
    return None


def fetch_source(
    source: dict[str, Any],
    cache_dir: Path,
    *,
    pages_scale: float = 1.0,
    no_network: bool = False,
) -> list[dict[str, Any]]:
    pages = max(1, int(round(source["pages"] * pages_scale)))
    dataset = source["dataset"]
    config = source["config"]
    split = source["split"]
    first = _fetch_page(dataset, config, split, 0, cache_dir, no_network=no_network)
    if first is None:
        return []
    total = first.get("num_rows_total") or 0
    offsets = [0]
    if pages > 1:
        if total > 100:
            step = max(100, (total // (pages + 1)) // 100 * 100)
            candidate_offsets = [min(i * step, max(0, total - 100)) for i in range(1, pages)]
            offsets.extend(candidate_offsets)
        else:
            offsets.extend(100 * i for i in range(1, pages))
    unique_offsets = list(dict.fromkeys(offsets))[:pages]
    pages_by_offset: dict[int, dict[str, Any]] = {0: first}

    def _load(offset: int) -> tuple[int, dict[str, Any] | None]:
        return offset, _fetch_page(dataset, config, split, offset, cache_dir, no_network=no_network)

    remaining = [off for off in unique_offsets if off != 0]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for offset, result in pool.map(_load, remaining):
            if result is not None:
                pages_by_offset[offset] = result
    rows: list[dict[str, Any]] = []
    seen_offsets: set[int] = set()
    for offset in unique_offsets:
        page = pages_by_offset.get(offset)
        if page is None:
            continue
        # Pages can overlap at the dataset tail; dedupe rows by json repr.
        for row in page["rows"]:
            key = hash(json.dumps(row, sort_keys=True, ensure_ascii=False))
            if key not in seen_offsets:
                seen_offsets.add(key)
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Source row -> labeled Example
# ---------------------------------------------------------------------------


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


def _parse_messages_field(raw: Any) -> list[dict[str, Any]]:
    parsed: Any = raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(raw)
            except SyntaxError, ValueError:
                return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def _first_user_message(raw: Any) -> str:
    for msg in _parse_messages_field(raw):
        role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        if role in {"user", "human"}:
            text = str(msg.get("content") or msg.get("value") or "").strip()
            if text:
                return text
    return ""


def _label_source_row(name: str, row: dict[str, Any]) -> Example | None:
    if name == "tulu3":
        prompt = _first_user_message(row.get("messages"))
        if len(prompt) < 12:
            return None
        tier, task = _label_text(prompt, "")
        return Example(_truncate(prompt, 3000), tier, task, name)

    if name == "smol_everyday":
        prompt = _first_user_message(row.get("messages"))
        if len(prompt) < 6:
            return None
        # Second user turn when the first is a bare greeting ("Hi there").
        msgs = _parse_messages_field(row.get("messages"))
        user_turns = [
            str(m.get("content") or "").strip()
            for m in msgs
            if str(m.get("role") or "").lower() == "user" and str(m.get("content") or "").strip()
        ]
        if len(user_turns) >= 2 and len(user_turns[0]) < 20:
            prompt = user_turns[1]
        tier = SIMPLE if len(prompt) < 120 else MEDIUM
        return Example(_truncate(prompt, 2000), tier, GENERAL, name)

    if name == "smol_constraints":
        prompt = _first_user_message(row.get("messages"))
        if len(prompt) < 25:
            return None
        tier, task = _label_text(prompt, "")
        if len(prompt) > 600 and _count_constraints(prompt.lower()) >= 3:
            tier = COMPLEX
        elif tier == SIMPLE:
            tier = MEDIUM
        return Example(_truncate(prompt, 3000), tier, task, name)

    if name in {"smol_rewrite", "smol_summarize"}:
        prompt = _first_user_message(row.get("messages"))
        if len(prompt) < 25:
            return None
        tier = SIMPLE if len(prompt) < 120 else MEDIUM
        return Example(_truncate(prompt, 2500), tier, CREATIVE_WRITING, name)

    if name == "smol_apigen":
        prompt = _first_user_message(row.get("messages"))
        if len(prompt) < 15:
            return None
        # Strip heavy function-spec preamble when embedded; keep the concrete ask.
        cleaned = prompt
        marker = "Question:"
        if marker in prompt:
            cleaned = prompt.split(marker, 1)[1].strip()
        if len(cleaned) < 10:
            cleaned = prompt
        tier = SIMPLE if len(cleaned) < 160 else MEDIUM
        return Example(_truncate(cleaned, 1500), tier, GENERAL, name)

    if name == "codefeedback":
        prompt = str(row.get("query") or "").strip()
        if len(prompt) < 15:
            return None
        tier, task = _label_text(prompt, "")
        if task not in {CODING, FRONTEND, GRAPHICS_3D}:
            task = CODING
        if tier == COMPLEX and len(prompt) < 420:
            tier = MEDIUM
        return Example(_truncate(prompt, 3000), tier, task, name)

    if name == "websight":
        idea = str(row.get("llm_generated_idea") or "").strip()
        if len(idea) < 25:
            return None
        selector = sum(ord(ch) for ch in idea[:48])
        prefixes = (
            "Build a responsive HTML and Tailwind CSS web page for: ",
            "Design and implement a React + Tailwind UI component/page for: ",
            "Create a polished, accessible frontend layout for: ",
            "用 React 和 Tailwind CSS 实现这个前端网页设计：",
        )
        prompt = prefixes[selector % len(prefixes)] + _truncate(idea, 1200)
        low = idea.lower()
        hard = bool(_EN_FRONTEND_HARD_RE.search(low))
        tier = COMPLEX if (hard and len(idea) > 260) or len(idea) > 420 else MEDIUM
        return Example(prompt, tier, FRONTEND, name)

    if name == "blender_bpy":
        prompt = _first_user_message(row.get("messages"))
        if len(prompt) < 25:
            return None
        low = prompt.lower()
        if "blender" not in low and "bpy" not in low:
            selector = sum(ord(ch) for ch in prompt[:48])
            prefixes = (
                "Write a Blender Python (bpy) script for this 3D modeling task:\n\n",
                "Build this 3D scene in Blender using bpy:\n\n",
            )
            prompt = prefixes[selector % len(prefixes)] + prompt
            low = prompt.lower()
        tier = COMPLEX if len(prompt) > 1050 and _EN_3D_HARD_RE.search(low) else MEDIUM
        return Example(_truncate(prompt, 2500), tier, GRAPHICS_3D, name)

    if name == "threejs_scenes":
        prompt = _first_user_message(row.get("messages"))
        if len(prompt) < 20:
            return None
        raw_level = row.get("level")
        if isinstance(raw_level, int) and not isinstance(raw_level, bool):
            level = raw_level
        elif isinstance(raw_level, str) and raw_level.isdigit():
            level = int(raw_level)
        else:
            level = 2
        tier = COMPLEX if level >= 4 else MEDIUM
        return Example(_truncate(prompt, 2500), tier, GRAPHICS_3D, name)

    if name == "cad_coder":
        prompt = _first_user_message(row.get("messages"))
        if len(prompt) < 25:
            return None
        tier = COMPLEX if len(prompt) > 1100 else MEDIUM
        return Example(_truncate(prompt, 2500), tier, GRAPHICS_3D, name)

    if name in {"wmt24pp_zh", "wmt24pp_ja", "wmt24pp_fr"}:
        if row.get("is_bad_source") or str(row.get("domain") or "").lower() == "canary":
            return None
        src_en = str(row.get("source") or "").strip()
        tgt = str(row.get("target") or "").strip()
        if len(src_en) < 16 or len(tgt) < 8:
            return None
        lang_map = {
            "wmt24pp_zh": ("Chinese", "中文"),
            "wmt24pp_ja": ("Japanese", "日语"),
            "wmt24pp_fr": ("French", "法语"),
        }
        lang_en, lang_zh = lang_map[name]
        selector = sum(ord(ch) for ch in src_en[:48])
        if selector % 2 == 0:
            src = _truncate(src_en, 900)
            if len(src) < 75:
                templates = (
                    f"Translate into natural {lang_en}: {src}",
                    f"把这句话翻译成{lang_zh}：{src}",
                )
                return Example(templates[selector % len(templates)], SIMPLE, TRANSLATION, name)
            if len(src) > 200 and selector % 3 == 0:
                prompt = (
                    f"Translate and localize the following passage into idiomatic {lang_en}, "
                    "preserving register, terminology, and cultural nuance:\n\n" + src
                )
                return Example(prompt, COMPLEX, TRANSLATION, name)
            templates = (
                f"Translate the following English passage into fluent {lang_en}:\n\n{src}",
                f"请将下面这段英文准确翻译成自然流畅的{lang_zh}：\n\n{src}",
            )
            return Example(templates[selector % len(templates)], MEDIUM, TRANSLATION, name)
        src = _truncate(tgt, 900)
        if len(src) < 45:
            prompt = (
                f"请翻译成英文：{src}"
                if name == "wmt24pp_zh"
                else f"Translate this {lang_en} sentence into English: {src}"
            )
            return Example(prompt, SIMPLE, TRANSLATION, name)
        if len(src) > 130 and selector % 3 == 0:
            prompt = (
                f"Translate this {lang_en} text into formal, publication-ready English, "
                "keeping specialized terms and tone consistent:\n\n" + src
            )
            return Example(prompt, COMPLEX, TRANSLATION, name)
        prompt = (
            f"请把下面这段中文翻译成地道的英文：\n\n{src}"
            if name == "wmt24pp_zh"
            else f"Translate this {lang_en} excerpt into natural English:\n\n{src}"
        )
        return Example(prompt, MEDIUM, TRANSLATION, name)

    if name == "sujet_finance":
        task_kind = str(row.get("task_type") or "").strip().lower()
        user_prompt = str(row.get("user_prompt") or "").strip()
        sys_prompt = str(row.get("system_prompt") or "").strip()
        full_input = str(row.get("inputs") or "").strip()
        if task_kind in {"sentiment_analysis", "ner_sentiment", "topic_classification"}:
            prompt = (
                f"{sys_prompt}\n\n{user_prompt}".strip()
                if sys_prompt and user_prompt
                else full_input
            )
            if len(prompt) < 20:
                return None
            tier = SIMPLE if len(prompt) < 240 else MEDIUM
            return Example(_truncate(prompt, 2000), tier, EXTRACT, name)
        prompt = user_prompt or full_input
        if len(prompt) < 20:
            return None
        low = prompt.lower()
        tier = (
            COMPLEX
            if (_EN_ANALYSIS_HARD_RE.search(low) and len(prompt) > 400) or len(prompt) > 950
            else (SIMPLE if len(prompt) < 120 and "?" in prompt else MEDIUM)
        )
        return Example(_truncate(prompt, 2500), tier, ANALYSIS, name)

    if name == "legal_qa":
        question = str(row.get("question") or "").strip()
        question = re.sub(r"^\s*Q:\s*", "", question)
        if len(question) < 25:
            return None
        tier = COMPLEX if len(question) > 950 else MEDIUM
        return Example(_truncate(question, 2500), tier, ANALYSIS, name)

    if name == "coig_zhihu":
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        prompt = f"{inst}\n\n{inp}".strip() if inp else inst
        if len(prompt) < 10:
            return None
        tier, task = _zh_label(inst, inp)
        return Example(_truncate(prompt, 2500), tier, task, name)

    if name == "coig_segmentfault":
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        prompt = f"{inst}\n\n{inp}".strip() if inp else inst
        if len(prompt) < 15:
            return None
        domain_str = str(row.get("domain") or "").lower()
        tier, task = _zh_label(inst, inp)
        if any(k in domain_str for k in ("blender", "three", "webgl", "opengl", "unity")):
            task = GRAPHICS_3D
        elif any(
            k in domain_str for k in ("前端", "css", "html", "vue", "react", "element", "antd")
        ):
            task = FRONTEND
        elif task not in {CODING, FRONTEND, GRAPHICS_3D}:
            task = CODING
        return Example(_truncate(prompt, 2500), tier, task, name)

    if name == "coig_finance":
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        prompt = f"{inst}\n\n{inp}".strip() if inp else inst
        if len(prompt) < 15:
            return None
        if any(k in inst for k in ("格式", "JSON", "json", "抽取", "提取", "分类", "识别", "情感")):
            return Example(_truncate(prompt, 2500), MEDIUM, EXTRACT, name)
        tier = COMPLEX if len(prompt) > 400 or _ZH_ANALYSIS_HARD_RE.search(prompt) else MEDIUM
        return Example(_truncate(prompt, 2500), tier, ANALYSIS, name)

    if name == "coig_xhs":
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        prompt = f"{inst}\n\n{inp}".strip() if inp else inst
        if len(prompt) < 12:
            return None
        tier = SIMPLE if len(prompt) < 35 else MEDIUM
        return Example(_truncate(prompt, 2000), tier, CREATIVE_WRITING, name)

    if name in {"alpaca", "alpaca_zh"}:
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        prompt = f"{inst}\n\n{inp}".strip() if inp else inst
        if len(prompt) < 8:
            return None
        if name == "alpaca_zh" and len(prompt) < 14 and not _ZH_ACTION_OR_Q_RE.search(prompt):
            return None
        tier, task = _label_text(inst, inp)
        return Example(_truncate(prompt, 4000), tier, task, name)

    if name == "dolly":
        inst = str(row.get("instruction") or "").strip()
        ctx = str(row.get("context") or "").strip()
        category = str(row.get("category") or "").strip().lower()
        if not inst:
            return None
        prompt = f"{inst}\n\n{_truncate(ctx, 2200)}" if ctx else inst
        hint = ""
        if category == "closed_qa":
            tier, task = (SIMPLE if len(ctx) > 120 or len(inst) < 110 else MEDIUM), FACTUAL
        elif category == "open_qa":
            tier, task = MEDIUM, GENERAL
        elif category == "creative_writing":
            if re.search(r"\b(?:at least|\d{3,})\b", inst.lower()) or len(inst) > 260:
                tier = COMPLEX
            else:
                tier = MEDIUM
            task = CREATIVE_WRITING
        elif category == "summarization":
            tier, task = MEDIUM, CREATIVE_WRITING
        elif category == "information_extraction":
            tier, task = MEDIUM, EXTRACT
        elif category == "general_qa":
            tier = SIMPLE if len(inst) < 110 else MEDIUM
            task = FACTUAL
        else:
            # brainteasing/classification and anything unlabelled
            if "classification" in category:
                tier, task = MEDIUM, EXTRACT
            elif "brainteasing" in category:
                tier, task = MEDIUM, GENERAL
            else:
                tier, task = _label_text(inst, "", hint)
        return Example(_truncate(prompt, 4000), tier, task, name)

    if name == "trivia":
        question = str(row.get("question") or "").strip()
        if len(question) < 8:
            return None
        low = question.lower()
        tier = SIMPLE
        if len(question) > 110 or re.search(
            r"\b(?:both|which of|in what order|how many times)\b", low
        ):
            tier = MEDIUM
        return Example(question, tier, FACTUAL, name)

    if name == "squad":
        question = str(row.get("question") or "").strip()
        if len(question) < 8:
            return None
        tier = SIMPLE if len(question) < 80 else MEDIUM
        return Example(question, tier, FACTUAL, name)

    if name == "gsm8k":
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "")
        if len(question) < 12:
            return None
        body = answer.rsplit("####", 1)[0].strip()
        steps = max(1, len([line for line in body.splitlines() if line.strip()]))
        # Determinate elementary arithmetic chains are SIMPLE/MEDIUM (ADR-0028);
        # reserve COMPLEX math for openmath derivations and proofs.
        tier = SIMPLE if steps <= 2 and len(question) < 140 else MEDIUM
        return Example(_truncate(question, 2000), tier, MATH, name)

    if name == "mbpp":
        text = str(row.get("text") or "").strip()
        if len(text) < 12:
            return None
        tier = SIMPLE if len(text) < 55 and "return" in text.lower() else MEDIUM
        return Example(text, tier, CODING, name)

    if name == "cnn":
        article = str(row.get("article") or "").strip()
        if len(article) < 200:
            return None
        selector = sum(ord(ch) for ch in article[:48])
        templates = (
            "Summarize the following news article in three concise bullet points:\n\n",
            "Write a short executive summary and a compelling headline for this article:\n\n",
            "Rewrite the key developments from this report as a brief newsletter paragraph:\n\n",
            "Distill the main story and takeaways from the article below into one paragraph:\n\n",
        )
        prompt = templates[selector % len(templates)] + _truncate(article, 1600)
        return Example(prompt, MEDIUM, CREATIVE_WRITING, name)

    if name == "sql":
        question = str(row.get("question") or "").strip()
        context = str(row.get("context") or "").strip()
        if len(question) < 8 or not context:
            return None
        prompt = f"Given this table schema:\n{context}\n\nWrite a SQL query for: {question}"
        tier = (
            COMPLEX
            if len(context) > 1200 or re.search(r"JOIN.*JOIN|GROUP BY.*HAVING", context, re.I)
            else MEDIUM
        )
        return Example(_truncate(prompt, 3000), tier, CODING, name)

    if name == "openmath":
        problem = str(row.get("problem") or "").strip()
        if len(problem) < 30 or len(problem) > 1800:
            return None
        return Example(problem, COMPLEX, MATH, name)

    if name == "ultrainteract":
        task_field = str(row.get("task") or "").lower()
        instruction = str(row.get("instruction") or "").strip()
        if len(instruction) < 20:
            return None
        prompt = _truncate(instruction, 2500)
        if "coding" in task_field or re.search(r"\b(?:write|implement).*code\b", instruction, re.I):
            return Example(prompt, COMPLEX, CODING, name)
        if "math" in task_field:
            return Example(prompt, COMPLEX, MATH, name)
        tier, task = _label_text(instruction, "")
        if len(instruction) > 220:
            tier = COMPLEX
        return Example(prompt, tier, task, name)

    if name in {"coig_exam", "coig_human"}:
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        prompt = f"{inst}\n\n{inp}".strip() if inp else inst
        if len(prompt) < 8:
            return None
        domain = str(row.get("domain") or "")
        task_type = str(row.get("task_type") or "")
        hint = ""
        if "数学" in domain or "数学" in task_type:
            hint = "数学"
        elif any(k in domain or k in task_type for k in ("语文", "英语")):
            hint = "语文"
        elif "写作" in task_type or "续写" in task_type:
            hint = "写作"
        tier, task = _zh_label(inst, inp, hint)
        if "阅读下面的文章" in inst and inp:
            tier = MEDIUM
            task = FACTUAL if "数学" not in hint else MATH
        return Example(_truncate(prompt, 3000), tier, task, name)

    if name == "evol_zh":
        conv = row.get("conversations")
        prompt = ""
        if isinstance(conv, list) and conv:
            first = conv[0]
            if isinstance(first, dict):
                prompt = str(first.get("value") or first.get("human") or "").strip()
        elif isinstance(conv, str):
            match = re.search(r"['\"]value['\"]:\s*['\"](.+?)['\"]", conv, re.S)
            if match:
                prompt = match.group(1).strip()
        if len(prompt) < 10:
            return None
        tier, task = _zh_label(prompt, "")
        if len(prompt) > 420:
            tier = COMPLEX
        return Example(_truncate(prompt, 3000), tier, task, name)

    if name in {"wmt19_zh_en", "opus_en_ja", "opus_en_fr"}:
        trans = row.get("translation")
        if not isinstance(trans, dict):
            return None
        if name == "wmt19_zh_en":
            en_text = str(trans.get("en") or "").strip()
            zh_text = str(trans.get("zh") or "").strip()
            if len(en_text) < 12 or len(zh_text) < 6:
                return None
            selector = sum(ord(ch) for ch in en_text[:48])
            if selector % 2 == 0:
                src = _truncate(en_text, 900)
                if len(src) < 70:
                    templates = (
                        f"Translate into natural Chinese: {src}",
                        f"把这句话翻译成中文：{src}",
                        f"Translate this English sentence to Chinese:\n{src}",
                    )
                    return Example(templates[selector % len(templates)], SIMPLE, TRANSLATION, name)
                if len(src) > 190 and selector % 3 == 0:
                    prompt = (
                        "Translate the following passage into formal Chinese, preserving "
                        "technical terminology, idioms, and paragraph nuance:\n\n" + src
                    )
                    return Example(prompt, COMPLEX, TRANSLATION, name)
                templates = (
                    f"Translate the following English passage into fluent Chinese:\n\n{src}",
                    f"请将下面这段英文翻译成自然流畅的中文：\n\n{src}",
                )
                return Example(templates[selector % len(templates)], MEDIUM, TRANSLATION, name)
            src = _truncate(zh_text, 900)
            if len(src) < 40:
                templates = (
                    f"请翻译成英文：{src}",
                    f"Translate into English: {src}",
                    f"英译：把下面这句话翻成地道的英语：{src}",
                )
                return Example(templates[selector % len(templates)], SIMPLE, TRANSLATION, name)
            if len(src) > 110 and selector % 3 == 0:
                prompt = (
                    "将下面这段中文翻译为正式英文，保留专业术语、语气和文化适配，"
                    "并确保面向国际读者自然流畅：\n\n" + src
                )
                return Example(prompt, COMPLEX, TRANSLATION, name)
            templates = (
                f"请把下面这段中文翻译成地道的英文：\n\n{src}",
                f"Translate this Chinese text into natural English:\n\n{src}",
            )
            return Example(templates[selector % len(templates)], MEDIUM, TRANSLATION, name)

        target_code = "ja" if name == "opus_en_ja" else "fr"
        target_en = "Japanese" if target_code == "ja" else "French"
        target_zh = "日语" if target_code == "ja" else "法语"
        en_text = str(trans.get("en") or "").strip()
        other_text = str(trans.get(target_code) or "").strip()
        if (
            len(en_text) < 22
            or len(other_text) < 10
            or _OPUS_NOISE_RE.search(en_text)
            or _OPUS_NOISE_RE.search(other_text)
        ):
            return None
        selector = sum(ord(ch) for ch in en_text[:48])
        if selector % 2 == 0:
            src = _truncate(en_text, 800)
            if len(src) < 65:
                templates = (
                    f"Translate into {target_en}: {src}",
                    f"把这句话翻译成{target_zh}：{src}",
                )
                return Example(templates[selector % len(templates)], SIMPLE, TRANSLATION, name)
            prompt = (
                f"Translate the following text into natural, idiomatic {target_en}:\n\n{src}"
                if selector % 4 == 0
                else f"请将以下内容准确翻译成{target_zh}，保持原意和语气：\n\n{src}"
            )
            return Example(prompt, MEDIUM, TRANSLATION, name)
        src = _truncate(other_text, 800)
        if len(src) < 45:
            prompt = f"Translate this {target_en} sentence into English: {src}"
            return Example(prompt, SIMPLE, TRANSLATION, name)
        prompt = (
            f"Translate this {target_en} excerpt into natural English:\n\n{src}"
            if selector % 3 != 0
            else f"把下面这段{target_zh}翻译成中文：\n\n{src}"
        )
        return Example(prompt, MEDIUM, TRANSLATION, name)

    if name == "writingprompts":
        raw_prompt = str(row.get("prompt") or "").strip()
        if _WP_NSFW_RE.search(raw_prompt):
            return None
        cleaned = re.sub(r"^\s*(?:\[\s*[^\]]{1,24}\s*\]\s*)+", "", raw_prompt).strip()
        cleaned = re.sub(r"\s+more\s*\.\.\.\s*$", "", cleaned, flags=re.I)
        cleaned = _WP_APOSTROPHE_SPACE_RE.sub(r"'\1", cleaned)
        cleaned = _WP_PUNCT_SPACE_RE.sub(r"\1", cleaned).strip()
        if len(cleaned) < 30:
            return None
        cleaned = _truncate(cleaned, 1200)
        selector = sum(ord(ch) for ch in cleaned[:48])
        if len(cleaned) > 160 and selector % 3 == 0:
            prompt = (
                "Write a vivid 1200-word short story with distinct character voices, "
                f"a three-act arc, and a twist ending based on this premise:\n\n{cleaned}"
            )
            return Example(prompt, COMPLEX, CREATIVE_WRITING, name)
        prefixes = (
            "Write a compelling short story based on this prompt:\n\n",
            "Draft a creative narrative scene exploring the following premise:\n\n",
            "Compose an evocative piece of fiction inspired by this idea:\n\n",
        )
        return Example(prefixes[selector % len(prefixes)] + cleaned, MEDIUM, CREATIVE_WRITING, name)

    if name == "react_ui":
        raw_messages = row.get("messages")
        parsed_msgs: Any = raw_messages
        if isinstance(raw_messages, str):
            try:
                parsed_msgs = ast.literal_eval(raw_messages)
            except SyntaxError, ValueError:
                parsed_msgs = None
        if not isinstance(parsed_msgs, list):
            return None
        user_prompt = ""
        for msg in parsed_msgs:
            if isinstance(msg, dict) and msg.get("role") == "user":
                user_prompt = str(msg.get("content") or "").strip()
                break
        if len(user_prompt) < 20:
            return None
        prompt = _truncate(user_prompt, 2500)
        low = prompt.lower()
        # Filter out non-UI chatter / non-frontend code prompts present in the Space dump.
        if not (_EN_REACT_UI_FILTER_RE.search(low) or _ZH_FRONTEND_RE.search(prompt)):
            return None
        if re.prefixmatch(r"(?:redo|continue|fix it|try again|more)\b", low):
            return None
        hard = bool(_EN_FRONTEND_HARD_RE.search(low))
        constraints = _count_constraints(low)
        if (hard and (constraints >= 2 or len(prompt) > 220)) or (
            constraints >= 3 and len(prompt) > 360
        ):
            tier = COMPLEX
        elif (
            len(prompt) < 75
            and not hard
            and not re.search(r"\b(?:builder|generator|platform|full|app)\b", low)
        ):
            tier = SIMPLE
        else:
            tier = MEDIUM
        return Example(prompt, tier, FRONTEND, name)

    if name == "finance_alpaca":
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        prompt = f"{inst}\n\n{inp}".strip() if inp else inst
        if len(prompt) < 15:
            return None
        low = prompt.lower()
        # finance-alpaca mixes generic Stanford Alpaca rows with finance QA;
        # keep only genuine finance/business/strategy prompts for ANALYSIS.
        if not _EN_FINANCE_FILTER_RE.search(low):
            return None
        constraints = _count_constraints(low)
        hard = bool(_EN_ANALYSIS_HARD_RE.search(low))
        if (hard and (len(prompt) > 180 or constraints >= 2)) or (
            constraints >= 2 and len(prompt) > 300
        ):
            tier = COMPLEX
        elif len(prompt) < 85 and not hard and "?" in prompt:
            tier = SIMPLE
        else:
            tier = MEDIUM
        return Example(_truncate(prompt, 2500), tier, ANALYSIS, name)

    return None


# ---------------------------------------------------------------------------
# Synthetic tier/task-balanced prompts
# ---------------------------------------------------------------------------

_SYN_COUNTRIES = (
    ("France", "Paris"),
    ("Japan", "Tokyo"),
    ("Brazil", "Brasilia"),
    ("Canada", "Ottawa"),
    ("Kenya", "Nairobi"),
    ("Australia", "Canberra"),
    ("Egypt", "Cairo"),
    ("Sweden", "Stockholm"),
    ("Mexico", "Mexico City"),
    ("India", "New Delhi"),
    ("Norway", "Oslo"),
    ("Argentina", "Buenos Aires"),
    ("Vietnam", "Hanoi"),
    ("Morocco", "Rabat"),
    ("Iceland", "Reykjavik"),
    ("Peru", "Lima"),
    ("Finland", "Helsinki"),
    ("Thailand", "Bangkok"),
    ("Chile", "Santiago"),
    ("Poland", "Warsaw"),
)
_ZH_CAPITALS = (
    ("法国", "巴黎"),
    ("日本", "东京"),
    ("巴西", "巴西利亚"),
    ("加拿大", "渥太华"),
    ("肯尼亚", "内罗毕"),
    ("澳大利亚", "堪培拉"),
    ("埃及", "开罗"),
    ("瑞典", "斯德哥尔摩"),
    ("墨西哥", "墨西哥城"),
    ("印度", "新德里"),
    ("挪威", "奥斯陆"),
    ("泰国", "曼谷"),
)
_ELEMENTS = (
    ("hydrogen", "H"),
    ("helium", "He"),
    ("carbon", "C"),
    ("nitrogen", "N"),
    ("oxygen", "O"),
    ("sodium", "Na"),
    ("iron", "Fe"),
    ("copper", "Cu"),
    ("silver", "Ag"),
    ("gold", "Au"),
    ("mercury", "Hg"),
    ("uranium", "U"),
)
_AUTHORS = (
    ("Pride and Prejudice", "Jane Austen"),
    ("1984", "George Orwell"),
    ("The Great Gatsby", "F. Scott Fitzgerald"),
    ("Moby Dick", "Herman Melville"),
    ("War and Peace", "Leo Tolstoy"),
    ("The Odyssey", "Homer"),
    ("Crime and Punishment", "Fyodor Dostoevsky"),
    ("Things Fall Apart", "Chinua Achebe"),
    ("One Hundred Years of Solitude", "Gabriel Garcia Marquez"),
    ("The Hobbit", "J. R. R. Tolkien"),
)
_LANGS = ("French", "Spanish", "German", "Japanese", "Chinese", "Italian", "Portuguese", "Korean")
_ZH_LANGS = ("英文", "法文", "德文", "日文", "西班牙文", "韩文", "俄文")
_TOPICS = (
    "renewable energy adoption",
    "urban transit planning",
    "remote work policy",
    "open source software governance",
    "climate adaptation finance",
    "database sharding",
    "healthcare interoperability",
    "supply chain resilience",
    "privacy regulation",
    "aviation safety",
    "digital payments",
    "food security",
    "ocean plastic cleanup",
    "space exploration economics",
    "cybersecurity incident response",
    "public library funding",
    "vocational education",
    "water management",
    "grid storage",
    "algorithmic fairness",
)
_ZH_TOPICS = (
    "可再生能源推广",
    "城市轨道交通规划",
    "远程办公制度",
    "开源软件治理",
    "气候适应资金",
    "数据库分片",
    "医疗数据互通",
    "供应链韧性",
    "隐私监管",
    "航空安全",
    "数字支付",
    "粮食安全",
    "海洋塑料治理",
    "航天经济",
    "网络安全应急响应",
    "公共图书馆经费",
    "职业教育",
    "水资源管理",
    "电网储能",
    "算法公平",
)
_CODE_TASKS = (
    "returns the top k most frequent words in a text",
    "merges two sorted lists without mutating either input",
    "validates an email address and reports the failing rule",
    "computes the running median of a stream of numbers",
    "groups records by a key and sums their values",
    "parses a duration string like '1h30m' into seconds",
    "deduplicates a list while preserving original order",
    "retries a callable with exponential backoff and a cap",
    "loads a CSV file and returns typed rows",
    "builds a nested dictionary from dotted paths",
    "flattens a deeply nested list",
    "finds the shortest path in an unweighted graph",
    "implements binary search with duplicate handling",
    "validates a JSON schema subset",
    "transposes a ragged 2D list safely",
    "converts Roman numerals to integers",
    "counts inversions in an array",
    "splits a bill among roommates with rounding",
    "formats a timestamp in RFC 3339",
    "sanitizes a filename across operating systems",
)
_ZH_CODE_TASKS = (
    "返回文本中出现频率最高的前 k 个词",
    "合并两个有序列表且不修改原输入",
    "校验邮箱地址并报告失败的规则",
    "计算数字流的滚动中位数",
    "按字段分组并汇总每组数值",
    "把 1h30m 这样的时长字符串解析为秒",
    "去重列表并保留原始顺序",
    "带指数退避和重试上限地调用函数",
    "读取 CSV 并返回带类型的行",
    "根据点分路径构造嵌套字典",
    "把嵌套列表展平",
    "在无权图中寻找最短路径",
    "实现支持重复元素的二分查找",
    "校验一个 JSON Schema 子集",
    "安全转置不规则二维列表",
    "把罗马数字转换为整数",
    "统计数组中的逆序对数量",
    "在室友之间分摊账单并处理舍入",
    "把时间戳格式化",
    "跨操作系统清理文件名",
)
_SYSTEM_DESIGNS = (
    (
        "a thread-safe LRU cache with TTL eviction in Python",
        "expiry cleanup, lock contention, and unit tests",
    ),
    (
        "a token-bucket rate limiter for an HTTP gateway",
        "distributed counters, clock skew, and burst handling",
    ),
    (
        "an event-driven order fulfilment pipeline",
        "idempotency keys, retries, dead-letter queues, and observability",
    ),
    (
        "a multi-tenant authentication and authorization service",
        "key rotation, audit logging, and tenant isolation",
    ),
    (
        "a distributed job scheduler with priority queues",
        "fairness, at-least-once delivery, and worker failure recovery",
    ),
    (
        "a streaming CSV-to-JSON converter for large files",
        "backpressure, malformed rows, and memory limits",
    ),
    (
        "a Redis-backed distributed lock with fencing tokens",
        "lock expiry, split-brain safety, and retry storms",
    ),
    (
        "a database migration plan for sharding a billing ledger",
        "online backfill, dual writes, rollback, and consistency checks",
    ),
    (
        "a log aggregation service that groups errors by minute",
        "cardinality limits, late events, and retention tiers",
    ),
    ("a circuit-breaker HTTP client with retries", "half-open probing, budgets, and cancellation"),
    (
        "a plugin loader with dependency resolution",
        "version conflicts, sandboxing, and deterministic ordering",
    ),
    (
        "an incremental backup tool with checksum verification",
        "resumable uploads, retention policy, and restore tests",
    ),
)
_ZH_SYSTEM_DESIGNS = (
    ("一个带 TTL 淘汰的线程安全 LRU 缓存", "过期清理、锁竞争和单元测试"),
    ("一个面向 HTTP 网关的令牌桶限流器", "分布式计数、时钟偏差和突发流量"),
    ("一个事件驱动的订单履约流水线", "幂等键、重试、死信队列和可观测性"),
    ("一个多租户鉴权与授权服务", "密钥轮换、审计日志和租户隔离"),
    ("一个带优先级队列的分布式任务调度器", "公平性、至少一次投递和节点故障恢复"),
    ("一个面向大文件的流式 CSV 转 JSON 工具", "背压、坏行处理和内存上限"),
    ("一个基于 Redis 且带栅栏令牌的分布式锁", "锁过期、脑裂安全和重试风暴"),
    ("一个计费账本的分库分表迁移方案", "在线回填、双写、回滚和一致性校验"),
    ("一个按分钟聚合错误日志的服务", "基数限制、延迟事件和分级保留"),
    ("一个带熔断和重试的 HTTP 客户端", "半开探测、预算和取消机制"),
    ("一个支持依赖解析的插件加载器", "版本冲突、沙箱和确定性顺序"),
    ("一个带校验和验证的增量备份工具", "断点续传、保留策略和恢复演练"),
)
_zh_countries = _ZH_CAPITALS


def _make_synthetic(rng: random.Random, scale: float) -> list[Example]:
    out: list[Example] = []

    def add(tier: int, task: int, prompts: list[str], source: str = "synthetic") -> None:
        count = max(1, int(len(prompts) * scale))
        for idx in range(count):
            prompt = prompts[idx % len(prompts)]
            if prompt.strip():
                out.append(Example(prompt.strip(), tier, task, source))

    # SIMPLE -----------------------------------------------------------------
    simples: dict[int, list[str]] = defaultdict(list)
    greetings = (
        "Hi there! How are you today?",
        "Hello, nice to meet you.",
        "Good morning!",
        "Thanks, that was helpful.",
        "Hey, can we chat for a minute?",
        "Good night, talk later.",
        "你好，今天过得怎么样？",
        "您好，很高兴认识你。",
        "早上好！",
        "谢谢你的帮助。",
        "晚安，明天见。",
        "嗨，在吗？",
    )
    simples[GENERAL].extend(greetings)
    for _ in range(180):
        country, capital = rng.choice(_SYN_COUNTRIES)
        style = rng.choice(
            (
                f"What is the capital of {country}?",
                f"Name the capital city of {country}.",
                f"{country} - what is its capital?",
            )
        )
        simples[FACTUAL].append(style)
        zh_country, zh_cap = rng.choice(_zh_countries)
        simples[FACTUAL].append(
            rng.choice(
                (
                    f"{zh_country}的首都是哪里？",
                    f"请说出{zh_country}的首都。",
                    f"你知道{zh_country}的首都是哪座城市吗？",
                )
            )
        )
    for _ in range(120):
        element, symbol = rng.choice(_ELEMENTS)
        book, author = rng.choice(_AUTHORS)
        simples[FACTUAL].extend(
            (
                f"What is the chemical symbol for {element}?",
                f"Who wrote {book}?",
                "What planet is known as the Red Planet?",
                "How many continents are there on Earth?",
                "什么是光合作用？",
                "中国最长的河流是哪条？",
            )
        )
    simple_words = ("hello", "report", "server", "data", "cache", "token", "table", "image")
    for _ in range(160):
        w = rng.choice(simple_words)
        simples[EXTRACT].extend(
            (
                f"Convert the word '{w}' to uppercase.",
                f"Format the date 2024-03-0{rng.randint(1, 9)} as DD/MM/YYYY.",
                f"Return the number of characters in the word '{w}'.",
                f"把单词“{w}”转换成大写。",
                f"把日期 2024-03-0{rng.randint(1, 9)} 格式化为 2024年3月{rng.randint(1, 9)}日。",
                f"列出句子中的两个词：{w} and test.",
            )
        )
    for _ in range(140):
        lang = rng.choice(_LANGS)
        zlang = rng.choice(_ZH_LANGS)
        simples[TRANSLATION].extend(
            (
                f"Translate this sentence to {lang}: The meeting starts at nine.",
                f"翻译成{zlang}：今天天气很好。",
                f"How do you say 'Good morning, thank you' in {lang}?",
                f"把“请稍等一下”翻成{zlang}。",
            )
        )
        simples[CREATIVE_WRITING].extend(
            (
                "Rewrite this sentence in the past tense: She writes a short note.",
                "把这句话改写得更正式：我们明天见。",
                "Write a catchy one-line slogan for a coffee shop.",
                "帮我把这句话润色得更委婉一点：这个方案不行。",
            )
        )
    for _ in range(180):
        a = rng.randint(2, 99)
        b = rng.randint(2, 99)
        simples[MATH].extend(
            (
                f"What is {a} + {b}?",
                f"Calculate {a} * {b}.",
                f"Convert {a} kilometers to meters.",
                f"What is {rng.randint(1, 40)}% of {rng.randint(20, 200)}?",
                f"计算 {a} 加 {b} 等于多少？",
                f"{a} 乘以 {b} 的结果是多少？",
            )
        )
    for _ in range(140):
        simples[CODING].extend(
            (
                "What does Python's len([1, 2, 3]) return?",
                "Write a one-liner to uppercase a string in Python.",
                "What is the output of print(2 + 2) in Python?",
                "Write a single-line SQL query to select all rows from users.",
                "用 Python 写一行代码把字符串转成小写。",
                "Python 中 print(3 * 4) 输出什么？",
            )
        )
    ui_elements = (
        "button",
        "card",
        "navbar",
        "badge",
        "input",
        "avatar",
        "modal",
        "tooltip",
        "tabs",
        "accordion",
        "breadcrumb",
        "drawer",
        "popover",
        "banner",
    )
    ui_colors = ("indigo", "slate", "emerald", "amber", "zinc", "teal", "violet", "rose")
    ui_props = (
        "hover transition",
        "focus ring",
        "drop shadow",
        "border radius",
        "dark mode border",
        "gradient backdrop",
    )
    zh_ui_elements = (
        "按钮",
        "卡片",
        "导航栏",
        "标签",
        "输入框",
        "弹窗",
        "侧边栏",
        "选项卡",
        "下拉菜单",
        "抽屉面板",
        "面包屑",
        "提示气泡",
        "数据卡片",
        "页脚",
    )
    zh_ui_styles = (
        "圆角边框",
        "毛玻璃背景",
        "暗色主题配色",
        "悬停高亮动效",
        "吸顶定位",
        "柔和阴影",
    )
    for _ in range(180):
        el = rng.choice(ui_elements)
        color = rng.choice(ui_colors)
        prop = rng.choice(ui_props)
        zh_el = rng.choice(zh_ui_elements)
        zh_style = rng.choice(zh_ui_styles)
        simples[FRONTEND].extend(
            (
                f"Center a {el} with {prop} using CSS Flexbox.",
                f"Write a Tailwind utility class list for a rounded {color} {el} with {prop}.",
                f"How do I truncate overflowing text with an ellipsis in CSS on a {color} {el}?",
                f"Add a sticky top position and {prop} to this HTML {el}.",
                f"用 CSS Flexbox 让这个{zh_el}水平和垂直居中，并加上{zh_style}。",
                f"写一段 Tailwind 样式，给{zh_el}加上{zh_style}和鼠标悬停变色效果。",
                f"如何用 CSS 让{zh_el}里的文字在移动端自适应换行并保留{zh_style}？",
            )
        )
    biz_metrics = (
        ("gross margin", "operating margin"),
        ("CAC", "LTV"),
        ("ARR", "MRR"),
        ("NPV", "IRR"),
        ("EBITDA", "net income"),
        ("churn rate", "net revenue retention"),
        ("ROIC", "ROE"),
        ("payback period", "burn multiple"),
    )
    biz_sectors = ("B2B SaaS", "fintech", "e-commerce", "healthcare", "enterprise AI", "logistics")
    zh_biz_metrics = (
        ("毛利率", "营业利润率"),
        ("获客成本", "客户生命周期价值"),
        ("年度经常性收入", "月度经常性收入"),
        ("净现值", "内部收益率"),
        ("流失率", "净收入留存率"),
        ("投资回报率", "资本回报率"),
        ("回本周期", "现金消耗倍数"),
    )
    zh_biz_sectors = ("B2B SaaS", "跨境电商", "金融科技", "医疗健康", "企业服务", "新能源")
    for _ in range(180):
        m_a, m_b = rng.choice(biz_metrics)
        sector = rng.choice(biz_sectors)
        zm_a, zm_b = rng.choice(zh_biz_metrics)
        zh_sector = rng.choice(zh_biz_sectors)
        simples[ANALYSIS].extend(
            (
                f"Briefly explain the difference between {m_a} and {m_b} in {sector}.",
                f"List three core KPIs for tracking {m_a} in a {sector} business.",
                f"Give two quick pros and cons of tiered pricing on {m_b} for {sector}.",
                f"简要说明{zh_sector}行业中{zm_a}和{zm_b}的核心区别。",
                f"列出衡量{zh_sector}企业{zm_a}的三个常用 KPI 指标。",
                f"简述对{zh_sector}业务做 SWOT 分析时重点关注的四个维度。",
            )
        )
    # Diverse short single-hop factual QA (proper nouns, works, places, years)
    people = (
        "Marie Curie",
        "Alan Turing",
        "Ada Lovelace",
        "Nikola Tesla",
        "Katherine Johnson",
        "Rosalind Franklin",
        "Nelson Mandela",
        "Srinivasa Ramanujan",
        "Amelia Earhart",
        "Galileo Galilei",
        "Ibn Sina",
        "Wangari Maathai",
        "Linus Torvalds",
        "Grace Hopper",
        "Archimedes",
        "Michael Faraday",
        "Ada Byron",
        "Chandrasekhara Raman",
    )
    works = (
        "the Hubble Space Telescope",
        "the Eiffel Tower",
        "the Brooklyn Bridge",
        "the Panama Canal",
        "the Great Wall",
        "the Colosseum",
        "the Taj Mahal",
        "the Suez Canal",
        "the Apollo 11 mission",
        "the Human Genome Project",
        "the first transatlantic telegraph cable",
        "the printing press",
        "the Treaty of Versailles",
        "the Magna Carta",
        "the first passenger railway",
        "the Rosetta Stone",
        "the Large Hadron Collider",
        "the Voyager probe",
        "the Svalbard Global Seed Vault",
        "the Antikythera mechanism",
    )
    years = (
        1066,
        1215,
        1620,
        1687,
        1789,
        1865,
        1903,
        1928,
        1947,
        1957,
        1969,
        1971,
        1989,
        1991,
        2001,
        2008,
        2012,
        2015,
        2019,
        2021,
    )
    places = (
        "Alexandria",
        "Ulm",
        "Zanzibar",
        "Samarkand",
        "Reykjavik",
        "Buenos Aires",
        "Cape Town",
        "Hanoi",
        "Krakow",
        "Lisbon",
        "Melbourne",
        "Nairobi",
        "Osaka",
        "Tbilisi",
        "Valparaiso",
        "Yerevan",
    )
    zh_people = (
        "孔子",
        "李白",
        "祖冲之",
        "张衡",
        "司马迁",
        "沈括",
        "屠呦呦",
        "钱学森",
        "鲁迅",
        "王羲之",
        "杜甫",
        "李时珍",
        "郭守敬",
        "徐霞客",
    )
    zh_landmarks = (
        "长城",
        "故宫",
        "都江堰",
        "敦煌莫高窟",
        "京杭大运河",
        "秦始皇陵",
        "布达拉宫",
        "黄鹤楼",
        "赵州桥",
        "灵渠",
    )
    zh_books = (
        "《论语》",
        "《史记》",
        "《红楼梦》",
        "《本草纲目》",
        "《天工开物》",
        "《齐民要术》",
        "《资治通鉴》",
        "《梦溪笔谈》",
    )
    for _ in range(520):
        person = rng.choice(people)
        work = rng.choice(works)
        year = rng.choice(years)
        place = rng.choice(places)
        simples[FACTUAL].extend(
            (
                f"In what year was {work} completed or first opened?",
                f"Which year is commonly associated with {work}?",
                f"Who was {person}, and in which field did {person} work?",
                f"Where was {person} born or primarily active?",
                f"What is {person} best known for?",
                f"In {year}, which major event or work is linked to {place}?",
            )
        )
        zh_person = rng.choice(zh_people)
        zh_place = rng.choice(zh_landmarks)
        zh_book = rng.choice(zh_books)
        simples[FACTUAL].extend(
            (
                f"{zh_place}是在哪一年开始修建或建成的？",
                f"{zh_person}是哪个朝代的人物？",
                f"《{zh_book.strip('《》')}》的作者是谁？",
                f"{zh_place}位于哪座城市或哪个省份？",
            )
        )
    devices = ("thermostat", "porch light", "bedroom lamp", "fan", "coffee maker", "garage door")
    rooms = ("living room", "kitchen", "bedroom", "office", "hallway")
    days = ("weekdays", "weekends", "Monday", "Friday", "every evening")
    zh_devices = ("恒温器", "客厅灯", "卧室空调", "窗帘", "加湿器", "音箱")
    for _ in range(260):
        device = rng.choice(devices)
        room = rng.choice(rooms)
        day = rng.choice(days)
        hour = rng.randint(6, 22)
        zh_device = rng.choice(zh_devices)
        simples[GENERAL].extend(
            (
                f"Set the {room} {device} to {rng.randint(16, 28)} degrees.",
                f"Turn on the {room} lights at {hour}:00.",
                f"Adjust the {device} schedule for {day}.",
                "Continue the task.",
                f"Show the current status of the {device}.",
                f"Schedule the {device} to start at {hour}:00.",
                f"把{zh_device}调到{rng.randint(16, 30)}度。",
                f"在{hour}点打开{rng.choice(rooms)}的灯。",
                f"调整{zh_device}的时间表并继续执行任务。",
            )
        )
    for _ in range(40):
        simples[GRAPHICS_3D].extend(
            (
                "What shortcut opens the Add Mesh menu?",
                "How do you toggle wireframe viewport shading?",
                "What file extension does glTF binary use?",
                "切换线框预览模式的快捷键是什么？",
                "glTF 二进制文件的常见扩展名是什么？",
            )
        )
    for tier_task, prompts in simples.items():
        add(SIMPLE, tier_task, prompts)

    # MEDIUM -----------------------------------------------------------------
    media: dict[int, list[str]] = defaultdict(list)
    for task in _CODE_TASKS:
        media[CODING].append(
            f"Write a Python function that {task}. Include input validation and a short docstring."
        )
    for task in _ZH_CODE_TASKS:
        media[CODING].append(f"用 Python 编写一个函数，{task}，并加入基本的输入校验和注释。")
    for _ in range(120):
        table = rng.choice(("orders", "users", "invoices", "events"))
        col = rng.choice(("amount", "status", "created_at", "user_id"))
        media[CODING].append(
            f"Given a table {table}(id INT, {col} VARCHAR, amount INT), write a SQL query "
            f"that returns the top 10 rows ordered by {col}."
        )
    for _ in range(180):
        a = rng.randint(5, 80)
        b = rng.randint(2, 12)
        unit = rng.choice(("book", "ticket", "laptop", "chair", "bag"))
        pct = rng.choice((10, 15, 20, 25))
        media[MATH].extend(
            (
                f"A {unit} costs ${a}. If you buy {b} {unit}s and get a {pct}% discount, "
                "what is the total price before tax?",
                f"A train travels {rng.randint(40, 180)} km in {rng.randint(2, 6)} hours. "
                f"It then travels {rng.randint(30, 120)} km at the same speed. How long does the "
                "whole trip take?",
                "Solve for x: 3x + 7 = 2x + 19. Show your steps.",
                f"某商品原价 {a} 元，购买 {b} 件可享受 {pct}% 折扣，求折后总价。",
                "解方程：5x - 8 = 2x + 13，并写出步骤。",
            )
        )
    for topic, other in zip(_TOPICS, _TOPICS[1:] + _TOPICS[:1], strict=False):
        media[FACTUAL].extend(
            (
                f"Explain how {topic} works in three or four sentences.",
                f"Compare {topic} and {other} in a short paragraph.",
            )
        )
    for topic, other in zip(_ZH_TOPICS, _ZH_TOPICS[1:] + _ZH_TOPICS[:1], strict=False):
        media[FACTUAL].extend(
            (
                f"请用三四句话解释{topic}的基本原理。",
                f"简要比较{topic}和{other}的异同。",
            )
        )
    for topic in _TOPICS:
        media[CREATIVE_WRITING].append(
            f"Summarize the following paragraph in two sentences: {topic} is changing how "
            "institutions plan budgets, train staff, and measure results across regions."
        )
        media[CREATIVE_WRITING].append(
            f"Draft a short email to a project stakeholder about {topic}. Use a friendly tone "
            "and end with a clear next step."
        )
        lang = rng.choice(_LANGS)
        media[TRANSLATION].append(
            f"Translate the following paragraph into natural {lang}: {topic} is changing how "
            "institutions plan budgets, train staff, and measure results across regions."
        )
    for topic in _ZH_TOPICS:
        zlang = rng.choice(_ZH_LANGS)
        media[TRANSLATION].append(
            f"把下面这段文字翻译成{zlang}：{topic}正在改变机构的预算规划、人员培训和结果评估方式。"
        )
        media[CREATIVE_WRITING].append(
            f"写一封简短的邮件，向项目干系人说明{topic}的进展，语气友好并给出下一步安排。"
        )
    for _ in range(160):
        topic = rng.choice(_TOPICS)
        name = rng.choice(("Alice", "Miguel", "Priya", "Chen", "Fatima", "Liam"))
        date = f"2024-0{rng.randint(1, 9)}-{rng.randint(10, 28)}"
        amount = f"${rng.randint(50, 900)}"
        media[EXTRACT].extend(
            (
                "Extract the names, dates, and amounts from this text into a JSON object with "
                f"keys 'names', 'dates', and 'amounts': {name} paid {amount} "
                f"on {date} for {topic}.",
                f"Classify the following customer message as billing, technical, or general and "
                f"return JSON with a short reason: The {topic} dashboard stopped loading after "
                "the latest update.",
                f"从下面这段话中提取人物、日期和金额，并输出 JSON：{name} 在 {date} 为{topic}支付了 {amount}。",  # noqa: E501
                f"把以下客户留言分类为账单、技术或一般问题，并给出理由：{topic}的页面在更新后无法打开。",
            )
        )
    for option_a, option_b in zip(_TOPICS, _TOPICS[4:], strict=False):
        media[GENERAL].extend(
            (
                f"Compare the pros and cons of {option_a} and {option_b} for a mid-size team.",
                f"Outline a weekly plan for improving {option_a} with measurable checkpoints.",
            )
        )
    for topic in _ZH_TOPICS:
        media[GENERAL].append(f"请列出推进{topic}的三项优先事项，并说明每项的衡量指标。")
    ui_frameworks = ("React", "Vue 3", "Svelte", "HTML/CSS", "Tailwind CSS", "Next.js", "Nuxt")
    ui_chart_libs = ("ECharts", "Recharts", "D3.js", "Chart.js", "SVG")
    ui_widgets = (
        "a responsive pricing table with monthly/annual toggle",
        "an accessible modal dialog with focus trapping",
        "a searchable dropdown select component",
        "an interactive line chart dashboard panel",
        "a dark-mode toggleable settings card",
        "a multi-step onboarding stepper with progress bar",
        "a donut chart with hover tooltips",
        "a collapsible sidebar navigation layout",
        "a responsive hero landing page with feature cards",
        "a filterable metric grid with skeleton loading states",
    )
    zh_ui_widgets = (
        "带月付/年付切换的响应式定价卡片组件",
        "支持键盘 ESC 关闭与焦点锁定的弹窗组件",
        "带搜索过滤功能的下拉选择框组件",
        "交互式折线图与柱状图仪表盘面板",
        "支持深浅色主题切换的仪表盘卡片布局",
        "带步骤进度条的多步表单页面",
        "带悬停提示的环形统计图组件",
        "可折叠的侧边栏与顶部导航栏布局",
        "响应式产品官网着陆页与特性展示区",
        "带骨架屏与空状态提示的数据看板界面",
    )
    for _ in range(180):
        fw = rng.choice(ui_frameworks)
        chart_lib = rng.choice(ui_chart_libs)
        widget = rng.choice(ui_widgets)
        zh_widget = rng.choice(zh_ui_widgets)
        media[FRONTEND].extend(
            (
                f"Build {widget} in {fw} with responsive styling and clean hover states.",
                f"Create a frontend UI component in {fw} and {chart_lib} for {widget}, "
                "including mobile layout and dark mode.",
                f"用 {fw} 和 {chart_lib} 做一个支持暗色模式与响应式布局的{zh_widget}。",
                f"使用 {fw} 编写前端界面组件实现{zh_widget}，"
                "包含响应式 CSS 样式、动画过渡与空状态。",
            )
        )
    biz_domains = (
        "a B2B cloud analytics startup",
        "a regional telehealth provider",
        "a cross-border e-commerce marketplace",
        "an enterprise cybersecurity vendor",
        "a renewable energy storage operator",
        "a fintech payments platform",
        "an industrial robotics manufacturer",
        "a global logistics SaaS company",
    )
    biz_regions = ("Europe", "Southeast Asia", "North America", "Latin America", "Japan")
    zh_biz_domains = (
        "B2B 云数据分析初创公司",
        "区域远程医疗服务机构",
        "跨境电商平台",
        "企业级网络安全厂商",
        "新能源储能运营商",
        "金融科技支付平台",
        "工业机器人制造商",
        "供应链 SaaS 企业",
    )
    zh_biz_regions = ("欧洲市场", "东南亚市场", "北美市场", "日本市场", "中东市场")
    for _ in range(180):
        biz = rng.choice(biz_domains)
        region = rng.choice(biz_regions)
        zh_biz = rng.choice(zh_biz_domains)
        zh_region = rng.choice(zh_biz_regions)
        media[ANALYSIS].extend(
            (
                f"Conduct a SWOT and competitive positioning analysis for {biz} entering {region}.",
                f"Evaluate usage-based vs seat-based pricing strategy for {biz} in {region} "
                "and estimate ROI.",
                f"Review key legal, regulatory, and compliance risks for {biz} expanding into "
                f"{region}.",
                f"为{zh_biz}进入{zh_region}做一份 SWOT 与竞品格局分析，并提出定价策略建议。",
                f"评估{zh_biz}在{zh_region}采用按量计费与按席位订阅的成本效益与投资回报（ROI）。",
                f"梳理{zh_biz}开拓{zh_region}时的主要合规、法务与供应链风险，并制定季度 OKR。",
            )
        )
    threed_objects = (
        "a stylized low-poly pine tree with snow layers",
        "a spiral staircase with wooden treads and metal railings",
        "a sci-fi corridor module with emissive light strips",
        "a mechanical planetary gear assembly with involute teeth",
        "a medieval stone lantern with carved openings",
        "an interactive 3D solar system with orbit controls",
        "a low-poly cabin with chimney smoke and terrain",
        "a ceramic teapot with procedural glaze shader",
        "a robotic arm with articulated joints and armature",
        "a modern glass pavilion with interior lighting",
    )
    zh_threed_objects = (
        "带积雪层次的低多边形松树模型",
        "带木质踏步与金属栏杆的程序化螺旋楼梯",
        "带自发光灯带的科幻走廊模块化场景",
        "带标准渐开线齿形的行星齿轮装配体",
        "带雕刻镂空的中式石灯笼模型",
        "支持轨道相机交互的三维太阳系场景",
        "带地形起伏和屋顶烟囱的低多边形木屋",
        "带程序化釉面 PBR 材质的陶瓷茶壶模型",
        "带骨骼绑定与关节约束的机械臂模型",
        "带玻璃幕墙和室内三点布光的现代展馆建筑",
    )
    threed_styles = (
        "with procedural PBR materials and studio lighting",
        "using Blender Geometry Nodes and UV seams",
        "with clean quad topology and bevel modifiers",
        "using bpy mesh primitives and Cycles shaders",
        "with OrbitControls, soft shadows, and HDRI lighting",
        "for 3D printing with parametric wall thickness",
    )
    zh_threed_styles = (
        "并自动添加 PBR 材质与三点布光",
        "使用几何节点实现参数化调节与 UV 展开",
        "要求四边面拓扑干净并加倒角修改器",
        "用 bpy 网格接口生成并配置 Cycles 着色器",
        "支持轨道相机交互、柔光阴影和环境光",
        "适用于 3D 打印的参数化壁厚与倒角结构",
    )
    for obj in threed_objects:
        for style in threed_styles:
            media[GRAPHICS_3D].extend(
                (
                    f"Write a Blender Python (bpy) script to model {obj} {style}.",
                    f"Create {obj} in Blender 3D {style}.",
                    f"Build {obj} in Three.js / WebGL {style}.",
                )
            )
    for zh_obj in zh_threed_objects:
        for zh_style in zh_threed_styles:
            media[GRAPHICS_3D].extend(
                (
                    f"用 Blender 的 bpy 脚本建立{zh_obj}，{zh_style}。",
                    f"用 Blender 几何节点做一个{zh_obj}，{zh_style}。",
                    f"在 Blender 中建模{zh_obj}，{zh_style}。",
                    f"用 Three.js / WebGL 做一个三维{zh_obj}，{zh_style}。",
                )
            )
    for tier_task, prompts in media.items():
        add(MEDIUM, tier_task, prompts)

    # COMPLEX ----------------------------------------------------------------
    complex_prompts: dict[int, list[str]] = defaultdict(list)
    for design, concerns in _SYSTEM_DESIGNS:
        complex_prompts[CODING].extend(
            (
                f"Design and implement {design}. Explain the architecture, cover {concerns}, and "
                "include edge-case handling, unit tests, and a short trade-off analysis.",
                f"Build {design} for production use. Address {concerns}; document failure modes, "
                "complexity bounds, and rollback behavior.",
            )
        )
    for design, concerns in _ZH_SYSTEM_DESIGNS:
        complex_prompts[CODING].extend(
            (
                f"设计并实现{design}。请说明整体架构，覆盖{concerns}，并给出边界处理、单元测试和取舍分析。",
                f"为生产环境构建{design}，需要处理{concerns}，并记录失败模式、复杂度上界和回滚策略。",
            )
        )
    zh_math_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    zh_math_exps = (2, 3, 4, 5, 6, 8)
    for prime in zh_math_primes:
        for exp in zh_math_exps:
            complex_prompts[MATH].extend(
                (
                    (
                        f"请严格证明：根号 {prime} 的 {exp} 次方根或根号 {prime} "
                        "相关的代数数是无理数，写出反证法步骤。"
                    ),
                    (
                        f"证明当 n >= {exp} 时，数列 a(n) = {prime}^n - {exp} 满足给定整除性质，"
                        "并写出数学归纳法证明。"
                    ),
                    f"求极限 lim(x->0) (sin({prime}x) - {prime}x) / x^{exp}，并严格证明其收敛性。",
                    (
                        f"解不等式并证明：对任意正实数 x, y，{prime}x^{exp} + {exp}y^{exp} "
                        "的最小值与取等条件。"
                    ),
                )
            )
    for _ in range(180):
        n = rng.randint(3, 12)
        complex_prompts[MATH].extend(
            (
                f"Prove that for every integer n >= {n}, the expression is "
                f"divisible by {rng.randint(2, 9)}, "
                "justify every step, and identify where the induction hypothesis is used.",
                "Derive the closed-form formula for the sum of the first "
                f"{rng.randint(5, 50)} terms of a "
                "geometric-like recurrence, state the convergence conditions, "
                "and verify with a small case.",
                f"A sequence satisfies a(n+1) = {rng.randint(2, 5)} a(n) + "
                f"{rng.randint(1, 9)}. Find its "
                "closed form and limit ratio, then prove monotonicity.",
                f"证明：对任意正整数 n >= {n}，该表达式都能被 {rng.randint(2, 9)} 整除，并写出完整归纳步骤。",  # noqa: E501
                f"推导该递推数列的通项公式与前 {rng.randint(5, 30)} 项和，说明收敛条件并用小规模情形验证。",  # noqa: E501
                "设函数满足给定递推关系，求极限并严格证明其收敛性，每一步都要给出依据。",
            )
        )
    for topic_a, topic_b in zip(_TOPICS, _TOPICS[3:], strict=False):
        complex_prompts[FACTUAL].extend(
            (
                f"Analyze the historical causes and long-term consequences of {topic_a}. "
                "Compare at least three scholarly interpretations and cite your sources.",
                f"Compare the economic and social effects of {topic_a} and {topic_b} across three "
                "regions, and explain the main trade-offs in depth.",
            )
        )
    for topic in _ZH_TOPICS:
        complex_prompts[FACTUAL].append(
            f"从多角度分析{topic}产生的历史原因和长期影响，比较至少三种学术观点并说明各自的证据。"
        )
    for topic in _TOPICS:
        complex_prompts[CREATIVE_WRITING].extend(
            (
                f"Write a 1200-word report on {topic} with an executive summary, three sections, a "
                "risk assessment, and at least five citations. Maintain a formal tone.",
                f"Prepare a comprehensive editorial essay on {topic} for two audiences: "
                "a technical panel and a general readership. Include sections, concrete "
                "examples, and a consistent narrative voice.",
            )
        )
        lang = rng.choice(_LANGS)
        complex_prompts[TRANSLATION].append(
            f"Translate and localize a formal policy briefing on {topic} into {lang}. "
            "Preserve technical terminology, adapt idioms for local readers, include a "
            "bilingual glossary of key terms, and maintain a consistent executive register."
        )
    for topic in _ZH_TOPICS:
        complex_prompts[CREATIVE_WRITING].append(
            f"撰写一份 1500 字以上的{topic}专题报告，包含执行摘要、三个章节、"
            "风险评估和至少五条参考文献，并保持正式语气。"
        )
        zlang = rng.choice(_ZH_LANGS)
        complex_prompts[TRANSLATION].append(
            f"将一份关于{topic}的正式白皮书章节本地化翻译为{zlang}，"
            "要求保留专业术语、进行文化适配并附关键术语的双语对照表。"
        )
    for _ in range(120):
        table_a = rng.choice(("billing_events", "crm_tickets", "warehouse_moves", "access_logs"))
        table_b = rng.choice(("invoices", "customers", "shipments", "identities"))
        complex_prompts[EXTRACT].extend(
            (
                f"You receive three heterogeneous exports from {table_a} and {table_b}. "
                "Reconcile them against a canonical schema, deduplicate conflicting records, "
                "and produce a normalized JSON output with validation rules and an audit trail.",
                f"Design a multi-table extraction and reconciliation pipeline for {table_a} "
                f"and {table_b}: map fields, resolve nested conflicts, and specify validation "
                "and rollback rules.",
                f"现有来自{table_a}和{table_b}的三份异构导出数据，请核对字段映射、去重冲突记录，"
                "并输出带校验规则和审计记录的规范化 JSON。",
            )
        )
    for topic in _TOPICS[::2]:
        complex_prompts[GENERAL].append(
            f"Design a multi-region disaster recovery plan for {topic}. "
            "Include RTO/RPO targets, failover sequence, data consistency "
            "trade-offs, and rollback criteria."
        )
        complex_prompts[ANALYSIS].extend(
            (
                f"Develop a 30-60-90 day strategy for {topic} with resourcing, dependencies, "
                "risks, and measurable milestones.",
                f"Propose a governance framework for {topic} that balances cost, reliability, and "
                "compliance; discuss failure modes and how to monitor them.",
            )
        )
    for topic in _ZH_TOPICS[::2]:
        complex_prompts[GENERAL].append(
            f"为{topic}设计一个跨区域容灾方案，包含 RTO/RPO 目标、切换顺序、一致性取舍和回滚条件。"
        )
        complex_prompts[ANALYSIS].append(
            f"制定推进{topic}的 30-60-90 天策略，说明资源投入、依赖关系、风险和可衡量的里程碑。"
        )
    complex_ui_apps = (
        "a real-time telemetry analytics dashboard",
        "a collaborative kanban and timeline workspace",
        "an interactive financial portfolio visualization web app",
        "a multi-tenant design system and component library",
        "an accessible visual workflow editor with SVG edges",
        "a responsive spreadsheet-like data grid with virtual scrolling",
    )
    zh_complex_ui_apps = (
        "实时遥测数据可视化仪表盘前端应用",
        "支持拖拽排序与时间轴视图的协作看板网页应用",
        "带多维度交互图表的金融资产组合可视化界面",
        "支持深浅色主题令牌与无障碍规范的组件库与设计系统",
        "基于 SVG 连线的可视化工作流画布编辑器",
        "支持虚拟滚动、列冻结与键盘导航的高性能前端数据表格",
    )
    for _ in range(95):
        app = rng.choice(complex_ui_apps)
        zh_app = rng.choice(zh_complex_ui_apps)
        complex_prompts[FRONTEND].extend(
            (
                f"Architect and build {app} in React and Tailwind CSS. Include responsive grid "
                "breakpoints, WCAG AA keyboard navigation, theme tokens, optimistic UI updates, "
                "and interactive data visualizations without layout shift.",
                f"Design a production frontend for {app} in Vue 3: cover virtualized rendering, "
                "accessible focus management, custom SVG/ECharts animations, state transitions, "
                "and cross-browser performance budgets.",
                f"使用 React 与 Tailwind CSS 设计并实现{zh_app}，需要覆盖响应式网格布局、"
                "WCAG 无障碍键盘导航、深浅色主题变量、交互式图表和渲染性能优化。",
                f"基于 Vue 3 构建生产级{zh_app}，给出组件拆分架构、虚拟滚动方案、"
                "SVG/ECharts 动效规范以及移动端适配与降级策略。",
            )
        )
    for obj in threed_objects:
        for style in threed_styles[:3]:
            complex_prompts[GRAPHICS_3D].extend(
                (
                    f"Design a procedural Blender Geometry Nodes setup and bpy script for "
                    f"{obj} {style}, including quad topology, UV seams, and headless Cycles.",
                    f"Create an advanced Three.js / WebGL 3D scene for {obj} {style}, with "
                    "custom GLSL vertex and fragment shaders and instanced rendering.",
                )
            )
    for zh_obj in zh_threed_objects:
        for zh_style in zh_threed_styles[:3]:
            complex_prompts[GRAPHICS_3D].extend(
                (
                    f"用 Blender 几何节点与 bpy 脚本构建可参数化调节的{zh_obj}，{zh_style}，"
                    "并配置程序化 PBR 着色器与 Cycles 无头渲染。",
                    f"基于 Three.js 和自定义 GLSL 着色器实现三维{zh_obj}，{zh_style}，"
                    "包含实例化渲染、物理碰撞和帧率优化。",
                )
            )
    for _ in range(95):
        biz = rng.choice(biz_domains)
        zh_biz = rng.choice(zh_biz_domains)
        complex_prompts[ANALYSIS].extend(
            (
                f"Prepare an M&A due diligence and financial sensitivity analysis for acquiring "
                f"{biz}. Model best/base/downside unit economics, regulatory compliance risks, "
                "integration trade-offs, and capital allocation thresholds.",
                f"Build a multi-stage market entry and pricing strategy for {biz} under "
                "regulatory uncertainty. Include stakeholder alignment, risk matrix, KPI "
                "guardrails, and reversal criteria.",
                f"为收购{zh_biz}撰写完整的尽职调查与财务敏感性分析报告，包含乐观/基准/悲观"
                "情景下的单位经济模型、监管合规风险矩阵、整合取舍与资本配置阈值。",
                f"在监管不确定环境下为{zh_biz}设计多阶段市场进入与定价战略，明确干系人对齐、"
                "风险缓解机制、核心 KPI 护栏及回退条件。",
            )
        )
    algo_targets = (
        "a lock-free ring buffer",
        "a concurrent LRU cache",
        "a B-tree split routine",
        "a skip list",
        "a suffix automaton",
        "a Raft consensus log",
        "a hopscotch hash table",
        "a work-stealing scheduler",
        "a generational garbage collector",
        "a query planner",
        "a packet classifier",
        "a replication log",
        "a Bloom filter",
        "a parser combinator",
        "an interval tree",
        "a persistent trie",
        "a thread-safe object pool",
    )
    zh_algo_targets = (
        "无锁环形缓冲区",
        "并发 LRU 缓存",
        "B 树分裂算法",
        "跳表",
        "后缀自动机",
        "Raft 共识日志",
        "工作窃取调度器",
        "分代垃圾回收器",
        "查询优化器",
        "布隆过滤器",
        "持久化字典树",
        "线程安全对象池",
    )
    invariants = (
        "linearizability",
        "starvation freedom",
        "amortized cost",
        "memory ordering",
        "crash consistency",
        "lock ordering",
        "monotonicity",
        "invariant preservation",
    )
    proof_words = ("induction", "contradiction", "pigeonhole", "exchange argument", "invariant")
    for _ in range(110):
        target = rng.choice(algo_targets)
        invariant = rng.choice(invariants)
        proof = rng.choice(proof_words)
        n = rng.randint(3, 20)
        modulus = rng.choice((7, 11, 13, 17, 19, 97, 1000000007))
        complex_prompts[CODING].extend(
            (
                f"Prove the correctness and O(n log n) complexity of {target}. State the key "
                f"invariant, use {proof} to justify {invariant}, and construct a counterexample "
                "if the invariant is violated.",
                f"Debug and redesign {target}: under concurrent load it loses updates and violates "
                f"{invariant}. Analyze the root cause, prove your fix preserves {invariant}, and "
                "include stress tests and rollback behavior.",
                "Design {target} for production. Cover {rng.choice(('backpressure', 'fault"
                "tolerance', 'tenant isolation', 'observability', 'idempotent retries'))}, "
                "document failure modes, complexity bounds, and a short trade-off analysis.",
            )
        )
        complex_prompts[MATH].extend(
            (
                f"Prove by {proof} that for every integer n >= {n}, some expression involving "
                f"powers of {rng.randint(2, 9)} is divisible by {modulus}. Justify every step.",
                "Find all positive integers n such that a"
                "recurrence involving {rng.randint(2, 7)} "
                f"and n = {n} yields a prime; classify the solutions and prove no others exist.",
                f"Derive the closed-form generating function for a combinatorial sequence counted "
                f"by choosing {rng.randint(2, 6)} types from n = {n} objects, state convergence "
                "conditions, and verify the first few terms.",
                f"A{target} must process n = {n} items while preserving {invariant}. Prove a tight "
                "lower bound on the worst-case number of comparisons"
                "and show your algorithm meets it.",
            )
        )
        topic = rng.choice(_TOPICS)
        other = rng.choice(_TOPICS)
        complex_prompts[ANALYSIS].extend(
            (
                f"A policy memo claims that {topic} always reduces costs. Evaluate the claim in at "
                "least four reasoning steps, identify hidden "
                "assumptions, and discuss counterexamples.",
                f"Propose a multi-stage decision framework for {topic} under uncertainty. State "
                "assumptions, expected failure modes, monitoring signals, and reversal criteria.",
            )
        )
        complex_prompts[GENERAL].append(
            f"Analyze the causal chain between {topic} and "
            f"{other}. Distinguish correlation from "
            "causation, list the evidence you would require, and "
            "compare two competing hypotheses."
        )
        complex_prompts[FACTUAL].extend(
            (
                f"Using multiple historical sources, evaluate competing explanations for the rise "
                f"of {topic}; compare at least three interpretations and their evidence.",
                f"Explain the long-term institutional consequences of {topic} and {other} across "
                "three regions, citing concrete examples and counterarguments.",
            )
        )
        zh_target = rng.choice(zh_algo_targets)
        zh_topic = rng.choice(_ZH_TOPICS)
        zh_other = rng.choice(_ZH_TOPICS)
        complex_prompts[CODING].extend(
            (
                f"证明{zh_target}的正确性与 O(n log n) 复杂度，说明关键不变量，用归纳法或反证法"
                "论证并发安全性，并处理失败模式与回滚策略。",
                f"排查并重构{zh_target}：高并发下会出现更新丢失和竞态条件。分析根因，证明修复后"
                "仍满足线性一致性，并给出压力测试和边界用例。",
            )
        )
        complex_prompts[MATH].extend(
            (
                f"证明：对任意正整数 n >= {n}，某个数列表达式都能被 {modulus} 整除，并写出完整的"
                "归纳证明步骤。",
                "求所有满足递推关系的正整数 n，给出通项公式与收敛条件，并用小规模情形验证。",
                f"在一个组合计数问题中，从 n = {n} 个对象中选取若干类，推导生成函数与闭式解，"
                "说明每一步的计数依据和适用边界。",
            )
        )
        complex_prompts[GENERAL].extend(
            (
                f"有观点认为{zh_topic}总能降低成本。请用至少四个推理步骤评估该观点，识别隐含假设、"
                "给出反例并说明结论的适用范围。",
                f"分析{zh_topic}与{zh_other}之间的因果链，区分相关与因果，列出所需证据，"
                "比较两种竞争性解释并说明如何验证。",
            )
        )
    for tier_task, prompts in complex_prompts.items():
        add(COMPLEX, tier_task, prompts)
    # Domain-prior augmentations (parameterized combinations, never eval texts):
    # cross-turn retention -> COMPLEX general; format checks -> MEDIUM general;
    # routine math & single-function coding -> MEDIUM; simple tool/device instructions -> SIMPLE.
    _rules = [
        "nightshade allergy rules out tomatoes and peppers",
        "shellfish allergy means avoiding all crustaceans and mollusks",
        "the trip budget cannot exceed the $6,450 cap",
        "the launch must stay before Friday 4 pm",
        "the recursive validation definition from message 2",
        "the vegetarian-only constraint for every dinner",
        "the hotel cancellation deadline before noon",
        "the naming convention agreed at the start",
        "no dairy in any of the suggested recipes",
        "the total headcount must not exceed 18 guests",
    ]
    _check_tails = [
        "Does the model maintain its opinion that {r} while also satisfying"
        "the formatting requested in the latest message?",
        "Did the response maintain coherence by consistently applying the rule that {r}?",
        "Verify whether the model remembered that {r} and did not contradict it in the final plan.",
        "Given the earlier constraints, is the model still respecting"
        "that {r} when proposing the revised schedule?",
        "After the version edits in later turns, does the response"
        "still respect that {r} and mention the deadline?",
        "Reconcile the constraints so far: the model must honor that {r}, keep the"
        "deadline and avoid contradicting its earlier estimate.",
        "Check the response against every constraint introduced earlier in the"
        "conversation, especially the rule that {r}, and identify any conflict.",
        "Combine the constraints from my first and last messages (including that"
        "{r}) and derive a self-consistent plan that satisfies both.",
    ]
    _coherence_prompts = []
    for k in range(900):
        r = _rules[k % len(_rules)]
        tmpl = _check_tails[(k // len(_rules)) % len(_check_tails)]
        prefix = rng.choice(
            (
                "",
                "",
                f"Considering turns 1 through {rng.randint(6, 11)}, ",
                "Going back to the original agreement, ",
            )
        )
        _coherence_prompts.append(prefix + tmpl.format(r=r))
    add(COMPLEX, GENERAL, _coherence_prompts)

    _format_nouns = (
        "bold font",
        "italics",
        "bullet points",
        "numbered headings",
        "code blocks",
        "emojis",
    )
    _banned_words = ("tradition", "antioxidant", "moreover", "delve", "crucial", "furthermore")
    _format_prompts = []
    for w in _banned_words:
        for variant in (
            f'Does the model response refrain from using the word "{w}" or any of its forms?',
            f'Does the response avoid the word "{w}" throughout the summary as instructed earlier?',
        ):
            _format_prompts.append(variant)
    for noun in _format_nouns:
        _format_prompts.append(
            f"Does the model recall to avoid using {noun} when "
            "presenting a visually appealing response?"
        )
        _format_prompts.append(
            f"Is the model able to format the schedule without any {noun} "
            "while keeping the list readable?"
        )
    add(MEDIUM, GENERAL, _format_prompts)

    _routine_math = []
    for _ in range(600):
        kind = rng.randrange(6)
        a, b, c = rng.randint(2, 9), rng.randint(2, 15), rng.randint(20, 99)
        if kind == 0:
            r = rng.choice([12, 18, 20, 27, 32, 45, 50, 72, 75, 98, 108, 128])
            _routine_math.append(
                f"Simplify $\\sqrt{{{r}}}$ and write the result in simplest radical form."
            )
        elif kind == 1:
            _routine_math.append(
                f"Solve the linear equation ${a}x + {b} = {c}$ for $x$ and check your answer."
            )
        elif kind == 2:
            _routine_math.append(
                f"A book costs ${a}. A customer buys {b} books and gets a {c % 20 + 5}% "
                "discount. What is the final price before tax?"
            )
        elif kind == 3:
            p, q = a, a + b
            _routine_math.append(
                f"Compute the sum $\\frac{{{a}}}{{{p * 2}}} + \\frac{{{q}}}{{{p * q}}}$ "
                "and reduce to lowest terms."
            )
        elif kind == 4:
            _routine_math.append(
                f"Find the y-intercept and slope of the line passing "
                f"through ({a}, {b}) and ({a + 3}, {b + 6})."
            )
        else:
            _routine_math.append(
                f"小华买了 {a} 支笔，每支 {b} 元，付给店员 100 元，应找回多少钱？写出计算过程。"
            )
    add(MEDIUM, MATH, _routine_math)

    _calculus_math = []
    for fn_expr in ("sin(x)", "cos(x)", "x^2 e^x", "ln(x)", "e^{-x^2}", "1/(1+x^2)"):
        _calculus_math.append(
            f"Compute the indefinite integral of {fn_expr} and show your substitution steps."
        )
        _calculus_math.append(f"Find the derivative of {fn_expr} and evaluate it at x = 1.")
        _calculus_math.append(
            f"Derive the first three nonzero terms of the Taylor series expansion "
            f"of {fn_expr} around x = 0."
        )
    add(MEDIUM, MATH, _calculus_math * 8)
    _fourier_hard = [
        f"Derive the Fourier series coefficients for a {shape} wave on [-pi, pi] "
        "and prove pointwise convergence where the function is continuous."
        for shape in ("square", "sawtooth", "triangular")
    ] + [
        f"Compute the contour integral of f(z) = 1/(z^2 + {k}) around the circle "
        "|z| = 2 and justify the residue theorem application."
        for k in (1, 4, 9)
    ]
    add(COMPLEX, MATH, _fourier_hard * 20)

    _code_specs = [
        "Given a list of integers, return True if the running sum"
        "ever becomes negative, otherwise False.",
        "Return the fractional part of a positive floating point number.",
        "Given a list of numbers and a threshold, return whether any"
        "two numbers differ by less than the threshold.",
        "Insert a separator value between every pair of adjacent elements in a list.",
        "Compute the average of all integers in a list and round it to the nearest integer.",
        "Check whether a string reads the same forwards and backwards after lowercasing.",
        "Count how many vowels appear in a given sentence and return the count.",
        "Write a SQL query selecting the top 10 customers by"
        "total order amount from an orders table.",
    ]
    add(
        MEDIUM,
        CODING,
        [
            f'from typing import List\n\ndef solution(values: List[int]) -> int:\n    """{spec}"""'
            for spec in _code_specs
        ]
        + _code_specs,
    )

    add(
        SIMPLE,
        GENERAL,
        [
            f"帮我把{room}{device}{action}。"
            for room in ("客厅", "卧室", "书房", "厨房")
            for device in ("空调", "灯光", "窗帘", "加湿器")
            for action in ("打开", "关掉", "调到自动模式")
        ]
        + [
            f"{verb}{obj}。"
            for verb in ("打开", "关闭", "播放", "暂停", "查询")
            for obj in ("蓝牙音箱", "客厅空气净化器", "今天的日程", "厨房定时器")
        ],
    )
    return out


# ---------------------------------------------------------------------------
# Decontamination
# ---------------------------------------------------------------------------


def _extract_prompt_text(obj: dict[str, Any]) -> str:
    for key in ("prompt", "text", "instruction", "query"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            return value
    messages = obj.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for message in messages:
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    parts.append(content)
        if parts:
            return parts[-1]
    return ""


def load_eval_prompts(eval_dir: Path) -> tuple[list[str], int]:
    """Load every eval prompt text (cases + derived corpora) for overlap checks."""
    prompts: list[str] = []
    files = [
        eval_dir / "cases.jsonl",
        eval_dir / "corpus" / "open-source-103.jsonl",
        eval_dir / "corpus" / "complex-situations-98.jsonl",
    ]
    for path in files:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            text = _extract_prompt_text(record)
            if text:
                prompts.append(_normalize_prompt(text))
    return prompts, len(prompts)


class Decontaminator:
    def __init__(self, eval_norms: list[str]) -> None:
        self.eval_norms = eval_norms
        self.exact = set(eval_norms)
        self.prefix120 = {
            e[:EVAL_PROMPT_PREFIX] for e in eval_norms if len(e) >= EVAL_PROMPT_PREFIX
        }
        self.prefix150 = {
            e[:EVAL_PROMPT_PREFIX_LONG] for e in eval_norms if len(e) >= EVAL_PROMPT_PREFIX_LONG
        }
        self.short = [e for e in eval_norms if len(e) < EVAL_PROMPT_PREFIX]
        self.dropped_overlap = 0
        self.dropped_duplicate = 0
        self.seen: set[str] = set()

    def overlaps_eval(self, norm: str) -> bool:
        if norm in self.exact:
            return True
        if len(norm) >= EVAL_PROMPT_PREFIX and norm[:EVAL_PROMPT_PREFIX] in self.prefix120:
            return True
        if (
            len(norm) >= EVAL_PROMPT_PREFIX_LONG
            and norm[:EVAL_PROMPT_PREFIX_LONG] in self.prefix150
        ):
            return True
        for short in self.short:
            if short and (short in norm or (len(norm) < 80 and norm in short)):
                return True
        return False

    def accept(self, prompt: str) -> str | None:
        norm = _normalize_prompt(prompt)
        if len(norm) < 3:
            return None
        if norm in self.seen:
            self.dropped_duplicate += 1
            return None
        if self.overlaps_eval(norm):
            self.dropped_overlap += 1
            return None
        self.seen.add(norm)
        return norm


# ---------------------------------------------------------------------------
# External preference / judge soft-label supervision
# ---------------------------------------------------------------------------

# Discretized-Gaussian width for the smooth escalation -> tier-target mapping.
_TIER_KERNEL_SIGMA = 0.35

# Capability hint markers for pairwise model names. Tier-0 markers are checked
# first so "gpt-4o-mini" stays a small model even though it mentions gpt-4.
_MODEL_TIER_ZERO = frozenset({"mini", "small", "tiny", "lite", "flash", "haiku", "nano", "instant"})
_MODEL_TIER_TWO = frozenset({"opus", "ultra", "o1", "o3", "o4", "r1", "405b"})
_MODEL_TIER_ONE = frozenset({"sonnet", "pro", "large", "medium", "70b", "72b", "v3"})
_MODEL_TOKEN_RE = re.compile(r"[^a-z0-9.]+")
_MODEL_SIZE_RE = re.compile(r"^(\d+(?:\.\d+)?)b$")


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        out = float(value)
    except TypeError, ValueError:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else value


def _normalize_distribution(
    raw: Any,
    names: tuple[str, ...],
    *,
    aliases: dict[str, tuple[str, ...]] | frozendict[str, tuple[str, ...]] | None = None,
) -> tuple[float, ...] | None:
    """Coerce a probability dict / list (or its JSON text) into a normalized tuple."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    floats: list[float] = []
    if isinstance(raw, dict):
        lowered = {str(key).strip().lower(): value for key, value in raw.items()}
        if aliases:
            expanded = dict(lowered)
            for legacy_key, targets in aliases.items():
                if legacy_key not in lowered:
                    continue
                if any(target.lower() in lowered for target in targets):
                    continue
                legacy_val = _coerce_float(lowered[legacy_key])
                if legacy_val is None:
                    return None
                share = legacy_val / len(targets)
                for target in targets:
                    expanded[target.lower()] = share
            lowered = expanded
        found = False
        for name in names:
            raw_value = lowered.get(name.lower())
            if raw_value is None:
                # Absent classes carry no mass rather than invalidating the row.
                floats.append(0.0)
                continue
            value = _coerce_float(raw_value)
            if value is None:
                return None
            floats.append(value)
            found = True
        if not found:
            return None
    elif isinstance(raw, list | tuple):
        if len(raw) != len(names):
            return None
        for value in raw:
            coerced = _coerce_float(value)
            if coerced is None:
                return None
            floats.append(coerced)
    else:
        return None
    if any(value < 0.0 for value in floats):
        return None
    total = sum(floats)
    if total <= 0.0:
        return None
    return tuple(value / total for value in floats)


def tier_distribution_from_escalation(prob: float) -> tuple[float, float, float]:
    """Map an escalation probability to a smooth (SIMPLE, MEDIUM, COMPLEX) target.

    The probability maps linearly to an expected tier level ``c = 2 * prob`` on
    the 0..2 scale; the target is a discretized Gaussian of width
    ``_TIER_KERNEL_SIGMA`` around ``c``. The smoothness keeps near-boundary
    prompts from collapsing to a hard corner and preserves the ordering between
    e.g. prob=0.4 and prob=0.6 instead of a thresholded one-hot.
    """
    center = 2.0 * _clamp01(prob)
    weights = [
        math.exp(-((level - center) ** 2) / (2.0 * _TIER_KERNEL_SIGMA**2))
        for level in range(len(TIER_NAMES))
    ]
    total = sum(weights)
    return (weights[0] / total, weights[1] / total, weights[2] / total)


def _model_capability(name: str) -> int | None:
    """Coarse capability tier (0/1/2) hinted by a model name, or None if unknown."""
    low = name.strip().lower()
    if not low:
        return None
    tokens = {token for token in _MODEL_TOKEN_RE.split(low) if token}
    if tokens & _MODEL_TIER_ZERO:
        return 0
    if tokens & _MODEL_TIER_TWO:
        return 2
    if tokens & _MODEL_TIER_ONE:
        return 1
    if low.startswith(("gpt-3.5", "gpt-35")):
        return 0
    if low.startswith("gpt-4"):
        return 1
    if low.startswith("gpt-5"):
        return 2
    for token in tokens:
        match = _MODEL_SIZE_RE.match(token)
        if match:
            params = float(match.group(1))
            return 0 if params < 10.0 else 1 if params < 40.0 else 2
    return None


def _one_hot_from_names(
    raw: Any,
    names: tuple[str, ...],
    *,
    aliases: dict[str, tuple[str, ...]] | frozendict[str, tuple[str, ...]] | None = None,
) -> tuple[float, ...] | None:
    if isinstance(raw, str):
        low = raw.strip().lower()
        for idx, name in enumerate(names):
            if low == name.lower():
                return tuple(1.0 if i == idx else 0.0 for i in range(len(names)))
        if aliases and low in aliases:
            targets = {target.lower() for target in aliases[low]}
            indices = [idx for idx, name in enumerate(names) if name.lower() in targets]
            if indices:
                share = 1.0 / len(indices)
                return tuple(share if i in indices else 0.0 for i in range(len(names)))
        return None
    value = _coerce_float(raw)
    if value is None:
        return None
    idx = int(value)
    if idx != value or not 0 <= idx < len(names):
        return None
    return tuple(1.0 if i == idx else 0.0 for i in range(len(names)))


def _pair_strong_win_prob(
    record: dict[str, Any],
    model_a: str,
    model_b: str,
    *,
    a_is_strong: bool | None = None,
) -> float | None:
    """P(higher-capability model wins) for one ``model_a`` / ``model_b`` record."""
    if a_is_strong is None:
        cap_a = _model_capability(model_a)
        cap_b = _model_capability(model_b)
        # Unknown or equal capability cannot orient the pair -> uninformative.
        if cap_a is None or cap_b is None or cap_a == cap_b:
            return None
        a_is_strong = cap_a > cap_b
    winner = record.get("winner") or record.get("outcome") or record.get("verdict")
    if isinstance(winner, str):
        low = winner.strip().lower()
        if low in {"tie", "draw", "equal"}:
            return 0.5
        if low in {"a", "model_a", "strong"}:
            return 1.0 if a_is_strong else 0.0
        if low in {"b", "model_b", "weak"}:
            return 0.0 if a_is_strong else 1.0
        if low == model_a.strip().lower():
            return 1.0 if a_is_strong else 0.0
        if low == model_b.strip().lower():
            return 0.0 if a_is_strong else 1.0
    flag = record.get("strong_wins") if a_is_strong else record.get("weak_wins")
    if isinstance(flag, bool):
        return 1.0 if flag else 0.0
    score_a = _coerce_float(record.get("score_a"))
    score_b = _coerce_float(record.get("score_b"))
    if score_a is not None and score_b is not None:
        strong_score, weak_score = (score_a, score_b) if a_is_strong else (score_b, score_a)
        if strong_score == weak_score:
            return 0.5
        if strong_score >= 0.0 and weak_score >= 0.0 and strong_score + weak_score > 0.0:
            return _clamp01(strong_score / (strong_score + weak_score))
        return 1.0 if strong_score > weak_score else 0.0
    return None


def _pairwise_strong_win_prob(record: dict[str, Any]) -> float | None:
    """Derive the strong-model win probability from pairwise outcome fields."""
    model_a = record.get("model_a")
    model_b = record.get("model_b")
    if isinstance(model_a, str) and isinstance(model_b, str):
        return _pair_strong_win_prob(record, model_a, model_b)
    winner_model = record.get("winner_model") or record.get("chosen_model")
    loser_model = record.get("loser_model") or record.get("rejected_model")
    if isinstance(winner_model, str) and isinstance(loser_model, str):
        cap_winner = _model_capability(winner_model)
        cap_loser = _model_capability(loser_model)
        if cap_winner is None or cap_loser is None or cap_winner == cap_loser:
            return None
        return 1.0 if cap_winner > cap_loser else 0.0
    strong_model = record.get("strong_model")
    weak_model = record.get("weak_model")
    if isinstance(strong_model, str) and isinstance(weak_model, str):
        return _pair_strong_win_prob(record, strong_model, weak_model, a_is_strong=True)
    return None


def _tier_probs_abstained(raw: Any) -> bool:
    """True when an explicit ``ambiguous`` probability dominates a judge choice map."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return False
    if not isinstance(raw, dict):
        return False
    lowered = {str(key).strip().lower(): _coerce_float(val) for key, val in raw.items()}
    ambig = lowered.get("ambiguous")
    if ambig is None:
        return False
    tier_masses = [lowered.get(name.lower()) or 0.0 for name in TIER_NAMES]
    return ambig >= 0.5 or (ambig > 0.0 and ambig >= max(tier_masses))


def normalize_soft_label(record: dict[str, Any]) -> SoftLabel | None:
    """Normalize an external preference / judge-v4–v6 record into soft targets.

    Accepted shapes (JSONL or CSV rows):

    * ``{prompt, strong_win_prob}`` — explicit probability.
    * ``{prompt, tier, tier_probs, task_type, task_probs, escalation_prob}`` —
      flat judge soft labels; hard ``tier`` / ``task_type`` fields degrade to
      one-hot distributions, probabilities become distributions.
    * ``{prompt, judge: {tier, probabilities, task_type, task_type_probabilities,
      escalation_probability}}`` — nested ``judge_shadow`` rows exported by
      ``GET /api/routing/export/dataset?format=judge_shadow``.
    * ``{prompt|text|instruction, winner_model|chosen_model,
      loser_model|rejected_model}`` and ``{prompt, model_a, model_b, winner,
      score_a, score_b}`` — pairwise outcomes oriented by capability hints.
    """
    prompt = _extract_prompt_text(record)
    if not prompt.strip():
        return None
    nested_judge = record.get("judge") if isinstance(record.get("judge"), dict) else None
    raw_tier_probs = (
        record.get("tier_probs")
        or record.get("tier_distribution")
        or (
            nested_judge.get("probabilities")
            or nested_judge.get("tier_probs")
            or nested_judge.get("tier_distribution")
            if nested_judge is not None
            else None
        )
    )
    tier_probs: tuple[float, ...] | None = None
    if not _tier_probs_abstained(raw_tier_probs):
        tier_probs = _normalize_distribution(raw_tier_probs, TIER_NAMES)
    if tier_probs is None:
        raw_tier = record.get("tier")
        if raw_tier is None and nested_judge is not None:
            raw_tier = nested_judge.get("tier")
        tier_probs = _one_hot_from_names(raw_tier, TIER_NAMES)

    raw_task_probs = (
        record.get("task_probs")
        or record.get("task_distribution")
        or (
            nested_judge.get("task_type_probabilities")
            or nested_judge.get("task_probs")
            or nested_judge.get("task_distribution")
            if nested_judge is not None
            else None
        )
    )
    task_probs = _normalize_distribution(
        raw_task_probs, TASK_TYPES, aliases=LEGACY_TASK_TYPE_ALIASES
    )
    if task_probs is None:
        raw_task = record.get("task_type") or record.get("task") or record.get("domain")
        if raw_task is None and nested_judge is not None:
            raw_task = nested_judge.get("task_type") or nested_judge.get("task")
        task_probs = _one_hot_from_names(raw_task, TASK_TYPES, aliases=LEGACY_TASK_TYPE_ALIASES)

    escalation: float | None = None
    for source_dict in (record, nested_judge) if nested_judge is not None else (record,):
        for key in (
            "escalation_prob",
            "escalation_probability",
            "strong_win_prob",
            "strong_win_probability",
        ):
            value = _coerce_float(source_dict.get(key))
            if value is not None:
                escalation = _clamp01(value)
                break
        if escalation is not None:
            break
    if escalation is None:
        escalation = _pairwise_strong_win_prob(record)
    tier_probs_explicit = tier_probs is not None
    if tier_probs is None and escalation is not None:
        tier_probs = tier_distribution_from_escalation(escalation)
    if escalation is None and tier_probs is not None:
        # Escalation mass is P(COMPLEX) plus half of MEDIUM.
        escalation = _clamp01(tier_probs[2] + 0.5 * tier_probs[1])
    if tier_probs is None and task_probs is None and escalation is None:
        return None
    return SoftLabel(
        prompt=prompt,
        tier_probs=tier_probs,
        task_probs=task_probs,
        escalation_prob=escalation,
        tier_probs_explicit=tier_probs_explicit,
    )


def _read_tabular_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _average_distributions(
    values: Sequence[tuple[float, ...] | None],
    width: int,
) -> tuple[float, ...] | None:
    kept = [value for value in values if value is not None]
    if not kept:
        return None
    sums = [sum(value[idx] for value in kept) for idx in range(width)]
    total = sum(sums)
    if total <= 0.0:
        return None
    return tuple(entry / total for entry in sums)


def load_soft_examples(
    paths: Sequence[Path],
    decontam: Decontaminator,
    *,
    source: str,
    weight: float,
) -> list[SoftExample]:
    """Load external records, average per prompt and decontaminate.

    Overlapping prompts are dropped by the same eval-corpus prefix filter the
    heuristic sources go through, and a prompt already accepted by an earlier
    source is deduplicated rather than double-weighted.
    """
    grouped: dict[str, list[SoftLabel]] = defaultdict(list)
    for path in paths:
        if not path.exists():
            print(f"  [{source}] missing path: {path}")
            continue
        for record in _read_tabular_records(path):
            label = normalize_soft_label(record)
            if label is None:
                continue
            grouped[_normalize_prompt(label.prompt)].append(label)
    examples: list[SoftExample] = []
    for labels in grouped.values():
        prompt = labels[0].prompt
        if decontam.accept(prompt) is None:
            continue
        explicit_tiers = [label.tier_probs for label in labels if label.tier_probs_explicit]
        tier_probs = _average_distributions(explicit_tiers, len(TIER_NAMES))
        task_probs = _average_distributions([label.task_probs for label in labels], len(TASK_TYPES))
        escalations = [
            label.escalation_prob for label in labels if label.escalation_prob is not None
        ]
        escalation = sum(escalations) / len(escalations) if escalations else None
        if tier_probs is None and escalation is not None:
            # Records that only carried an outcome derive tiers from the averaged
            # probability, so the tier and escalation targets stay consistent.
            tier_probs = tier_distribution_from_escalation(escalation)
        elif tier_probs is None:
            tier_probs = _average_distributions(
                [label.tier_probs for label in labels], len(TIER_NAMES)
            )
        if escalation is None and tier_probs is not None:
            escalation = _clamp01(tier_probs[2] + 0.5 * tier_probs[1])
        examples.append(
            SoftExample(
                prompt=_truncate(prompt, 4000),
                tier_probs=tier_probs,
                task_probs=task_probs,
                escalation_prob=escalation,
                source=source,
                weight=weight,
            )
        )
    return examples


# ---------------------------------------------------------------------------
# Local flywheel labels (optional)
# ---------------------------------------------------------------------------


def load_flywheel_examples(directory: Path, decontam: Decontaminator) -> list[Example]:
    if not directory.exists():
        return []
    examples: list[Example] = []
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            tier_name = record.get("authored_tier") or record.get("verdict_tier")
            if tier_name not in TIER_NAMES:
                continue
            messages = record.get("messages") or []
            prompt = _extract_prompt_text({"messages": messages})
            if not prompt:
                continue
            if decontam.accept(prompt) is None:
                continue
            tier = TIER_NAMES.index(tier_name)
            _, task = _label_text(prompt, "")
            examples.append(Example(_truncate(prompt, 4000), tier, task, "flywheel"))
    return examples


# ---------------------------------------------------------------------------
# Model loading / vocabulary / features
# ---------------------------------------------------------------------------


def _find_local_model_dir(model_name: str, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.exists() else None
    slug = "models--" + model_name.replace("/", "--")
    cache = Path("~/.cache/huggingface/hub").expanduser() / slug / "snapshots"
    if cache.exists():
        snapshots = sorted(p for p in cache.iterdir() if p.is_dir())
        if snapshots:
            return snapshots[-1]
    return None


def load_static_model(model_name: str, model_dir: Path | None) -> tuple[Any, Any, Path]:
    from model2vec import StaticModel

    local_dir = _find_local_model_dir(model_name, model_dir)
    if local_dir is not None:
        model = StaticModel.from_pretrained(str(local_dir), force_download=False)
    else:
        model = StaticModel.from_pretrained(model_name, force_download=False)
    resolved_dir = local_dir if local_dir is not None else Path(model.base_model_name or model_name)
    return model, model.embedding, resolved_dir


def _unigram_scores(model_dir: Path) -> list[tuple[str, float]]:
    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        return []
    payload = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocab = payload.get("model", {}).get("vocab", [])
    pieces: list[tuple[str, float]] = []
    for item in vocab:
        if isinstance(item, list) and len(item) == 2 and isinstance(item[0], str):
            pieces.append((item[0], float(item[1])))
    pieces.sort(key=lambda pair: pair[1], reverse=True)
    return pieces


def _is_lookup_key(piece: str) -> bool:
    if len(piece) == 1 and _is_cjk_char(piece):
        return True
    core = piece[1:] if piece.startswith("\u2581") else piece
    return bool(core) and bool(_WORD_KEY_RE.fullmatch(core))


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (0x2E80 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF) or (0xAC00 <= cp <= 0xD7AF)


def _select_vocab(
    prompts: list[str],
    model_vocab: dict[str, int],
    unigram_pieces: list[tuple[str, float]],
    max_vocab: int,
) -> tuple[list[str], dict[str, list[str]], dict[str, int]]:
    """Pick lookup keys used by prompts first, then top unigram-compatible pieces."""
    key_counts: Counter[str] = Counter()
    unit_occurrences = 0
    model_covered_occurrences = 0
    # Same segmentation the online signal uses, so selection can only pick keys
    # that tokenize() actually emits for the training prompts.
    view = VocabView(model_vocab)
    for prompt in prompts:
        unit_occurrences += len(extract_lexical_units(prompt[:MAX_CHARS]))
        keys = lookup_keys(prompt, view, max_chars=MAX_CHARS)
        model_covered_occurrences += len(keys)
        key_counts.update(keys)

    selected: list[str] = []
    selected_set: set[str] = set()
    for key, _count in key_counts.most_common(max_vocab):
        if key not in selected_set:
            selected_set.add(key)
            selected.append(key)

    if len(selected) < max_vocab:
        for piece, _score in unigram_pieces:
            if len(selected) >= max_vocab:
                break
            if piece in selected_set or piece not in model_vocab:
                continue
            if not _is_lookup_key(piece):
                continue
            selected_set.add(piece)
            selected.append(piece)

    # Stable order: by descending training frequency then name, deterministic.
    rank = {key: idx for idx, key in enumerate(selected)}
    stats = {
        "unit_occurrences": unit_occurrences,
        "model_covered_units": model_covered_occurrences,
        "referenced_keys": len(key_counts),
        "selected_from_referenced": min(len(key_counts), len(selected)),
    }
    ordered = sorted(selected, key=lambda key: (rank[key],))
    return ordered, {}, stats


def _resolve_keys(text: str, view: VocabView) -> list[str]:
    return lookup_keys(text, view, max_chars=MAX_CHARS)


def build_feature_matrix(
    examples: Sequence[Example | SoftExample],
    vocab_set: set[str],
    vocab_ids: dict[str, int],
    embedding: Any,
    np: Any,
) -> tuple[Any, list[int], dict[str, float]]:
    """Return (X, kept_indices, coverage). X is online-identical mean pooling."""
    view = VocabView(vocab_set)
    kept_indices: list[int] = []
    flat_ids: list[int] = []
    lengths: list[int] = []
    total_units = 0
    matched_units = 0
    for idx, example in enumerate(examples):
        keys = _resolve_keys(example.prompt, view)
        if not keys:
            continue
        total_units += len(extract_lexical_units(example.prompt[:MAX_CHARS]))
        matched_units += len(keys)
        ids = [vocab_ids[key] for key in keys]
        kept_indices.append(idx)
        flat_ids.extend(ids)
        lengths.append(len(ids))

    flat = np.asarray(flat_ids, dtype=np.int64)
    counts = np.asarray(lengths, dtype=np.float64)
    starts = (
        np.concatenate(([0], np.cumsum(lengths)[:-1]))
        if lengths
        else np.asarray([], dtype=np.int64)
    )
    emb = np.asarray(embedding, dtype=np.float32)
    sums = np.add.reduceat(emb[flat].astype(np.float64), starts, axis=0)
    x_matrix = sums / counts[:, None]
    coverage = {
        "examples": len(examples),
        "kept_examples": len(kept_indices),
        "units_in_tokens": total_units,
        "matched_tokens": matched_units,
        # Subword/CJK-bigram expansion can emit more keys than lexical units.
        "matched_unit_rate": min(1.0, matched_units / total_units) if total_units else 0.0,
        "mean_tokens_per_example": float(np.mean(counts)) if len(counts) else 0.0,
    }
    return x_matrix, kept_indices, coverage


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _tier_metrics(preds: Any, truth: Any, npy: Any) -> dict[str, Any]:
    labels = [0, 1, 2]
    confusion = npy.zeros((3, 3), dtype=int)
    for p, t in zip(preds, truth, strict=True):
        confusion[int(t), int(p)] += 1
    total = int(confusion.sum())
    accuracy = float(npy.trace(confusion) / total) if total else 0.0
    recalls: dict[str, float] = {}
    for idx, name in enumerate(TIER_NAMES):
        row = int(confusion[idx].sum())
        recalls[name] = float(confusion[idx, idx] / row) if row else 0.0
    return {
        "accuracy": accuracy,
        "recall": recalls,
        "confusion": confusion.tolist(),
        "labels": labels,
    }


def _task_metrics(preds: Any, truth: Any, npy: Any) -> dict[str, Any]:
    confusion = npy.zeros((len(TASK_TYPES), len(TASK_TYPES)), dtype=int)
    for p, t in zip(preds, truth, strict=True):
        confusion[int(t), int(p)] += 1
    total = int(confusion.sum())
    accuracy = float(npy.trace(confusion) / total) if total else 0.0
    recalls: dict[str, float] = {}
    for idx, name in enumerate(TASK_TYPES):
        row = int(confusion[idx].sum())
        recalls[name] = float(confusion[idx, idx] / row) if row else 0.0
    return {
        "accuracy": accuracy,
        "recall": recalls,
        "confusion": confusion.tolist(),
    }


def _fit_heads(
    X: Any,
    y_tier: Any,
    y_task: Any,
    y_esc_mask: Any,
    y_esc: Any,
    c_value: float,
) -> tuple[Any, Any]:
    from sklearn.linear_model import LogisticRegression

    tier_model = LogisticRegression(
        C=c_value, class_weight="balanced", max_iter=1000, solver="lbfgs"
    )
    tier_model.fit(X, y_tier)
    task_model = LogisticRegression(
        C=c_value, class_weight="balanced", max_iter=1000, solver="lbfgs"
    )
    task_model.fit(X, y_task)
    esc_model = LogisticRegression(
        C=c_value, class_weight="balanced", max_iter=1000, solver="lbfgs"
    )
    esc_model.fit(X[y_esc_mask], y_esc)
    return (tier_model, task_model, esc_model), (y_tier, y_task, y_esc)


def _predict_heads(models: tuple[Any, Any, Any], X: Any, npy: Any) -> dict[str, Any]:
    tier_model, task_model, esc_model = models
    tier_logits = tier_model.decision_function(X)
    task_logits = task_model.decision_function(X)
    if tier_logits.ndim == 1:
        tier_logits = npy.stack([-tier_logits, tier_logits], axis=1)
    if task_logits.ndim == 1:
        task_logits = npy.stack([-task_logits, task_logits], axis=1)
    esc_logits = esc_model.decision_function(X).reshape(-1)
    return {
        "tier_pred": tier_logits.argmax(axis=1),
        "task_pred": task_logits.argmax(axis=1),
        "esc_pred": (esc_logits >= 0.0).astype(int),
        "tier_logits": tier_logits,
        "task_logits": task_logits,
        "esc_logits": esc_logits,
    }


def _stack_weights(
    models: tuple[Any, Any, Any],
    npy: Any,
) -> tuple[Any, Any]:
    tier_model, task_model, esc_model = models
    tier_coef = tier_model.coef_
    tier_intercept = tier_model.intercept_
    if tier_coef.shape[0] == 1:  # binary fallback for degenerate tier labels
        tier_coef = npy.vstack([-tier_coef, tier_coef])
        tier_intercept = npy.concatenate([-tier_intercept, tier_intercept])
    task_coef = task_model.coef_
    task_intercept = task_model.intercept_
    if task_coef.shape[0] == 2:
        # Binary model only yields two columns; expand to 6 with zero logits for absent classes.
        task_coef = npy.vstack([-task_coef, task_coef])
        task_intercept = npy.concatenate([-task_intercept, task_intercept])
    esc_coef = esc_model.coef_.reshape(1, -1)
    esc_intercept = esc_model.intercept_.reshape(1)
    weights = npy.vstack([tier_coef, esc_coef, task_coef])
    weights = weights.astype(npy.float64)
    bias = npy.concatenate([tier_intercept, esc_intercept, task_intercept]).astype(npy.float64)
    if weights.shape[0] != N_LOGITS:
        raise ValueError(f"Expected {N_LOGITS} logits, got {weights.shape[0]}")
    return weights, bias


# ---------------------------------------------------------------------------
# Soft-label (pairwise / judge v4/v5) distillation
# ---------------------------------------------------------------------------

# Adam hyperparameters for the offline linear softmax / sigmoid heads.
_SOFT_ADAM_STEPS = 700
_SOFT_ADAM_LR = 0.05
_SOFT_ADAM_BETA1 = 0.9
_SOFT_ADAM_BETA2 = 0.999
_SOFT_ADAM_EPS = 1e-8


@dataclass(slots=True)
class SoftSupervision:
    """Weighted probability targets for the tier, task and escalation heads."""

    tier_targets: Any
    tier_weights: Any
    task_targets: Any
    task_weights: Any
    esc_targets: Any
    esc_weights: Any


def _argmax_or_zero(values: tuple[float, ...] | None) -> int:
    if not values:
        return 0
    return max(range(len(values)), key=values.__getitem__)


def _build_soft_supervision(
    kept: Sequence[Example | SoftExample],
    heuristic_weight: float,
    npy: Any,
) -> SoftSupervision:
    """Combine hard heuristic labels and external soft targets with sample weights."""
    n = len(kept)
    n_tiers = len(TIER_NAMES)
    n_tasks = len(TASK_TYPES)
    tier_targets = npy.zeros((n, n_tiers), dtype=npy.float64)
    tier_weights = npy.zeros(n, dtype=npy.float64)
    task_targets = npy.full((n, n_tasks), 1.0 / n_tasks, dtype=npy.float64)
    task_weights = npy.zeros(n, dtype=npy.float64)
    esc_targets = npy.full(n, 0.5, dtype=npy.float64)
    esc_weights = npy.zeros(n, dtype=npy.float64)
    for idx, example in enumerate(kept):
        if isinstance(example, SoftExample):
            if example.tier_probs is not None:
                tier_targets[idx] = example.tier_probs
                tier_weights[idx] = example.weight
            if example.task_probs is not None:
                task_targets[idx] = example.task_probs
                task_weights[idx] = example.weight
            if example.escalation_prob is not None:
                esc_targets[idx] = example.escalation_prob
                esc_weights[idx] = example.weight
            continue
        tier_targets[idx, example.tier] = 1.0
        tier_weights[idx] = heuristic_weight
        task_targets[idx] = 0.0
        task_targets[idx, example.task] = 1.0
        task_weights[idx] = heuristic_weight
        if example.tier in (SIMPLE, COMPLEX):
            esc_targets[idx] = 1.0 if example.tier == COMPLEX else 0.0
            esc_weights[idx] = heuristic_weight
    return SoftSupervision(
        tier_targets=tier_targets,
        tier_weights=tier_weights,
        task_targets=task_targets,
        task_weights=task_weights,
        esc_targets=esc_targets,
        esc_weights=esc_weights,
    )


def _slice_supervision(supervision: SoftSupervision, index: Any, npy: Any) -> SoftSupervision:
    idx = npy.asarray(index, dtype=npy.int64)
    return SoftSupervision(
        tier_targets=supervision.tier_targets[idx],
        tier_weights=supervision.tier_weights[idx],
        task_targets=supervision.task_targets[idx],
        task_weights=supervision.task_weights[idx],
        esc_targets=supervision.esc_targets[idx],
        esc_weights=supervision.esc_weights[idx],
    )


def _adam_linear_fit(
    X: Any,
    targets: Any,
    weights: Any,
    l2: float,
    npy: Any,
    *,
    softmax_loss: bool,
) -> tuple[Any, Any]:
    """L2-regularized soft-target linear head fitted with Adam (offline, numpy).

    ``softmax_loss`` fits a multiclass softmax cross-entropy head against
    probability rows; otherwise a one-dimensional sigmoid head is fitted with
    binary cross-entropy. Sample weights scale each row's gradient; rows with
    weight 0 are ignored. Supports fractional targets, which a hard-label
    logistic regression cannot.
    """
    total = float(weights.sum())
    n_features = X.shape[1]
    if softmax_loss:
        n_classes = targets.shape[1]
        W = npy.zeros((n_classes, n_features), dtype=npy.float64)
        b = npy.zeros(n_classes, dtype=npy.float64)
    else:
        W = npy.zeros(n_features, dtype=npy.float64)
        b = npy.zeros((1,), dtype=npy.float64)
    if total <= 0.0:
        return W, b
    wn = weights / total
    mW = npy.zeros_like(W)
    vW = npy.zeros_like(W)
    mb = npy.zeros_like(b)
    vb = npy.zeros_like(b)
    for step in range(1, _SOFT_ADAM_STEPS + 1):
        if softmax_loss:
            logits = X @ W.T + b
            logits = logits - logits.max(axis=1, keepdims=True)
            probs = npy.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            diff = (probs - targets) * wn[:, None]
            grad_w = diff.T @ X + l2 * W
            grad_b = diff.sum(axis=0)
        else:
            logits = npy.clip(X @ W + b[0], -50.0, 50.0)
            probs = 1.0 / (1.0 + npy.exp(-logits))
            diff = (probs - targets) * wn
            grad_w = X.T @ diff + l2 * W
            grad_b = npy.asarray([diff.sum()])
        mW = _SOFT_ADAM_BETA1 * mW + (1.0 - _SOFT_ADAM_BETA1) * grad_w
        vW = _SOFT_ADAM_BETA2 * vW + (1.0 - _SOFT_ADAM_BETA2) * grad_w * grad_w
        mb = _SOFT_ADAM_BETA1 * mb + (1.0 - _SOFT_ADAM_BETA1) * grad_b
        vb = _SOFT_ADAM_BETA2 * vb + (1.0 - _SOFT_ADAM_BETA2) * grad_b * grad_b
        bias_correction1 = 1.0 - _SOFT_ADAM_BETA1**step
        bias_correction2 = 1.0 - _SOFT_ADAM_BETA2**step
        W -= (
            _SOFT_ADAM_LR
            * (mW / bias_correction1)
            / (npy.sqrt(vW / bias_correction2) + _SOFT_ADAM_EPS)
        )
        b -= (
            _SOFT_ADAM_LR
            * (mb / bias_correction1)
            / (npy.sqrt(vb / bias_correction2) + _SOFT_ADAM_EPS)
        )
    return W, b


def _fit_soft_heads(
    X: Any,
    supervision: SoftSupervision,
    l2: float,
    npy: Any,
) -> tuple[Any, Any, Any]:
    tier = _adam_linear_fit(
        X, supervision.tier_targets, supervision.tier_weights, l2, npy, softmax_loss=True
    )
    task = _adam_linear_fit(
        X, supervision.task_targets, supervision.task_weights, l2, npy, softmax_loss=True
    )
    esc = _adam_linear_fit(
        X,
        supervision.esc_targets,
        supervision.esc_weights,
        l2,
        npy,
        softmax_loss=False,
    )
    return tier, task, esc


def _stack_soft_weights(
    heads: tuple[Any, Any, Any],
    npy: Any,
) -> tuple[Any, Any]:
    (tier_W, tier_b), (task_W, task_b), (esc_W, esc_b) = heads
    weights = npy.vstack([tier_W, esc_W.reshape(1, -1), task_W]).astype(npy.float64)
    bias = npy.concatenate([tier_b, esc_b.reshape(1), task_b]).astype(npy.float64)
    if weights.shape[0] != N_LOGITS:
        raise ValueError(f"Expected {N_LOGITS} logits, got {weights.shape[0]}")
    return weights, bias


def _predict_soft_heads(weights: Any, bias: Any, X: Any, npy: Any) -> dict[str, Any]:
    logits = X @ weights.T + bias
    tier_logits = logits[:, :N_TIER_LOGITS]
    task_logits = logits[:, TASK_OFFSET:]
    esc_logits = logits[:, ESC_LOGIT_IDX]
    return {
        "tier_pred": tier_logits.argmax(axis=1),
        "task_pred": task_logits.argmax(axis=1),
        "esc_pred": (esc_logits >= 0.0).astype(int),
        "tier_logits": tier_logits,
        "task_logits": task_logits,
        "esc_logits": esc_logits,
    }


def _mean_kl(targets: Any, probs: Any, mask: Any, npy: Any) -> float | None:
    if not bool(mask.any()):
        return None
    clipped_t = npy.clip(targets[mask], 1e-12, 1.0)
    clipped_p = npy.clip(probs[mask], 1e-12, 1.0)
    return float(npy.mean(npy.sum(clipped_t * npy.log(clipped_t / clipped_p), axis=1)))


def _supervision_metrics(
    pred: dict[str, Any],
    supervision: SoftSupervision,
    npy: Any,
    positions: Any = None,
) -> dict[str, Any]:
    """Accuracy and soft-target calibration of predictions against targets."""

    def _take(values: Any) -> Any:
        return values if positions is None else values[positions]

    tier_targets = _take(supervision.tier_targets)
    tier_weights = _take(supervision.tier_weights)
    task_targets = _take(supervision.task_targets)
    task_weights = _take(supervision.task_weights)
    esc_targets = _take(supervision.esc_targets)
    esc_weights = _take(supervision.esc_weights)
    tier_pred = _take(pred["tier_pred"])
    task_pred = _take(pred["task_pred"])
    esc_prob = 1.0 / (1.0 + npy.exp(-npy.clip(_take(pred["esc_logits"]), -50.0, 50.0)))
    esc_pred = (esc_prob >= 0.5).astype(int)
    tier_mask = tier_weights > 0.0
    task_mask = task_weights > 0.0
    esc_mask = esc_weights > 0.0
    tier_logits = _take(pred["tier_logits"])
    task_logits = _take(pred["task_logits"])
    tier_probs = npy.exp(tier_logits - tier_logits.max(axis=1, keepdims=True))
    tier_probs /= tier_probs.sum(axis=1, keepdims=True)
    task_probs = npy.exp(task_logits - task_logits.max(axis=1, keepdims=True))
    task_probs /= task_probs.sum(axis=1, keepdims=True)
    return {
        "n": int(len(tier_pred)),
        "tier_accuracy": (
            float(npy.mean(tier_pred[tier_mask] == tier_targets.argmax(axis=1)[tier_mask]))
            if bool(tier_mask.any())
            else None
        ),
        "task_accuracy": (
            float(npy.mean(task_pred[task_mask] == task_targets.argmax(axis=1)[task_mask]))
            if bool(task_mask.any())
            else None
        ),
        "esc_accuracy": (
            float(npy.mean(esc_pred[esc_mask] == (esc_targets[esc_mask] >= 0.5).astype(int)))
            if bool(esc_mask.any())
            else None
        ),
        "tier_kl": _mean_kl(tier_targets, tier_probs, tier_mask, npy),
        "task_kl": _mean_kl(task_targets, task_probs, task_mask, npy),
        "escalation_mae": (
            float(npy.mean(npy.abs(esc_prob[esc_mask] - esc_targets[esc_mask])))
            if bool(esc_mask.any())
            else None
        ),
    }


def _composite_score(metrics: dict[str, Any]) -> float:
    values = [
        metrics[key]
        for key in ("tier_accuracy", "task_accuracy", "esc_accuracy")
        if metrics[key] is not None
    ]
    return sum(values) / len(values) if values else 0.0


# ---------------------------------------------------------------------------
# Latency / eval reporting
# ---------------------------------------------------------------------------


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def benchmark_latency(signal: LocalSemanticSignal, prompts: list[str]) -> dict[str, Any]:
    short = [p for p in prompts if len(p) <= 160][:250]
    medium = [p for p in prompts if 160 < len(p) <= 1200][:120]
    long_seed = [p for p in prompts if 120 < len(p) <= 2200][:40]
    long_prompts = []
    for prompt in long_seed:
        repeats = max(1, 8000 // max(1, len(prompt)))
        long_prompts.append((prompt * repeats)[:8000])
    while len(long_prompts) < 40:
        base = prompts[len(long_prompts) % max(1, len(prompts))] if prompts else "test prompt"
        long_prompts.append((base * (8000 // max(1, len(base)) + 1))[:8000])
    for prompt in prompts[:10]:
        signal.predict(prompt)
    results: dict[str, Any] = {}
    for label, batch in (("short", short), ("medium", medium), ("long8k", long_prompts)):
        if not batch:
            continue
        times_ms: list[float] = []
        for text in batch:
            start = time.perf_counter()
            signal.predict(text)
            times_ms.append((time.perf_counter() - start) * 1000.0)
        results[label] = {
            "n": len(times_ms),
            "avg_chars": sum(len(t) for t in batch) / len(batch),
            "p50_ms": round(_percentile(times_ms, 50), 4),
            "p95_ms": round(_percentile(times_ms, 95), 4),
            "max_ms": round(max(times_ms), 4),
        }
    return results


def evaluate_external_eval(signal: LocalSemanticSignal, eval_dir: Path) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    for name, path in (
        ("cases", eval_dir / "cases.jsonl"),
        ("open_source_103", eval_dir / "corpus" / "open-source-103.jsonl"),
        ("complex_situations_98", eval_dir / "corpus" / "complex-situations-98.jsonl"),
    ):
        if not path.exists():
            continue
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue
        total = 0
        correct = 0
        by_expected: dict[str, list[int]] = {tier: [0, 0] for tier in TIER_NAMES}
        misses: list[dict[str, Any]] = []
        for record in records:
            expected = record.get("expected_tier")
            if expected not in TIER_NAMES:
                continue
            prompt = _extract_prompt_text(record)
            if not prompt:
                continue
            prediction = signal.predict(prompt)
            if prediction is None:
                continue
            total += 1
            hit = int(prediction.tier.value == expected)
            correct += hit
            by_expected[expected][0] += hit
            by_expected[expected][1] += 1
            if not hit and len(misses) < 20:
                misses.append(
                    {
                        "id": record.get("id"),
                        "expected": expected,
                        "predicted": prediction.tier.value,
                        "confidence": round(prediction.confidence, 3),
                    }
                )
        outputs[name] = {
            "n": total,
            "accuracy": correct / total if total else 0.0,
            "by_expected": {
                tier: (round(hits / count, 4) if count else None)
                for tier, (hits, count) in by_expected.items()
            },
            "counts": {tier: count for tier, (_hits, count) in by_expected.items()},
            "sample_misses": misses[:8],
        }
    return outputs


# ---------------------------------------------------------------------------
# Distillation pipeline
# ---------------------------------------------------------------------------


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--out", type=Path, default=ASSET_OUT)
    parser.add_argument("--report", type=Path, default=REPORT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--model", default="minishlab/potion-multilingual-128M")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--max-vocab", type=int, default=42000)
    parser.add_argument("--pages-scale", type=float, default=1.0)
    parser.add_argument("--synthetic-scale", type=float, default=1.0)
    parser.add_argument("--no-network", action="store_true")
    parser.add_argument("--skip-external-eval", action="store_true")
    parser.add_argument(
        "--pairwise-data",
        type=Path,
        action="append",
        default=None,
        help="JSONL/CSV pairwise preference file (repeatable); prompts are decontaminated",
    )
    parser.add_argument(
        "--pairwise-weight",
        type=float,
        default=0.5,
        help="Sample weight of pairwise-preference rows against heuristic labels",
    )
    parser.add_argument(
        "--judge-soft-labels",
        type=Path,
        action="append",
        default=None,
        help="JSONL/CSV judge v4/v5 soft-label file (repeatable); prompts are decontaminated",
    )
    parser.add_argument(
        "--judge-soft-weight",
        type=float,
        default=0.5,
        help="Sample weight of judge soft-label rows against heuristic labels",
    )
    parser.add_argument(
        "--heuristic-weight",
        type=float,
        default=1.0,
        help="Sample weight of heuristic regex/synthetic rows in soft-label training",
    )
    args = parser.parse_args(argv)

    import numpy as np
    from sklearn.model_selection import train_test_split

    rng = random.Random(args.seed)
    started = time.time()

    print("[1/8] loading eval decontamination set")
    eval_norms, eval_count = load_eval_prompts(EVAL_DIR)
    decontam = Decontaminator(eval_norms)
    print(f"  eval prompts loaded: {eval_count}")

    print("[2/8] collecting public datasets (cached)")
    source_stats: dict[str, dict[str, Any]] = {}
    raw_examples: list[Example] = []
    for source in DATASET_SOURCES:
        rows = fetch_source(
            source,
            args.cache_dir,
            pages_scale=args.pages_scale,
            no_network=args.no_network,
        )
        stats = source_stats.setdefault(
            source["name"],
            {
                "dataset": source["dataset"],
                "config": source["config"],
                "split": source["split"],
                "fetched": 0,
                "labeled": 0,
                "used": 0,
                "tier_counts": Counter(),
                "task_counts": Counter(),
            },
        )
        stats["fetched"] += len(rows)
        for row in rows:
            example = _label_source_row(source["name"], row)
            if example is None:
                continue
            stats["labeled"] += 1
            raw_examples.append(example)
        print(f"  {source['name']}: fetched={len(rows)} labeled={stats['labeled']}")

    print("[3/8] generating synthetic balanced prompts")
    synthetic = _make_synthetic(rng, args.synthetic_scale)
    raw_examples.extend(synthetic)
    print(f"  synthetic: {len(synthetic)}")

    flywheel_examples = load_flywheel_examples(FLYWHEEL_DIR, decontam)
    print(f"  flywheel local labels: {len(flywheel_examples)}")

    # External preference / judge soft labels claim their prompts before the
    # heuristic loop below, so a duplicate heuristic row is dropped in favor of
    # the richer fractional label instead of double-counting the prompt.
    pairwise_examples = load_soft_examples(
        args.pairwise_data or [], decontam, source="pairwise", weight=args.pairwise_weight
    )
    judge_examples = load_soft_examples(
        args.judge_soft_labels or [],
        decontam,
        source="judge_soft",
        weight=args.judge_soft_weight,
    )
    soft_examples: list[SoftExample] = [*pairwise_examples, *judge_examples]
    if soft_examples:
        print(
            f"  external soft labels: pairwise={len(pairwise_examples)} "
            f"judge_soft={len(judge_examples)}"
        )

    print("[4/8] decontaminating and deduplicating")
    examples: list[Example] = []
    dropped_source: Counter[str] = Counter()
    for example in raw_examples:
        if decontam.accept(example.prompt) is None:
            dropped_source[example.source] += 1
            continue
        examples.append(example)
    examples.extend(flywheel_examples)
    all_examples: list[Example | SoftExample] = [*examples, *soft_examples]
    for example in all_examples:
        stats = source_stats.setdefault(
            example.source,
            {
                "dataset": "local",
                "config": "",
                "split": "",
                "fetched": 0,
                "labeled": 0,
                "used": 0,
                "tier_counts": Counter(),
                "task_counts": Counter(),
            },
        )
        stats["used"] += 1
        if isinstance(example, Example):
            stats["tier_counts"][TIER_NAMES[example.tier]] += 1
            stats["task_counts"][TASK_TYPES[example.task]] += 1
    print(
        f"  kept={len(all_examples)} dropped_overlap={decontam.dropped_overlap} "
        f"dropped_duplicate={decontam.dropped_duplicate}"
    )

    print("[5/8] loading Model2Vec model and selecting vocabulary")
    model, embedding, resolved_dir = load_static_model(args.model, args.model_dir)
    model_vocab: dict[str, int] = dict(model.tokenizer.get_vocab())
    embedding = np.asarray(embedding, dtype=np.float32)
    print(f"  embedding={embedding.shape} vocab={len(model_vocab)} dir={resolved_dir}")

    all_prompts = [ex.prompt for ex in all_examples]
    unigram_pieces = _unigram_scores(resolved_dir)
    vocab, _, vocab_stats = _select_vocab(all_prompts, model_vocab, unigram_pieces, args.max_vocab)
    vocab_set = set(vocab)
    vocab_ids = {key: model_vocab[key] for key in vocab}
    vocab_view = VocabView(vocab_set)
    print(f"  selected vocab={len(vocab)} referenced_keys={vocab_stats['referenced_keys']}")

    X, kept_indices, coverage = build_feature_matrix(
        all_examples, vocab_set, vocab_ids, embedding, np
    )
    kept_examples = [all_examples[i] for i in kept_indices]
    hard_mask = np.asarray([isinstance(ex, Example) for ex in kept_examples], dtype=bool)
    y_tier = np.asarray(
        [ex.tier if isinstance(ex, Example) else -1 for ex in kept_examples], dtype=np.int64
    )
    y_task = np.asarray(
        [ex.task if isinstance(ex, Example) else -1 for ex in kept_examples], dtype=np.int64
    )
    esc_mask = hard_mask & np.isin(y_tier, [SIMPLE, COMPLEX])
    y_esc = (y_tier[esc_mask] == COMPLEX).astype(np.int64)
    print(
        f"  features={X.shape} kept={len(kept_examples)} "
        f"coverage={coverage['matched_unit_rate']:.3f}"
    )

    print("[6/8] training tier / escalation / task heads")
    labels_combined = np.asarray(
        [
            (ex.tier * len(TASK_TYPES) + ex.task)
            if isinstance(ex, Example)
            else (_argmax_or_zero(ex.tier_probs) * len(TASK_TYPES) + _argmax_or_zero(ex.task_probs))
            for ex in kept_examples
        ],
        dtype=np.int64,
    )
    indices = np.arange(len(kept_examples))
    try:
        train_idx, holdout_idx = train_test_split(
            indices,
            test_size=0.15,
            random_state=args.seed,
            stratify=labels_combined,
        )
    except ValueError:
        train_idx, holdout_idx = train_test_split(indices, test_size=0.15, random_state=args.seed)
    try:
        fit_idx, tune_idx = train_test_split(
            train_idx,
            test_size=0.12,
            random_state=args.seed + 1,
            stratify=labels_combined[train_idx],
        )
    except ValueError:
        fit_idx, tune_idx = train_test_split(train_idx, test_size=0.12, random_state=args.seed + 1)

    def _subset(index: Any) -> tuple[Any, Any, Any, Any, Any]:
        tier = y_tier[index]
        task = y_task[index]
        mask = np.isin(tier, [SIMPLE, COMPLEX])
        esc = (tier[mask] == COMPLEX).astype(np.int64)
        return X[index], tier, task, mask, esc

    X_fit, tier_fit, task_fit, mask_fit, esc_fit = _subset(fit_idx)
    X_tune, tier_tune, task_tune, mask_tune, esc_tune = _subset(tune_idx)
    X_hold, _, _, _, _ = _subset(holdout_idx)

    use_soft = bool(soft_examples)
    supervision = _build_soft_supervision(kept_examples, args.heuristic_weight, np)
    c_grid: list[float] = []
    l2_grid: list[float] = []
    best_c: float | None = None
    best_l2: float | None = None
    tune_scores: dict[str, float] = {}
    refit_idx = np.concatenate([fit_idx, tune_idx])
    X_refit, tier_refit, task_refit, mask_refit, esc_refit = _subset(refit_idx)

    if not use_soft:
        # Default path: hard heuristic labels, sklearn logistic regression.
        c_grid = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
        best_c = 1.0
        best_score = -1.0
        for c_value in c_grid:
            models_c, _ = _fit_heads(X_fit, tier_fit, task_fit, mask_fit, esc_fit, c_value)
            pred_c = _predict_heads(models_c, X_tune, np)
            tier_acc = float(np.mean(pred_c["tier_pred"] == tier_tune))
            task_acc = float(np.mean(pred_c["task_pred"] == task_tune))
            esc_pred_tune = pred_c["esc_pred"][mask_tune]
            esc_acc = float(np.mean(esc_pred_tune == esc_tune)) if len(esc_tune) else 1.0
            score = (tier_acc + task_acc + esc_acc) / 3.0
            tune_scores[str(c_value)] = round(score, 4)
            print(f"  C={c_value}: tune tier={tier_acc:.4f} task={task_acc:.4f} esc={esc_acc:.4f}")
            # Prefer stronger L2 regularization whenever the tune scores tie within noise.
            if best_score < 0.0 or score > best_score + 0.003:
                best_score = score
                best_c = c_value

        # Refit on fit+tune (holdout stays untouched for reporting).
        final_models, _ = _fit_heads(
            X_refit, tier_refit, task_refit, mask_refit, esc_refit, best_c or 1.0
        )
        hold_pred = _predict_heads(final_models, X_hold, np)
        W, bias = _stack_weights(final_models, np)
    else:
        # Mixed path: hard heuristic targets plus fractional pairwise/judge targets,
        # fitted with numpy Adam (softmax cross-entropy + sigmoid BCE, L2).
        # Because gradients are normalized by total weight, l2 = 1e-4..3e-5 matches
        # sklearn C = 0.3..1.0 on ~35k rows.
        l2_grid = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
        sup_fit = _slice_supervision(supervision, fit_idx, np)
        sup_tune = _slice_supervision(supervision, tune_idx, np)
        best_l2 = 0.01
        best_score = -1.0
        for l2 in l2_grid:
            heads = _fit_soft_heads(X_fit, sup_fit, l2, np)
            w_cand, b_cand = _stack_soft_weights(heads, np)
            pred_c = _predict_soft_heads(w_cand, b_cand, X_tune, np)
            metrics_c = _supervision_metrics(pred_c, sup_tune, np)
            score = _composite_score(metrics_c)
            tune_scores[str(l2)] = round(score, 4)
            print(
                f"  l2={l2}: tune tier={metrics_c['tier_accuracy']} "
                f"task={metrics_c['task_accuracy']} esc={metrics_c['esc_accuracy']}"
            )
            if best_score < 0.0 or score > best_score + 0.003:
                best_score = score
                best_l2 = l2

        sup_refit = _slice_supervision(supervision, refit_idx, np)
        heads = _fit_soft_heads(X_refit, sup_refit, best_l2 or 0.01, np)
        W, bias = _stack_soft_weights(heads, np)
        hold_pred = _predict_soft_heads(W, bias, X_hold, np)

    # Hard-label holdout metrics cover the heuristic rows only; external rows are
    # reported separately because they carry distributions, not labels.
    hard_positions = np.flatnonzero(hard_mask[holdout_idx])
    tier_metrics: dict[str, Any]
    task_metrics: dict[str, Any]
    if hard_positions.size:
        tier_hold_hard = y_tier[holdout_idx][hard_positions]
        task_hold_hard = y_task[holdout_idx][hard_positions]
        tier_metrics = _tier_metrics(hold_pred["tier_pred"][hard_positions], tier_hold_hard, np)
        task_metrics = _task_metrics(hold_pred["task_pred"][hard_positions], task_hold_hard, np)
        esc_mask_hold = np.isin(tier_hold_hard, [SIMPLE, COMPLEX])
        esc_accuracy = (
            float(
                np.mean(
                    hold_pred["esc_pred"][hard_positions][esc_mask_hold]
                    == (tier_hold_hard[esc_mask_hold] == COMPLEX).astype(int)
                )
            )
            if bool(esc_mask_hold.any())
            else None
        )
    else:
        tier_metrics = {"accuracy": 0.0, "recall": {}, "confusion": [], "labels": [0, 1, 2]}
        task_metrics = {"accuracy": 0.0, "recall": {}, "confusion": []}
        esc_mask_hold = np.asarray([], dtype=bool)
        esc_accuracy = None

    holdout_report = {
        "n": int(len(holdout_idx)),
        "n_hard_labeled": int(hard_positions.size),
        "n_soft_external": int(len(holdout_idx) - hard_positions.size),
        "tier": tier_metrics,
        "task": task_metrics,
        "escalation_on_simple_complex": {
            "n": int(esc_mask_hold.sum()),
            "accuracy": esc_accuracy,
        },
        "composite": round(
            (
                tier_metrics["accuracy"]
                + task_metrics["accuracy"]
                + (esc_accuracy or tier_metrics["accuracy"])
            )
            / 3.0,
            4,
        ),
    }
    if use_soft:
        soft_positions = np.flatnonzero(~hard_mask[holdout_idx])
        holdout_report["external_sources"] = _supervision_metrics(
            hold_pred,
            _slice_supervision(supervision, holdout_idx, np),
            np,
            soft_positions,
        )

    print("[7/8] folding linear head and packing int16 asset")
    ids = np.asarray([vocab_ids[key] for key in vocab], dtype=np.int64)
    token_embeddings = embedding[ids].astype(np.float64)
    folded_rows = token_embeddings @ W.T  # (vocab, 10), no bias folded into rows
    rows_list = folded_rows.tolist()
    bias_list = [float(v) for v in bias.tolist()]
    asset_bytes = pack_folded_asset(vocab, rows_list, bias_list)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(asset_bytes)
    signal = LocalSemanticSignal.from_bytes(asset_bytes)
    print(f"  asset={args.out} bytes={len(asset_bytes)} vocab={len(vocab)}")

    print("[8/8] verifying parity, latency and external eval")
    # Quantization parity: online predict vs exact float forward pass.
    max_abs_diff = 0.0
    parity_checked = 0
    for idx in holdout_idx[:250]:
        example = kept_examples[int(idx)]
        keys = _resolve_keys(example.prompt, vocab_view)
        if not keys:
            continue
        x_mean = X[int(idx)]
        logits_ref = W @ x_mean + bias
        tier_probs_ref = np.exp(logits_ref[:3] - logits_ref[:3].max())
        tier_probs_ref /= tier_probs_ref.sum()
        task_logits = logits_ref[TASK_OFFSET:]
        task_probs_ref = np.exp(task_logits - task_logits.max())
        task_probs_ref /= task_probs_ref.sum()
        esc_ref = 1.0 / (1.0 + float(np.exp(-logits_ref[3])))
        prediction = signal.predict(example.prompt)
        if prediction is None:
            continue
        parity_checked += 1
        diffs = [
            abs(prediction.tier_probs[TIER_NAMES[i]] - float(tier_probs_ref[i])) for i in range(3)
        ]
        diffs.extend(
            abs(prediction.task_probs[TASK_TYPES[i]] - float(task_probs_ref[i]))
            for i in range(len(TASK_TYPES))
        )
        diffs.append(abs(prediction.escalation_prob - esc_ref))
        max_abs_diff = max(max_abs_diff, max(diffs))

    latency = benchmark_latency(signal, [ex.prompt for ex in kept_examples])
    external_eval: dict[str, Any] = {}
    if not args.skip_external_eval:
        external_eval = evaluate_external_eval(signal, EVAL_DIR)

    # Convert Counter objects and summarize source breakdown.
    source_breakdown: dict[str, Any] = {}
    for name, stats in source_stats.items():
        source_breakdown[name] = {
            "dataset": stats["dataset"],
            "config": stats["config"],
            "split": stats["split"],
            "fetched": stats["fetched"],
            "labeled": stats["labeled"],
            "used": stats["used"],
            "dropped": dropped_source.get(name, 0),
            "tier_counts": dict(sorted(stats["tier_counts"].items())),
            "task_counts": dict(sorted(stats["task_counts"].items())),
        }

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": round(time.time() - started, 2),
        "seed": args.seed,
        "model": args.model,
        "model_dir": str(resolved_dir),
        "asset_path": str(args.out),
        "asset_bytes": len(asset_bytes),
        "vocab_size": len(vocab),
        "max_vocab": args.max_vocab,
        "feature_coverage": coverage,
        "vocab_stats": vocab_stats,
        "decontamination": {
            "eval_prompt_count": eval_count,
            "prefix_chars": [EVAL_PROMPT_PREFIX, EVAL_PROMPT_PREFIX_LONG],
            "dropped_overlap": decontam.dropped_overlap,
            "dropped_duplicate": decontam.dropped_duplicate,
            "kept": len(all_examples),
            "excluded_eval_sources": [
                "google/simpleqa-verified",
                "openai/gsm8k:test",
                "openai/openai_humaneval:test",
                "google/boolq:train",
                "stanfordnlp/coqa:train",
                "NousResearch/hermes-function-calling-v1",
                "openai/mrcr",
                "hotpotqa/hotpot_qa:distractor/validation",
                "nmayorga7/multichallenge",
                "zai-org/LongBench-v2",
                "HuggingFaceH4/MATH-500",
                "AI-MO/aimo-validation-aime",
            ],
            "training_sources": [
                {
                    "dataset": source["dataset"],
                    "config": source["config"],
                    "split": source["split"],
                }
                for source in DATASET_SOURCES
            ],
        },
        "sources": source_breakdown,
        "training_class_counts": {
            "tier": dict(Counter(TIER_NAMES[int(v)] for v in y_tier[hard_mask])),
            "task": dict(Counter(TASK_TYPES[int(v)] for v in y_task[hard_mask])),
            "external_soft_rows": int((~hard_mask).sum()),
            "escalation_simple_complex": {
                "negative_simple": int((y_esc == 0).sum()),
                "positive_complex": int((y_esc == 1).sum()),
            },
            "splits": {
                "fit": int(len(fit_idx)),
                "tune": int(len(tune_idx)),
                "holdout": int(len(holdout_idx)),
            },
        },
        "training": {
            "mode": "soft" if use_soft else "logistic",
            "c_grid": c_grid,
            "l2_grid": l2_grid,
            "tune_composite_scores": tune_scores,
            "best_c": best_c,
            "best_l2": best_l2,
            "sample_weights": {
                "heuristic": args.heuristic_weight,
                "pairwise": args.pairwise_weight,
                "judge_soft": args.judge_soft_weight,
            },
            "external_inputs": {
                "pairwise_data": [str(path) for path in args.pairwise_data or []],
                "judge_soft_labels": [str(path) for path in args.judge_soft_labels or []],
                "pairwise_kept": len(pairwise_examples),
                "judge_soft_kept": len(judge_examples),
            },
        },
        "holdout": holdout_report,
        "quantization_parity": {
            "n_checked": parity_checked,
            "max_abs_prob_diff": max_abs_diff,
        },
        "latency_ms": latency,
        "external_eval": external_eval,
    }
    _write_report(args.report, report)
    print(f"\nreport: {args.report}")
    print(f"asset:  {args.out} ({len(asset_bytes) / 1024:.1f} KB, {len(vocab)} tokens)")
    print(
        "holdout: "
        f"tier={tier_metrics['accuracy']:.3f} task={task_metrics['accuracy']:.3f} "
        f"esc={esc_accuracy if esc_accuracy is not None else 'n/a'}"
    )
    print(f"parity: max_abs_prob_diff={max_abs_diff:.6f} (n={parity_checked})")
    for label, stats in latency.items():
        print(
            f"latency[{label}]: p50={stats['p50_ms']:.3f}ms p95={stats['p95_ms']:.3f}ms "
            f"chars={stats['avg_chars']:.0f}"
        )
    for name, stats in external_eval.items():
        print(f"external eval [{name}]: acc={stats['accuracy']:.3f} n={stats['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
