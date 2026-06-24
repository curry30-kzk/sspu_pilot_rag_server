import logging
import os
import pickle
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import faiss
import numpy as np
from sqlalchemy import or_

from config import Config
from embedding_client import get_embeddings
from models import (
    AdjustPolicy,
    AdjustmentRequirement,
    AdmissionPolicy,
    CommonQuestion,
    EquivalentEducationExam,
    HmtAdmissionPolicy,
    SecondExamAdmission,
)

_INDEX = None
_IDMAP = None

logger = logging.getLogger("rag_miss")
logger.setLevel(logging.INFO)
os.makedirs("logs", exist_ok=True)
log_file_path = os.path.join("logs", "rag_miss.log")
if not any(
    isinstance(h, logging.FileHandler)
    and getattr(h, "baseFilename", "") == os.path.abspath(log_file_path)
    for h in logger.handlers
):
    fh = logging.FileHandler(log_file_path, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

STOPWORDS = {
    "请问", "一下", "应该", "怎么", "如何", "是否", "可以", "有关", "关于", "这个", "这个问题",
    "吗", "呢", "呀", "啊", "我", "想", "知道", "咨询", "一下子", "一下呢", "一下吗", "一下啊",
    "研究生", "硕士", "学校", "招生", "政策", "规定", "内容", "情况", "什么", "多少", "哪些",
    "一下下", "一下哦", "麻烦", "老师", "同学", "请教", "告诉", "帮忙", "问下", "想问", "想了解",
}

DOMAIN_PHRASES = [
    "党组织关系", "党员组织关系", "组织关系", "档案", "户口", "录取通知书", "复试", "复试科目", "复试安排",
    "调剂", "调剂要求", "调剂政策", "报名", "报名条件", "报考条件", "考试科目", "同等学力",
    "学制", "学费", "奖学金", "住宿", "住宿费", "定向就业", "非定向", "少数民族骨干", "推免",
    "招生计划", "录取分数线", "初试", "复查", "政审", "体检", "加试", "非全日制", "全日制",
    "通知书", "联系方式", "联系电话", "咨询电话", "咨询邮箱", "邮寄地址", "报到", "转入", "转接", "转递", "转档",
    "研究方向", "调剂名额", "调剂人数", "名额", "方向", "专业", "报录比", "港澳台", "加分政策",
]

TERM_GROUPS = [
    ["党组织关系", "党员组织关系", "组织关系"],
    ["团组织关系", "团员组织关系", "团组织"],
    ["录取通知书", "通知书", "录取通知"],
    ["报考条件", "报名条件", "招生条件"],
    ["报名", "报考", "报考流程"],
    ["复试", "复试安排", "复试科目", "复试内容"],
    ["调剂", "调剂要求", "调剂政策", "调剂办法"],
    ["档案", "人事档案", "学籍档案", "调档", "转档"],
    ["住宿", "宿舍", "住宿费"],
    ["联系方式", "联系电话", "咨询电话", "咨询方式", "邮箱", "咨询邮箱"],
    ["研究方向", "方向"],
    ["调剂名额", "调剂人数", "名额", "人数", "计划数"],
    ["同等学力", "同等学力加试", "加试"],
    ["港澳台", "港澳台考生", "港澳台研究生"],
    ["学费", "收费标准", "学费标准"],
    ["学制", "培养年限", "学习年限"],
    ["非定向", "非定向就业"],
    ["定向", "定向就业"],
    ["推免", "推荐免试"],
]

ENTITY_RULES = [
    {
        "query_terms": ["党组织", "党员", "党支部", "党组织关系", "党员组织关系"],
        "positive_terms": ["党组织", "党员", "党支部", "党组织关系", "党员组织关系"],
        "negative_terms": ["团组织", "团员", "团支部", "团组织关系"],
        "positive_bonus": 0.16,
        "negative_penalty": -0.32,
    },
    {
        "query_terms": ["团组织", "团员", "团支部", "团组织关系"],
        "positive_terms": ["团组织", "团员", "团支部", "团组织关系"],
        "negative_terms": ["党组织", "党员", "党支部", "党组织关系", "党员组织关系"],
        "positive_bonus": 0.16,
        "negative_penalty": -0.32,
    },
    {
        "query_terms": ["非全日制"],
        "positive_terms": ["非全日制"],
        "negative_terms": ["全日制"],
        "positive_bonus": 0.12,
        "negative_penalty": -0.18,
    },
    {
        "query_terms": ["全日制"],
        "positive_terms": ["全日制"],
        "negative_terms": ["非全日制"],
        "positive_bonus": 0.10,
        "negative_penalty": -0.18,
    },
    {
        "query_terms": ["定向就业", "定向"],
        "positive_terms": ["定向就业", "定向"],
        "negative_terms": ["非定向"],
        "positive_bonus": 0.10,
        "negative_penalty": -0.16,
    },
    {
        "query_terms": ["非定向"],
        "positive_terms": ["非定向"],
        "negative_terms": ["定向就业", "定向"],
        "positive_bonus": 0.10,
        "negative_penalty": -0.16,
    },
]

SECTION_ALIASES = {
    "summary": ["概览", "摘要", "简介"],
    "college_contacts": ["联系方式", "联系电话", "咨询电话", "咨询方式", "邮箱", "咨询邮箱", "联系人"],
    "recruit_major": ["专业", "招生专业", "专业代码", "报考专业"],
    "adjustment_requirements": ["调剂要求", "调剂条件", "调剂政策", "调剂办法", "要求", "条件"],
    "first_exam_requirements": ["初试要求", "初试科目", "考试科目", "初试成绩", "一志愿科目"],
    "additions": ["补充说明", "备注", "其他要求", "附加说明"],
    "research_direction": ["研究方向", "方向"],
    "adjustment_quota": ["调剂名额", "调剂人数", "名额", "人数", "计划数"],
    "question": ["问题", "问法", "FAQ", "常见问题"],
    "answer": ["答案", "说明", "解答"],
    "classification": ["分类", "类别"],
    "content": ["内容", "正文", "通知", "政策"],
}

INTENT_RULES = [
    {
        "name": "adjustment",
        "trigger_terms": ["调剂", "调剂要求", "调剂政策", "调剂名额", "调剂人数", "研究方向", "初试要求"],
        "tables": ["adjustment_requirement", "adjust_policy", "common_question"],
        "sections": [
            "adjustment_requirements", "first_exam_requirements", "research_direction",
            "adjustment_quota", "college_contacts", "recruit_major", "additions",
        ],
    },
    {
        "name": "second_exam",
        "trigger_terms": ["复试", "复试安排", "复试科目", "复试内容", "复试时间"],
        "tables": ["second_exam_admission", "common_question", "admission_policy"],
        "sections": ["content", "question", "answer"],
    },
    {
        "name": "equivalent",
        "trigger_terms": ["同等学力", "加试", "同等学力加试"],
        "tables": ["equivalent_education_exam", "common_question", "admission_policy"],
        "sections": ["content", "question", "answer"],
    },
    {
        "name": "hmt",
        "trigger_terms": ["港澳台", "港澳台考生", "港澳台研究生"],
        "tables": ["hmt_admission_policy", "common_question"],
        "sections": ["content", "question", "answer"],
    },
    {
        "name": "faq_admin",
        "trigger_terms": [
            "档案", "调档", "通知书", "录取通知书", "住宿", "宿舍", "党组织关系", "团组织关系",
            "体检", "政审", "报到", "户口", "学费", "奖学金", "学制", "联系方式",
        ],
        "tables": ["common_question", "admission_policy", "adjust_policy"],
        "sections": ["question", "answer", "classification", "content"],
    },
]

TABLE_MODEL_MAP = {
    "adjust_policy": AdjustPolicy,
    "admission_policy": AdmissionPolicy,
    "equivalent_education_exam": EquivalentEducationExam,
    "hmt_admission_policy": HmtAdmissionPolicy,
    "second_exam_admission": SecondExamAdmission,
}

ADJUSTMENT_FIELD_MAP = {
    "summary": None,
    "college_contacts": "college_contacts",
    "recruit_major": "recruit_major",
    "adjustment_requirements": "adjustment_requirements",
    "first_exam_requirements": "first_exam_requirements",
    "additions": "additions",
    "research_direction": "research_direction",
    "adjustment_quota": "adjustment_quota",
}


def _load_index() -> bool:
    global _INDEX, _IDMAP
    if _INDEX is not None and _IDMAP is not None:
        return True
    if not os.path.exists(Config.FAISS_INDEX_PATH) or not os.path.exists(Config.FAISS_IDMAP_PATH):
        print("[retriever] FAISS files not found. Run init_faiss.py first.")
        return False
    try:
        _INDEX = faiss.read_index(Config.FAISS_INDEX_PATH)
        with open(Config.FAISS_IDMAP_PATH, "rb") as f:
            _IDMAP = pickle.load(f)
        print(f"[retriever] Loaded FAISS index ({len(_IDMAP)} items).")
        return True
    except Exception as exc:
        print("[retriever] load index failed:", exc)
        _INDEX, _IDMAP = None, None
        return False


def _normalize_query(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"[\t\r\n]+", " ", text)
    text = re.sub(r"[，。！？；：,.!?;:\-_/\\()（）\[\]【】'\"“”‘’]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _compact_text(text: str) -> str:
    return re.sub(r"\s+", "", _normalize_query(text))


def _contains_any(text: str, terms: Sequence[str]) -> bool:
    base = text or ""
    return any(term and term in base for term in terms)


def _extract_college_name(query: str) -> Optional[str]:
    query = query or ""
    patterns = [
        r"([\u4e00-\u9fa5]{2,24}(?:学院|学部|研究院))",
        r"([\u4e00-\u9fa5]{2,24}(?:专业学位类别|工程中心))",
    ]
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return match.group(1)
    return None


def _expand_term_groups(query: str) -> List[str]:
    terms: List[str] = []
    source = query or ""
    for group in TERM_GROUPS:
        if any(alias in source for alias in group):
            for alias in group:
                if alias not in terms:
                    terms.append(alias)
    return terms


def extract_keywords(query: str) -> List[str]:
    q = _normalize_query(query)
    if not q:
        return []

    keywords: List[str] = []
    compact_q = _compact_text(q)
    if compact_q:
        keywords.append(compact_q)

    college_name = _extract_college_name(query)
    if college_name and college_name not in keywords:
        keywords.append(college_name)

    for phrase in DOMAIN_PHRASES:
        if phrase in query and phrase not in keywords:
            keywords.append(phrase)

    for alias in _expand_term_groups(query):
        if alias not in keywords:
            keywords.append(alias)

    tokens = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fa5]{2,}", q)
    for token in tokens:
        token = token.strip()
        if not token or token in STOPWORDS or len(token) <= 1:
            continue
        if token not in keywords:
            keywords.append(token)

    # 针对中文问句保留几个较长短语，但不再做全量 ngram，避免噪声太大。
    phrases = re.split(r"\s+", q)
    for phrase in phrases:
        compact = _compact_text(phrase)
        if 2 <= len(compact) <= 16 and compact not in STOPWORDS and compact not in keywords:
            keywords.append(compact)

    return keywords[: max(getattr(Config, "MAX_KEYWORDS", 14), 8)]


def analyze_query(query: str) -> Dict[str, object]:
    normalized = _normalize_query(query)
    keywords = extract_keywords(query)
    rewrites = [normalized] if normalized else []

    if getattr(Config, "ENABLE_QUERY_REWRITE", True):
        for term in _expand_term_groups(query):
            candidate = _normalize_query(query.replace(normalized, normalized))
            if candidate and candidate not in rewrites:
                rewrites.append(candidate)
            if term and term not in rewrites:
                rewrites.append(term)
        for kw in keywords:
            if kw and kw not in rewrites:
                rewrites.append(kw)

    max_rewrites = max(getattr(Config, "MAX_REWRITE_QUERIES", 8), 4)
    rewrites = rewrites[:max_rewrites]

    intents: List[str] = []
    preferred_tables: List[str] = []
    preferred_sections: List[str] = []
    for rule in INTENT_RULES:
        if _contains_any(normalized, rule["trigger_terms"]):
            intents.append(rule["name"])
            for tname in rule["tables"]:
                if tname not in preferred_tables:
                    preferred_tables.append(tname)
            for section in rule["sections"]:
                if section not in preferred_sections:
                    preferred_sections.append(section)

    for section, aliases in SECTION_ALIASES.items():
        if _contains_any(normalized, aliases) and section not in preferred_sections:
            preferred_sections.append(section)

    # 默认给全库兜底，但保持有主次。
    for tname in [
        "common_question",
        "adjustment_requirement",
        "admission_policy",
        "second_exam_admission",
        "equivalent_education_exam",
        "hmt_admission_policy",
        "adjust_policy",
    ]:
        if tname not in preferred_tables:
            preferred_tables.append(tname)

    return {
        "normalized": normalized,
        "compact": _compact_text(normalized),
        "college_name": _extract_college_name(query),
        "keywords": keywords,
        "rewrites": rewrites,
        "intents": intents,
        "preferred_tables": preferred_tables,
        "preferred_sections": preferred_sections,
    }


def rewrite_query(query: str) -> List[str]:
    return analyze_query(query)["rewrites"]


def _safe_norm(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors
    denom = np.linalg.norm(vectors, axis=1, keepdims=True)
    denom = np.where(denom == 0, 1e-12, denom)
    return vectors / denom


def _build_adjustment_section_text(item: AdjustmentRequirement, section: str) -> str:
    lines = []
    if item.college_name:
        lines.append(f"学院：{item.college_name}")
    if item.title:
        lines.append(f"标题：{item.title}")
    if item.recruit_major:
        lines.append(f"招生专业：{item.recruit_major}")

    field_name = ADJUSTMENT_FIELD_MAP.get(section)
    if section == "summary":
        if item.research_direction:
            lines.append(f"研究方向：{item.research_direction}")
        if item.adjustment_requirements:
            lines.append(f"调剂要求：{item.adjustment_requirements}")
        if item.college_contacts:
            lines.append(f"学院联系方式：{item.college_contacts}")
        if item.adjustment_quota:
            lines.append(f"调剂名额：{item.adjustment_quota}")
        return "\n".join(lines)

    value = getattr(item, field_name, "") if field_name else ""
    if value:
        label = {
            "college_contacts": "学院联系方式",
            "recruit_major": "招生专业",
            "adjustment_requirements": "调剂要求",
            "first_exam_requirements": "初试要求",
            "additions": "补充说明",
            "research_direction": "研究方向",
            "adjustment_quota": "调剂名额",
        }.get(section, section)
        lines.append(f"{label}：{value}")
    return "\n".join(lines)


def _metadata_to_hit(meta, score: float) -> Optional[dict]:
    """同时兼容旧 tuple idmap 和新 dict idmap。"""
    try:
        if isinstance(meta, dict):
            return {
                "source": "vector",
                "table": meta.get("table", ""),
                "id": int(meta.get("row_id") or meta.get("id") or 0),
                "title": meta.get("title", "") or "",
                "snippet": (meta.get("snippet") or "")[: getattr(Config, "MAX_SNIPPET_CHARS", 500)],
                "url": meta.get("url", "") or "",
                "college_name": meta.get("college_name") or "",
                "section": meta.get("section") or "",
                "major_name": meta.get("major_name") or "",
                "score": float(score),
            }

        table_name, row_id, college_name = meta
        if table_name == "adjustment_requirement":
            item = AdjustmentRequirement.query.get(row_id)
            if not item:
                return None
            title = item.title or item.college_name or ""
            snippet = (_build_adjustment_section_text(item, "summary") or "")[: getattr(Config, "MAX_SNIPPET_CHARS", 500)]
            url = item.url or ""
            section = "summary"
        elif table_name == "common_question":
            item = CommonQuestion.query.get(row_id)
            if not item:
                return None
            title = f"[常见问题] {item.question}" if item.question else ""
            snippet = (item.answer or "")[: getattr(Config, "MAX_SNIPPET_CHARS", 500)]
            url = ""
            section = "answer"
        else:
            cls = TABLE_MODEL_MAP.get(table_name)
            if not cls:
                return None
            item = cls.query.get(row_id)
            if not item:
                return None
            title = getattr(item, "title", "") or ""
            snippet = (
                item.to_plain_text()
                if hasattr(item, "to_plain_text")
                else getattr(item, "content", "") or ""
            )[: getattr(Config, "MAX_SNIPPET_CHARS", 500)]
            url = getattr(item, "url", "") or ""
            section = "content"

        return {
            "source": "vector",
            "table": table_name,
            "id": int(row_id),
            "title": title,
            "snippet": snippet,
            "url": url,
            "college_name": college_name or "",
            "section": section,
            "score": float(score),
        }
    except Exception:
        return None


def semantic_search(
    query: str,
    top_k: Optional[int] = None,
    query_analysis: Optional[Dict[str, object]] = None,
) -> List[dict]:
    if top_k is None:
        top_k = getattr(Config, "VECTOR_CANDIDATES", 16)
    if not _load_index():
        return []

    analysis = query_analysis or analyze_query(query)
    search_top_k = max(top_k, getattr(Config, "VECTOR_CANDIDATES", 16))
    qvec = get_embeddings([query])
    qvec = _safe_norm(np.ascontiguousarray(qvec))
    distances, indices = _INDEX.search(qvec, search_top_k)

    hits: List[dict] = []
    for score, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(_IDMAP):
            continue
        meta = _IDMAP[int(idx)]
        hit = _metadata_to_hit(meta, float(score))
        if not hit:
            continue
        if (
            analysis.get("college_name")
            and hit.get("table") == "adjustment_requirement"
            and hit.get("college_name")
            and analysis["college_name"] not in hit.get("college_name", "")
        ):
            continue
        hits.append(hit)
    return hits


def _keyword_overlap_score(text: str, keywords: Sequence[str]) -> int:
    base = text or ""
    return sum(1 for kw in keywords if kw and kw in base)


def _entity_alignment_bonus(query: str, text: str) -> float:
    q = query or ""
    t = text or ""
    bonus = 0.0

    for rule in ENTITY_RULES:
        if any(term in q for term in rule["query_terms"]):
            if any(term in t for term in rule["positive_terms"]):
                bonus += rule["positive_bonus"]
            if any(term in t for term in rule["negative_terms"]):
                bonus += rule["negative_penalty"]
    return bonus


def _table_route_bonus(table: str, analysis: Dict[str, object]) -> float:
    preferred_tables = analysis.get("preferred_tables") or []
    if not preferred_tables or table not in preferred_tables:
        return 0.0
    rank = preferred_tables.index(table)
    if rank == 0:
        return 0.14
    if rank == 1:
        return 0.10
    if rank <= 3:
        return 0.06
    return 0.02


def _section_route_bonus(section: str, analysis: Dict[str, object]) -> float:
    preferred_sections = analysis.get("preferred_sections") or []
    if not section or section not in preferred_sections:
        return 0.0
    rank = preferred_sections.index(section)
    if rank == 0:
        return 0.18
    if rank == 1:
        return 0.14
    return 0.08


def _college_match_bonus(hit: dict, analysis: Dict[str, object]) -> float:
    query_college = analysis.get("college_name") or ""
    hit_college = hit.get("college_name") or ""
    if not query_college:
        return 0.0
    if hit_college and query_college in hit_college:
        return 0.18
    if hit.get("table") == "adjustment_requirement" and hit_college:
        return -0.12
    return 0.0


def _lexical_relevance_bonus(query: str, title: str, snippet: str, keywords: Sequence[str]) -> float:
    bonus = 0.0
    title = title or ""
    snippet = snippet or ""
    text = f"{title}\n{snippet}"

    compact_query = _compact_text(query)
    compact_text = _compact_text(text)
    title_compact = _compact_text(title)

    if compact_query and compact_query in title_compact:
        bonus += 0.14
    elif compact_query and compact_query in compact_text:
        bonus += 0.10

    title_overlap = _keyword_overlap_score(title, keywords)
    body_overlap = _keyword_overlap_score(snippet, keywords)
    bonus += min(title_overlap * 0.04 + body_overlap * 0.02, 0.18)

    phrase_hits = 0
    for phrase in DOMAIN_PHRASES:
        if phrase in query and phrase in text:
            phrase_hits += 1
    bonus += min(phrase_hits * 0.03, 0.09)
    return bonus


def _score_adjustment(query: str, hit: dict, analysis: Dict[str, object]) -> float:
    title = hit.get("title", "") or ""
    snippet = hit.get("snippet", "") or ""
    keywords = analysis.get("keywords") or []
    bonus = 0.0
    bonus += _entity_alignment_bonus(query, f"{title}\n{snippet}")
    bonus += _lexical_relevance_bonus(query, title, snippet, keywords)
    bonus += _table_route_bonus(hit.get("table") or "", analysis)
    bonus += _section_route_bonus(hit.get("section") or "", analysis)
    bonus += _college_match_bonus(hit, analysis)

    # 新索引中的 section 字段对调剂表非常有帮助。
    if hit.get("table") == "adjustment_requirement" and hit.get("section"):
        section = hit["section"]
        aliases = SECTION_ALIASES.get(section, [])
        if _contains_any(query, aliases):
            bonus += 0.10

    return bonus


def _best_window(text: str, keywords: Sequence[str], max_chars: int = 280) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    positions = []
    for kw in keywords:
        if not kw:
            continue
        idx = text.find(kw)
        if idx >= 0:
            positions.append(idx)
    if not positions:
        return text[:max_chars]
    center = min(positions)
    start = max(0, center - max_chars // 4)
    end = min(len(text), start + max_chars)
    if end - start < max_chars:
        start = max(0, end - max_chars)
    snippet = text[start:end]
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."
    return snippet


def _pick_adjustment_section(row: AdjustmentRequirement, analysis: Dict[str, object]) -> Tuple[str, str, float]:
    preferred_sections = analysis.get("preferred_sections") or []
    keywords = analysis.get("keywords") or []
    best_section = "summary"
    best_text = _build_adjustment_section_text(row, "summary")
    best_score = max(_keyword_overlap_score(best_text, keywords), 1)

    for section, field_name in ADJUSTMENT_FIELD_MAP.items():
        if section == "summary" or not field_name:
            continue
        value = getattr(row, field_name, "") or ""
        if not value:
            continue
        field_text = _build_adjustment_section_text(row, section)
        score = _keyword_overlap_score(field_text, keywords)
        if section in preferred_sections:
            score += 3
        aliases = SECTION_ALIASES.get(section, [])
        if _contains_any(analysis.get("normalized") or "", aliases):
            score += 2
        if score > best_score:
            best_section, best_text, best_score = section, field_text, score

    return best_section, _best_window(best_text, keywords, max_chars=getattr(Config, "MAX_SNIPPET_CHARS", 500)), float(best_score)


def _make_adjustment_sql_hits(rows: Iterable[AdjustmentRequirement], limit: int, analysis: Dict[str, object]) -> List[dict]:
    hits: List[dict] = []
    keywords = analysis.get("keywords") or []
    query = analysis.get("normalized") or ""
    for row in rows:
        section, snippet, field_score = _pick_adjustment_section(row, analysis)
        title = row.title or row.college_name or ""
        score = 0.26
        score += min(field_score * 0.045, 0.28)
        score += _table_route_bonus("adjustment_requirement", analysis)
        score += _section_route_bonus(section, analysis)

        if analysis.get("college_name") and row.college_name and analysis["college_name"] in row.college_name:
            score += 0.20
        if query and _compact_text(query) in _compact_text(snippet):
            score += 0.10
        if row.recruit_major and _keyword_overlap_score(row.recruit_major, keywords) >= 1:
            score += 0.05

        score += _entity_alignment_bonus(query, f"{title}\n{snippet}")
        hits.append({
            "source": "sql",
            "table": "adjustment_requirement",
            "id": int(row.id),
            "title": title,
            "snippet": snippet,
            "url": row.url or "",
            "college_name": row.college_name or "",
            "section": section,
            "score": round(min(score, 0.92), 4),
            "is_exact": bool(field_score >= 3),
        })

    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits[:limit]


def _search_adjustment_requirement(limit: int, analysis: Dict[str, object]) -> List[dict]:
    keywords = analysis.get("keywords") or []
    like_terms = [f"%{kw}%" for kw in keywords[:12] if kw]
    conditions = []
    for kw in like_terms:
        conditions.extend([
            AdjustmentRequirement.title.ilike(kw),
            AdjustmentRequirement.college_name.ilike(kw),
            AdjustmentRequirement.recruit_major.ilike(kw),
            AdjustmentRequirement.adjustment_requirements.ilike(kw),
            AdjustmentRequirement.first_exam_requirements.ilike(kw),
            AdjustmentRequirement.additions.ilike(kw),
            AdjustmentRequirement.research_direction.ilike(kw),
            AdjustmentRequirement.college_contacts.ilike(kw),
            AdjustmentRequirement.adjustment_quota.ilike(kw),
        ])

    rows = AdjustmentRequirement.query.filter(or_(*conditions)) if conditions else AdjustmentRequirement.query
    if analysis.get("college_name"):
        rows = rows.filter(AdjustmentRequirement.college_name.ilike(f"%{analysis['college_name']}%"))
    rows = rows.limit(max(limit * 4, 24)).all()
    return _make_adjustment_sql_hits(rows, limit, analysis)


def _make_common_question_hits(rows: Iterable[CommonQuestion], limit: int, analysis: Dict[str, object]) -> List[dict]:
    hits = []
    keywords = analysis.get("keywords") or []
    query = analysis.get("normalized") or ""
    for row in rows:
        title = f"[常见问题] {row.question}" if row.question else (row.classification or "[常见问题]")
        question_score = _keyword_overlap_score(row.question or "", keywords)
        answer_score = _keyword_overlap_score(row.answer or "", keywords)
        class_score = _keyword_overlap_score(row.classification or "", keywords)

        section = "answer"
        snippet_source = row.answer or ""
        if question_score >= answer_score and question_score >= class_score and row.question:
            section = "question"
            snippet_source = row.question
        elif class_score > answer_score and row.classification:
            section = "classification"
            snippet_source = f"分类：{row.classification}\n问题：{row.question or ''}\n答案：{row.answer or ''}"

        score = 0.24
        score += min(question_score * 0.05 + answer_score * 0.04 + class_score * 0.05, 0.34)
        score += _table_route_bonus("common_question", analysis)
        score += _section_route_bonus(section, analysis)
        if query and _compact_text(query) in _compact_text(f"{title}\n{snippet_source}"):
            score += 0.10
        score += _entity_alignment_bonus(query, f"{title}\n{snippet_source}")

        hits.append({
            "source": "sql",
            "table": "common_question",
            "id": int(row.id),
            "title": title,
            "snippet": _best_window(snippet_source, keywords, max_chars=getattr(Config, "MAX_SNIPPET_CHARS", 500)),
            "url": "",
            "college_name": "",
            "section": section,
            "score": round(min(score, 0.90), 4),
            "is_exact": bool(question_score >= 2 or answer_score >= 2 or class_score >= 2),
        })
    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits[:limit]


def _search_common_question(limit: int, analysis: Dict[str, object]) -> List[dict]:
    keywords = analysis.get("keywords") or []
    like_terms = [f"%{kw}%" for kw in keywords[:12] if kw]
    conditions = []
    for kw in like_terms:
        conditions.extend([
            CommonQuestion.classification.ilike(kw),
            CommonQuestion.question.ilike(kw),
            CommonQuestion.answer.ilike(kw),
        ])
    rows = CommonQuestion.query.filter(or_(*conditions)) if conditions else CommonQuestion.query
    rows = rows.limit(max(limit * 4, 24)).all()
    return _make_common_question_hits(rows, limit, analysis)


def _make_generic_hits(rows: Iterable, table: str, limit: int, analysis: Dict[str, object]) -> List[dict]:
    hits: List[dict] = []
    keywords = analysis.get("keywords") or []
    query = analysis.get("normalized") or ""
    for row in rows:
        title = getattr(row, "title", "") or ""
        content = row.to_plain_text() if hasattr(row, "to_plain_text") else (getattr(row, "content", "") or "")
        title_score = _keyword_overlap_score(title, keywords)
        body_score = _keyword_overlap_score(content, keywords)
        if title_score <= 0 and body_score <= 0:
            continue
        score = 0.22
        score += min(title_score * 0.06 + body_score * 0.03, 0.32)
        score += _table_route_bonus(table, analysis)
        score += _section_route_bonus("content", analysis)
        if query and _compact_text(query) in _compact_text(f"{title}\n{content}"):
            score += 0.10
        score += _entity_alignment_bonus(query, f"{title}\n{content}")
        hits.append({
            "source": "sql",
            "table": table,
            "id": int(getattr(row, "id")),
            "title": title,
            "snippet": _best_window(content, keywords, max_chars=getattr(Config, "MAX_SNIPPET_CHARS", 500)),
            "url": getattr(row, "url", "") or "",
            "college_name": getattr(row, "college_name", "") or "",
            "section": "content",
            "score": round(min(score, 0.88), 4),
            "is_exact": bool(title_score >= 2 or body_score >= 3),
        })
    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits[:limit]


def _search_generic_table(model, table: str, limit: int, analysis: Dict[str, object]) -> List[dict]:
    keywords = analysis.get("keywords") or []
    like_terms = [f"%{kw}%" for kw in keywords[:12] if kw]
    conditions = []
    for kw in like_terms:
        conditions.extend([
            model.title.ilike(kw),
            model.content.ilike(kw),
        ])
    rows = model.query.filter(or_(*conditions)) if conditions else model.query
    rows = rows.limit(max(limit * 4, 24)).all()
    return _make_generic_hits(rows, table, limit, analysis)


def structured_search(
    query: str,
    limit: Optional[int] = None,
    query_analysis: Optional[Dict[str, object]] = None,
) -> List[dict]:
    if limit is None:
        limit = getattr(Config, "SQL_CANDIDATE_LIMIT", 10)

    analysis = query_analysis or analyze_query(query)
    if not (analysis.get("keywords") or analysis.get("normalized")):
        return []

    results: List[dict] = []
    table_order = analysis.get("preferred_tables") or []
    for table_name in table_order:
        if table_name == "adjustment_requirement":
            results.extend(_search_adjustment_requirement(limit, analysis))
        elif table_name == "common_question":
            results.extend(_search_common_question(limit, analysis))
        else:
            model = TABLE_MODEL_MAP.get(table_name)
            if model is not None:
                results.extend(_search_generic_table(model, table_name, limit, analysis))

    dedup: Dict[Tuple[str, int, str], dict] = {}
    for item in results:
        key = (item["table"], item["id"], item.get("section") or "")
        if key not in dedup or item["score"] > dedup[key]["score"]:
            dedup[key] = item

    merged = sorted(dedup.values(), key=lambda x: x["score"], reverse=True)
    return merged[: max(limit, getattr(Config, "RETRIEVE_LIMIT", 10) + 4)]


def combined_search(
    query: str,
    top_k: Optional[int] = None,
    query_analysis: Optional[Dict[str, object]] = None,
) -> List[dict]:
    if top_k is None:
        top_k = getattr(Config, "RETRIEVE_LIMIT", 10)

    analysis = query_analysis or analyze_query(query)
    rewrites = analysis.get("rewrites") or [analysis.get("normalized") or query]
    aggregated: Dict[Tuple[str, int, str], dict] = {}
    any_vec = False
    any_sql = False

    for rewrite in rewrites:
        rewrite_analysis = dict(analysis)
        rewrite_analysis["normalized"] = rewrite
        rewrite_analysis["compact"] = _compact_text(rewrite)
        vec_hits = semantic_search(
            rewrite,
            top_k=getattr(Config, "VECTOR_CANDIDATES", 18),
            query_analysis=rewrite_analysis,
        )
        sql_hits = structured_search(
            rewrite,
            limit=getattr(Config, "SQL_CANDIDATE_LIMIT", 10),
            query_analysis=rewrite_analysis,
        )
        any_vec = any_vec or bool(vec_hits)
        any_sql = any_sql or bool(sql_hits)

        for hit in vec_hits + sql_hits:
            adjusted = dict(hit)
            base_score = float(adjusted.get("score") or 0.0)
            adjust = _score_adjustment(query, adjusted, analysis)
            adjusted["score"] = round(min(max(base_score + adjust, 0.0), 0.99), 4)

            key = (adjusted["table"], adjusted["id"], adjusted.get("section") or "")
            if key not in aggregated:
                aggregated[key] = {
                    **adjusted,
                    "query_matches": [rewrite],
                    "source_set": {adjusted["source"]},
                    "base_score": round(base_score, 4),
                }
            else:
                item = aggregated[key]
                if adjusted.get("score", 0) > item.get("score", 0):
                    keep_matches = item["query_matches"]
                    keep_sources = item["source_set"]
                    keep_base_score = item.get("base_score", 0.0)
                    item.clear()
                    item.update({
                        **adjusted,
                        "query_matches": keep_matches,
                        "source_set": keep_sources,
                        "base_score": max(keep_base_score, round(base_score, 4)),
                    })
                if rewrite not in item["query_matches"]:
                    item["query_matches"].append(rewrite)
                item["source_set"].add(adjusted["source"])
                item["base_score"] = max(item.get("base_score", 0.0), round(base_score, 4))
                item["is_exact"] = bool(item.get("is_exact") or adjusted.get("is_exact"))

    fused_hits = []
    for item in aggregated.values():
        score = float(item.get("score") or 0.0)
        if "vector" in item["source_set"] and "sql" in item["source_set"]:
            score += 0.12
        if len(item["query_matches"]) >= 2:
            score += 0.04
        if item.get("is_exact"):
            score += 0.05
        item["score"] = round(min(score, 0.99), 4)
        item["source_hits"] = "+".join(sorted(item["source_set"]))
        item["query_matches"] = item["query_matches"][:4]
        item.pop("source_set", None)
        fused_hits.append(item)

    # 轻量 rerank：先按主分，再按是否 exact、是否路由命中、是否 hybrid。
    fused_hits.sort(
        key=lambda x: (
            x.get("score", 0.0),
            1 if x.get("is_exact") else 0,
            1 if x.get("section") in (analysis.get("preferred_sections") or []) else 0,
            1 if "sql" in (x.get("source_hits") or "") and "vector" in (x.get("source_hits") or "") else 0,
        ),
        reverse=True,
    )

    if not any_vec and not any_sql:
        logger.info(f"❌ 未命中任何表: '{query}'")
        for handler in logger.handlers:
            if isinstance(handler, logging.FileHandler):
                handler.flush()

    extra_keep = max(top_k, getattr(Config, "PROMPT_MAX_HITS", 5) + 5)
    return fused_hits[:extra_keep]
