"""
FAISS 向量索引初始化脚本（优化版）

这版改动的重点：
1. 调剂表不再整条记录一起切块，而是按“调剂要求 / 初试要求 / 研究方向 / 联系方式 / 名额”等字段分别建块。
2. metadata 里额外保存 section / major_name，检索后可以按字段加权。
3. 其余政策表和 FAQ 也会保留标题上下文，降低“命中但不准”的情况。
4. 与 retriever.py 兼容：如果 metadata 只有旧字段，也能读；但想要最佳效果，请重建索引。
"""

import pickle
import re
from typing import Dict, List, Tuple

import faiss
import numpy as np

from app import create_app
from config import Config
from embedding_client import get_embeddings
from models import (
    AdjustmentRequirement,
    AdjustPolicy,
    AdmissionPolicy,
    CommonQuestion,
    EquivalentEducationExam,
    HmtAdmissionPolicy,
    SecondExamAdmission,
)

app = create_app()

INDEX_PATH = Config.FAISS_INDEX_PATH
IDMAP_PATH = Config.FAISS_IDMAP_PATH


def _safe_norm(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors
    denom = np.linalg.norm(vectors, axis=1, keepdims=True)
    denom = np.where(denom == 0, 1e-12, denom)
    return vectors / denom


def chunk_text(text: str, max_len: int = None, overlap: int = None) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []

    max_len = max_len or getattr(Config, "FAISS_CHUNK_LEN", 260)
    overlap = overlap if overlap is not None else getattr(Config, "FAISS_CHUNK_OVERLAP", 40)

    sentences = [s.strip() for s in re.split(r"(?<=[。！？；\n])", text) if s.strip()]
    if not sentences:
        return [text[:max_len]]

    chunks: List[str] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) <= max_len:
            current += sent
            continue

        if current:
            chunks.append(current.strip())

        if len(sent) <= max_len:
            tail = current[-overlap:] if overlap and current else ""
            current = (tail + sent).strip()
        else:
            start = 0
            while start < len(sent):
                end = min(start + max_len, len(sent))
                piece = sent[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(sent):
                    current = piece[-overlap:] if overlap and piece else ""
                    break
                start = max(0, end - overlap)

    if current:
        chunks.append(current.strip())

    seen = set()
    deduped = []
    for chunk in chunks:
        key = chunk.strip()
        if key and key not in seen:
            seen.add(key)
            deduped.append(key)
    return deduped


def _append_chunks(
    texts: List[str],
    metas: List[Dict],
    table: str,
    row_id: int,
    title: str,
    url: str,
    college_name: str,
    major_name: str,
    section: str,
    full_text: str,
):
    for chunk in chunk_text(full_text):
        texts.append(chunk)
        metas.append({
            "table": table,
            "row_id": int(row_id),
            "title": title or "",
            "url": url or "",
            "college_name": college_name or "",
            "major_name": major_name or "",
            "section": section or "",
            "snippet": chunk,
        })


def _adjustment_summary(it: AdjustmentRequirement) -> str:
    lines = []
    if it.college_name:
        lines.append(f"学院：{it.college_name}")
    if it.title:
        lines.append(f"标题：{it.title}")
    if it.recruit_major:
        lines.append(f"招生专业：{it.recruit_major}")
    if it.research_direction:
        lines.append(f"研究方向：{it.research_direction}")
    if it.adjustment_requirements:
        lines.append(f"调剂要求：{it.adjustment_requirements}")
    if it.first_exam_requirements:
        lines.append(f"初试要求：{it.first_exam_requirements}")
    if it.adjustment_quota:
        lines.append(f"调剂名额：{it.adjustment_quota}")
    if it.college_contacts:
        lines.append(f"学院联系方式：{it.college_contacts}")
    if it.additions:
        lines.append(f"补充说明：{it.additions}")
    return "\n".join(lines)


def collect_texts_and_metas() -> Tuple[List[str], List[Dict]]:
    texts: List[str] = []
    metas: List[Dict] = []

    with app.app_context():
        ars = AdjustmentRequirement.query.order_by(AdjustmentRequirement.id).all()
        for it in ars:
            title = it.title or it.college_name or ""
            college_name = it.college_name or ""
            major_name = it.recruit_major or ""
            base_prefix = []
            if college_name:
                base_prefix.append(f"学院：{college_name}")
            if title:
                base_prefix.append(f"标题：{title}")
            if major_name:
                base_prefix.append(f"招生专业：{major_name}")
            prefix = "\n".join(base_prefix)

            summary_text = _adjustment_summary(it).strip()
            if summary_text:
                _append_chunks(
                    texts, metas,
                    table="adjustment_requirement",
                    row_id=int(it.id),
                    title=title,
                    url=it.url or "",
                    college_name=college_name,
                    major_name=major_name,
                    section="summary",
                    full_text=summary_text,
                )

            field_specs = [
                ("adjustment_requirements", "调剂要求", it.adjustment_requirements),
                ("first_exam_requirements", "初试要求", it.first_exam_requirements),
                ("research_direction", "研究方向", it.research_direction),
                ("adjustment_quota", "调剂名额", it.adjustment_quota),
                ("college_contacts", "学院联系方式", it.college_contacts),
                ("additions", "补充说明", it.additions),
                ("recruit_major", "招生专业", it.recruit_major),
            ]
            for section, label, value in field_specs:
                value = (value or "").strip()
                if not value:
                    continue
                full_text = f"{prefix}\n{label}：{value}" if prefix else f"{label}：{value}"
                _append_chunks(
                    texts, metas,
                    table="adjustment_requirement",
                    row_id=int(it.id),
                    title=title,
                    url=it.url or "",
                    college_name=college_name,
                    major_name=major_name,
                    section=section,
                    full_text=full_text,
                )

        tables = [
            ("adjust_policy", AdjustPolicy),
            ("admission_policy", AdmissionPolicy),
            ("equivalent_education_exam", EquivalentEducationExam),
            ("hmt_admission_policy", HmtAdmissionPolicy),
            ("second_exam_admission", SecondExamAdmission),
        ]
        for tname, model in tables:
            rows = model.query.order_by(model.id).all()
            for row in rows:
                title = getattr(row, "title", "") or ""
                content = row.to_plain_text().strip() if hasattr(row, "to_plain_text") else "\n".join(filter(None, [getattr(row, "title", ""), getattr(row, "content", "")])).strip()
                if not content:
                    continue
                full_text = f"标题：{title}\n{content}" if title else content
                _append_chunks(
                    texts, metas,
                    table=tname,
                    row_id=int(row.id),
                    title=title,
                    url=getattr(row, "url", "") or "",
                    college_name=getattr(row, "college_name", "") or "",
                    major_name="",
                    section="content",
                    full_text=full_text,
                )

        cqs = CommonQuestion.query.order_by(CommonQuestion.id).all()
        for cq in cqs:
            title = f"[常见问题] {cq.question}" if cq.question else (cq.classification or "[常见问题]")
            if cq.question:
                text = f"分类：{cq.classification or ''}\n问题：{cq.question}\n答案：{cq.answer or ''}".strip()
                _append_chunks(
                    texts, metas,
                    table="common_question",
                    row_id=int(cq.id),
                    title=title,
                    url="",
                    college_name="",
                    major_name="",
                    section="answer",
                    full_text=text,
                )
            if cq.classification:
                _append_chunks(
                    texts, metas,
                    table="common_question",
                    row_id=int(cq.id),
                    title=title,
                    url="",
                    college_name="",
                    major_name="",
                    section="classification",
                    full_text=f"分类：{cq.classification}\n问题：{cq.question or ''}\n答案：{cq.answer or ''}",
                )

    return texts, metas


def _embed_in_batches(texts: List[str], batch_size: int = None) -> np.ndarray:
    batch_size = batch_size or getattr(Config, "EMBED_BATCH_SIZE", 32)
    vectors = []
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        batch = texts[start:end]
        print(f"[init] embedding batch {start}-{end - 1}")
        batch_vectors = get_embeddings(batch)
        vectors.append(batch_vectors)
    return np.vstack(vectors) if vectors else np.zeros((0, 0), dtype="float32")


def build_index():
    texts, metas = collect_texts_and_metas()
    if not texts:
        print("No texts found to index.")
        return

    print(f"[init] encoding {len(texts)} chunks via local API ({Config.EMBED_MODEL}) ...")
    vectors = _embed_in_batches(texts)
    vectors = _safe_norm(vectors)
    vectors = np.ascontiguousarray(vectors)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, INDEX_PATH)
    with open(IDMAP_PATH, "wb") as f:
        pickle.dump(metas, f)

    print(f"[init] saved index {INDEX_PATH} and metadata {IDMAP_PATH}")
    print(f"[init] total chunks indexed: {len(texts)}")


if __name__ == "__main__":
    build_index()
