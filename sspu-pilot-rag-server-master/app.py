import json
import logging
import os
import re
import uuid
from functools import wraps

import jwt
from flask import Flask, Response, jsonify, request, stream_with_context
from flask_cors import CORS

from auth import auth_bp
from config import Config
from llm_client import IncrementalThinkFilter, call_llm, call_llm_stream, clean_think_content
from models import ChatHistory, db
from retriever import combined_search


os.makedirs("logs", exist_ok=True)
rag_logger = logging.getLogger("rag_miss")
rag_logger.setLevel(logging.INFO)
if not any(
    isinstance(h, logging.FileHandler)
    and os.path.basename(getattr(h, "baseFilename", "")) == "rag_miss.log"
    for h in rag_logger.handlers
):
    file_handler = logging.FileHandler("logs/rag_miss.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
    rag_logger.addHandler(file_handler)

RAW_SUGGESTIONS = [
    "请说明具体学院或专业名称",
    "是否为当年统考考生？",
    "是否关注调剂或复试相关问题？",
]


def normalize_zh_spacing(text: str) -> str:
    text = text or ""
    text = text.replace("\r", "")
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


SUGGESTIONS = [normalize_zh_spacing(x) for x in RAW_SUGGESTIONS]


def truncate_to_fit(messages, max_chars=10000):
    total_chars = 0
    kept = []
    for m in reversed(messages):
        content = m.get("content", "") or ""
        if total_chars + len(content) <= max_chars:
            kept.insert(0, m)
            total_chars += len(content)
        else:
            remain = max_chars - total_chars
            if remain > 0:
                kept.insert(0, {"role": m.get("role"), "content": content[:remain]})
            break
    return kept


def choose_rag_mode(all_hits, prompt_hits=None):
    candidates = list(all_hits or [])
    if not candidates:
        return "ai"

    vec_scores = [
        float(h["score"])
        for h in candidates
        if "vector" in (h.get("source_hits") or h.get("source") or "") and h.get("score") is not None
    ]
    sql_scores = [
        float(h["score"])
        for h in candidates
        if "sql" in (h.get("source_hits") or h.get("source") or "") and h.get("score") is not None
    ]
    hybrid_scores = [
        float(h["score"])
        for h in candidates
        if "vector" in (h.get("source_hits") or "") and "sql" in (h.get("source_hits") or "")
    ]

    best_vec = max(vec_scores) if vec_scores else 0.0
    best_sql = max(sql_scores) if sql_scores else 0.0
    best_hybrid = max(hybrid_scores) if hybrid_scores else 0.0
    has_exact = any(bool(h.get("is_exact")) for h in candidates)
    prompt_non_empty = bool(prompt_hits)

    high_conf = getattr(Config, "RAG_HIGH_CONFIDENCE", 0.72)
    low_conf = getattr(Config, "RAG_LOW_CONFIDENCE", 0.50)
    sql_min = getattr(Config, "SQL_RAG_MIN_SCORE", 0.54)
    hybrid_min = getattr(Config, "HYBRID_RAG_MIN_SCORE", 0.62)

    if best_hybrid >= hybrid_min:
        return "rag_strict"
    if has_exact and best_sql >= sql_min:
        return "rag_strict"
    if prompt_non_empty and best_vec >= high_conf:
        return "rag_strict"
    if best_sql >= sql_min or best_vec >= low_conf:
        return "rag_soft"
    return "ai"

def _hit_text(hit: dict) -> str:
    return f"{hit.get('title', '')}\n{hit.get('snippet', '')}"


def _explicit_entity_conflict(query: str, hit: dict) -> bool:
    text = _hit_text(hit)

    party_in_query = any(k in query for k in ["党组织", "党员", "党支部", "党组织关系", "党员组织关系"])
    league_in_query = any(k in query for k in ["团组织", "团员", "团支部", "团组织关系"])

    if party_in_query and any(k in text for k in ["团组织", "团员", "团支部", "团组织关系"]):
        return True
    if league_in_query and any(k in text for k in ["党组织", "党员", "党支部", "党组织关系", "党员组织关系"]):
        return True

    return False


def select_hits_for_prompt(query: str, hits: list) -> list:
    if not hits:
        return []

    hybrid_min = getattr(Config, "PROMPT_HYBRID_MIN_SCORE", 0.56)
    vector_min = getattr(Config, "PROMPT_VECTOR_MIN_SCORE", 0.58)
    sql_min = getattr(Config, "PROMPT_SQL_MIN_SCORE", 0.52)
    fallback_min = getattr(Config, "PROMPT_FALLBACK_MIN_SCORE", 0.46)
    max_hits = getattr(Config, "PROMPT_MAX_HITS", 5)

    selected = []
    seen = set()

    for hit in hits:
        source_hits = hit.get("source_hits") or hit.get("source") or ""
        score = float(hit.get("score") or 0.0)

        if _explicit_entity_conflict(query, hit):
            continue

        key = (hit.get("table"), hit.get("id"), hit.get("section") or "")
        if key in seen:
            continue

        is_hybrid = "vector" in source_hits and "sql" in source_hits
        is_vector = "vector" in source_hits
        is_sql = "sql" in source_hits
        is_exact = bool(hit.get("is_exact"))

        keep = False
        if is_hybrid and score >= hybrid_min:
            keep = True
        elif is_sql and score >= sql_min:
            keep = True
        elif is_vector and score >= vector_min:
            keep = True
        elif is_exact and score >= fallback_min:
            keep = True

        if keep:
            selected.append(hit)
            seen.add(key)

        if len(selected) >= max_hits:
            break

    if not selected:
        for hit in hits[:2]:
            if _explicit_entity_conflict(query, hit):
                continue
            if float(hit.get("score") or 0.0) >= fallback_min:
                selected.append(hit)
        selected = selected[:max_hits]

    return selected[:max_hits]

def build_retrieved_text(hits):
    blocks = []
    for idx, h in enumerate(hits, start=1):
        title = normalize_zh_spacing(h.get("title") or "")
        snippet = normalize_zh_spacing((h.get("snippet") or "")[: Config.MAX_SNIPPET_CHARS])
        url = h.get("url") or ""
        table_name = h.get("table") or ""
        section = h.get("section") or ""
        score = h.get("score")
        source_hits = h.get("source_hits") or h.get("source") or ""
        score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "N/A"

        block = (
            f"【证据{idx}】\n"
            f"【来源表】{table_name}\n"
            f"【命中方式】{source_hits}\n"
            f"【字段/分段】{section or 'content'}\n"
            f"【检索分数】{score_text}\n"
            f"【标题】{title}\n"
            f"【内容】{snippet}\n"
        )
        if url:
            block += f"【链接】{url}\n"
        blocks.append(block)
    return "\n".join(blocks)

def build_prompts(message: str):
    all_hits = combined_search(message, top_k=getattr(Config, "RETRIEVE_LIMIT", 10))
    prompt_hits = select_hits_for_prompt(message, all_hits)
    rag_mode = choose_rag_mode(all_hits, prompt_hits)

    if rag_mode in ("rag_strict", "rag_soft") and not prompt_hits and all_hits:
        prompt_hits = all_hits[: min(3, len(all_hits))]

    if rag_mode in ("rag_strict", "rag_soft") and prompt_hits:
        retrieved_text = build_retrieved_text(prompt_hits)

        if rag_mode == "rag_strict":
            system_prompt = (
                "你是上海第二工业大学研究生招生咨询助手。\n"
                "以下内容来自学校官方或整理后的数据库资料。\n"
                "请严格基于给定资料回答用户问题。\n"
                "如果资料中无法直接回答，请明确说明“数据库资料中暂无明确说明”，不要自行补充或推测。\n"
                "优先使用最相关的证据，不要被弱相关内容干扰。"
            )
        else:
            system_prompt = (
                "你是上海第二工业大学研究生招生咨询助手。\n"
                "以下内容是数据库中检索到的相关资料，和用户问题可能部分相关。\n"
                "请优先依据资料回答；若资料不足，请明确指出资料不足，不要编造学校具体规定。\n"
                "可以对通用流程做简要说明，但必须明确哪些内容来自数据库，哪些内容只是一般性建议。\n"
                "请优先采用最贴近用户问题的证据，不要引用明显偏题的内容。"
            )

        user_prompt = (
            f"【数据库检索结果】\n{retrieved_text}\n\n"
            f"【用户问题】\n{message}\n\n"
            "请给出正式、准确、清晰的回答。"
        )
        source_type = "数据库"
    else:
        system_prompt = (
            "你是上海第二工业大学研究生招生咨询助手。\n"
            "本问题未检索到可直接支持回答的数据库资料。\n"
            "你可以基于通用高校招生政策、常见做法和合理推理进行回答。\n"
            "如果回答并非学校官方明确规定，请使用“一般情况下”“通常做法是”等措辞，并避免给出过于确定的结论。"
        )
        user_prompt = (
            f"【用户问题】\n{message}\n\n"
            "请给出清晰、有帮助的回答："
        )
        source_type = "AI"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    messages = truncate_to_fit(messages, max_chars=12000)
    return all_hits, prompt_hits, rag_mode, source_type, messages

def finalize_answer(text: str, source_type: str) -> str:
    text = clean_think_content(text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    text = re.sub(r"https?://\S+", "", text)
    text = normalize_zh_spacing(text)

    if source_type == "数据库":
        text += "\n\n【回答依据：学校数据库资料】"
    else:
        text += "\n\n【回答依据：通用政策与模型推理，仅供参考】"
    return text.strip()


def sse_pack(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_cut(buffer: str):
    if not buffer:
        return None, buffer

    soft_limit = getattr(Config, "STREAM_SOFT_CHARS", 16)
    hard_limit = getattr(Config, "STREAM_HARD_CHARS", 28)

    # 优先按标点或换行切，观感更自然
    puncts = ["\n", "。", "！", "？", "；", "："]
    if len(buffer) >= soft_limit:
        cut = -1
        for p in puncts:
            cut = max(cut, buffer.rfind(p))
        if cut != -1 and cut + 1 >= max(6, soft_limit // 2):
            return buffer[:cut + 1], buffer[cut + 1:]

    # 没标点时，避免一直不出字，按软阈值切
    if len(buffer) >= hard_limit:
        return buffer[:soft_limit], buffer[soft_limit:]

    return None, buffer


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)
    CORS(app)
    app.register_blueprint(auth_bp, url_prefix="/v1/auth")

    def token_required(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            auth = request.headers.get("Authorization", None)
            if not auth or not auth.lower().startswith("bearer "):
                return jsonify({"status": "error", "message": "Missing Authorization header"}), 401
            token = auth.split()[1]
            try:
                payload = jwt.decode(token, Config.JWT_SECRET_KEY, algorithms=["HS256"])
                request.user = payload.get("sub") or payload.get("user_id")
            except jwt.ExpiredSignatureError:
                return jsonify({"status": "error", "message": "Token expired"}), 401
            except Exception:
                return jsonify({"status": "error", "message": "Invalid token"}), 401
            return f(*args, **kwargs)
        return wrapper

    @app.route("/v1/chat/messages", methods=["POST"])
    @token_required
    def chat_post():
        try:
            payload = request.get_json() or {}
            message = (payload.get("question") or payload.get("message") or "").strip()
            context_id = payload.get("context_id") or str(uuid.uuid4())
            max_length = int(payload.get("max_length", 1200))
            temperature = float(payload.get("temperature", 0.2))
            stream = bool(payload.get("stream", False))

            if not message:
                return jsonify({"status": "error", "message": "question required"}), 400

            db.session.add(ChatHistory(context_id=context_id, role="user", content=message))
            db.session.commit()

            all_hits, prompt_hits, rag_mode, source_type, messages = build_prompts(message)

            if not stream:
                assistant_text = call_llm(messages, max_tokens=max_length, temperature=temperature)
                assistant_text = finalize_answer(assistant_text, source_type)

                db.session.add(ChatHistory(context_id=context_id, role="assistant", content=assistant_text))
                db.session.commit()

                if source_type == "AI":
                    rag_logger.info(f"❌ RAG 未命中（进入推理模式）: '{message}'")
                    for handler in rag_logger.handlers:
                        if isinstance(handler, logging.FileHandler):
                            handler.flush()

                return jsonify({
                    "status": "success",
                    "data": {
                        "response": assistant_text,
                        "context_id": context_id,
                        "suggestions": SUGGESTIONS,
                        "rag_mode": rag_mode,
                        "retrieval_hits": all_hits,
                        "prompt_hits": prompt_hits,
                    }
                })

            @stream_with_context
            def generate():
                full_text_parts = []
                think_filter = IncrementalThinkFilter()
                visible_buffer = ""
                sent_first_visible = False

                yield sse_pack({
                    "type": "start",
                    "context_id": context_id,
                    "source_type": source_type,
                    "rag_mode": rag_mode,
                })

                try:
                    for chunk in call_llm_stream(messages, max_tokens=max_length, temperature=temperature):
                        if not chunk:
                            continue

                        full_text_parts.append(chunk)
                        visible_chunk = think_filter.feed(chunk)
                        if not visible_chunk:
                            continue

                        if not sent_first_visible:
                            visible_chunk = visible_chunk.lstrip()
                        visible_buffer += visible_chunk

                        while True:
                            emit_chunk, visible_buffer = stream_cut(visible_buffer)
                            if not emit_chunk:
                                break
                            emit_chunk = normalize_zh_spacing(emit_chunk)
                            if emit_chunk:
                                sent_first_visible = True
                                yield sse_pack({"type": "chunk", "content": emit_chunk})

                    tail = think_filter.finalize()
                    if tail:
                        if not sent_first_visible:
                            tail = tail.lstrip()
                        visible_buffer += tail

                    visible_buffer = normalize_zh_spacing(visible_buffer)
                    if visible_buffer:
                        yield sse_pack({"type": "chunk", "content": visible_buffer})

                    full_text = "".join(full_text_parts)
                    final_text = finalize_answer(full_text, source_type)

                    db.session.add(ChatHistory(context_id=context_id, role="assistant", content=final_text))
                    db.session.commit()

                    if source_type == "AI":
                        rag_logger.info(f"❌ RAG 未命中（进入推理模式）: '{message}'")
                        for handler in rag_logger.handlers:
                            if isinstance(handler, logging.FileHandler):
                                handler.flush()

                    yield sse_pack({
                        "type": "end",
                        "done": True,
                        "context_id": context_id,
                        "suggestions": SUGGESTIONS,
                        "source_type": source_type,
                        "rag_mode": rag_mode,
                        "retrieval_hits": all_hits,
                        "prompt_hits": prompt_hits,
                    })
                except GeneratorExit:
                    db.session.rollback()
                    raise
                except Exception as exc:
                    db.session.rollback()
                    yield sse_pack({"type": "error", "message": str(exc)})

            return Response(
                generate(),
                mimetype="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        except Exception as exc:
            db.session.rollback()
            return jsonify({
                "status": "error",
                "message": "LLM call failed",
                "detail": str(exc),
            }), 500

    @app.route("/v1/chat/messages", methods=["GET"])
    @token_required
    def chat_get():
        context_id = request.args.get("context_id")
        if not context_id:
            return jsonify({"status": "error", "message": "context_id required"}), 400
        rows = ChatHistory.query.filter_by(context_id=context_id).order_by(ChatHistory.timestamp.asc()).all()
        out = [{"role": r.role, "content": r.content, "timestamp": r.timestamp.isoformat() + "Z"} for r in rows]
        return jsonify({"status": "success", "data": out})

    @app.route("/", methods=["GET"])
    def index():
        return jsonify({"message": "RAG API is running.", "status": "ok", "version": "v1"}), 200

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "healthy"}), 200

    @app.route("/status", methods=["GET"])
    def status():
        return jsonify({"service": "RAG backend", "status": "running"}), 200

    @app.route("/v1/chat/messages", methods=["HEAD"])
    def chat_head():
        return "", 200

    return app


if __name__ == "__main__":
    app = create_app()
    with app.app_context():
        db.create_all()
    app.run(
        host=Config.FLASK_HOST,
        port=Config.FLASK_PORT,
        debug=Config.FLASK_DEBUG,
        threaded=True,
    )