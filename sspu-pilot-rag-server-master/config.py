import os
from dotenv import load_dotenv

load_dotenv()

print("[config] loading environment variables...")


class Config:
    DEBUG = os.getenv("FLASK_DEBUG", "True").lower() == "true"

    # 数据库配置
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URI",
        f"mysql+pymysql://{os.getenv('DB_USER', 'root')}:{os.getenv('DB_PASSWORD', 'yp9t2qNmkUBjTSN2')}@{os.getenv('DB_HOST', '10.100.1.121')}:{os.getenv('DB_PORT', '8006')}/{os.getenv('DB_NAME', 'sspu_admission')}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "change_this_jwt_secret")

    # ------------------- Embedding 配置 -------------------
    EMBED_MODEL = os.getenv("EMBED_MODEL", "/models/Qwen3-Embedding-8B")
    EMBED_API_BASE = os.getenv(
        "EMBED_API_BASE",
        f"http://{os.getenv('EMBED_API_HOST', '10.100.1.93')}:{os.getenv('EMBED_API_PORT', '12366')}/v1/embeddings"
    )
    EMBED_TIMEOUT = int(os.getenv("EMBED_TIMEOUT", "120"))
    EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))

    # ------------------- 向量检索配置 -------------------
    FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "multi_table_index.faiss")
    FAISS_IDMAP_PATH = os.getenv("FAISS_IDMAP_PATH", "multi_table_idmap.pkl")

    RETRIEVE_LIMIT = int(os.getenv("RETRIEVE_LIMIT", "8"))
    VECTOR_CANDIDATES = int(os.getenv("VECTOR_CANDIDATES", "24"))
    SQL_CANDIDATE_LIMIT = int(os.getenv("SQL_CANDIDATE_LIMIT", "12"))
    MAX_SNIPPET_CHARS = int(os.getenv("MAX_SNIPPET_CHARS", "800"))

    # RAG 判定阈值
    RAG_HIGH_CONFIDENCE = float(os.getenv("RAG_HIGH_CONFIDENCE", "0.72"))
    RAG_LOW_CONFIDENCE = float(os.getenv("RAG_LOW_CONFIDENCE", "0.48"))
    SQL_RAG_MIN_SCORE = float(os.getenv("SQL_RAG_MIN_SCORE", "0.30"))

    # 查询改写与离线切块
    ENABLE_QUERY_REWRITE = os.getenv("ENABLE_QUERY_REWRITE", "True").lower() == "true"
    MAX_REWRITE_QUERIES = int(os.getenv("MAX_REWRITE_QUERIES", "5"))
    FAISS_CHUNK_LEN = int(os.getenv("FAISS_CHUNK_LEN", "320"))
    FAISS_CHUNK_OVERLAP = int(os.getenv("FAISS_CHUNK_OVERLAP", "60"))

    # ------------------- LLM 服务配置 -------------------
    LLM_API_BASE = os.getenv(
        "LLM_API_BASE",
        f"http://{os.getenv('LLM_API_HOST', '10.100.1.93')}:{os.getenv('LLM_API_PORT', '12365')}/v1"
    )
    LLM_MODEL = os.getenv("LLM_MODEL", "/models/Qwen2.5-72B-Instruct")
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))
    LLM_API_KEY = os.getenv("LLM_API_KEY", "")

    # ------------------- Flask 应用配置 -------------------
    FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
    FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
    FLASK_DEBUG = os.getenv("FLASK_DEBUG", "True").lower() == "true"
