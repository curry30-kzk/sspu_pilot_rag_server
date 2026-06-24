# auth.py
from flask import Blueprint, request, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from models import db, User
import jwt
from datetime import datetime
from config import Config

auth_bp = Blueprint("auth_bp", __name__)

def create_token(username):
    """
    生成 JWT Token（永久有效）
    """
    payload = {
        "sub": username,
        "iat": datetime.utcnow()
        # 永久有效，不设置 exp
    }
    token = jwt.encode(payload, Config.JWT_SECRET_KEY, algorithm="HS256")
    if isinstance(token, bytes):
        token = token.decode("utf-8")
    return token

@auth_bp.route("/login", methods=["POST"])
def login():
    data = request.get_json() or {}
    username = data.get("username")
    password = data.get("password")

    if not username or not password:
        return jsonify({"status":"error","message":"username and password required"}), 400

    # 支持 admin 测试账号
    if username == "admin_test" and password == "admin_test":
        token = create_token("admin_test")
        return jsonify({"status":"success","data":{"token":token,"expires_in":"never"}})

    user = User.query.filter_by(username=username).first()
    if not user or not check_password_hash(user.password_hash, password):
        return jsonify({"status":"error","message":"Invalid credentials"}), 401

    # 普通用户永久 token
    token = create_token(username)
    return jsonify({"status":"success","data":{"token": token, "expires_in": "never"}})

@auth_bp.route("/create_test_user", methods=["POST"])
def create_test_user():
    data = request.get_json() or {}
    username = data.get("username", "devuser")
    password = data.get("password", "devpass")

    if User.query.filter_by(username=username).first():
        return jsonify({"status":"error","message":"user exists"}), 400

    u = User(username=username, password_hash=generate_password_hash(password))
    db.session.add(u)
    db.session.commit()
    return jsonify({"status":"success","message":"created"})
