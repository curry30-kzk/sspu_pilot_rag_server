# models.py
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class User(db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    username = db.Column(db.String(128), unique=True, nullable=False)
    password_hash = db.Column(db.String(512), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class ChatHistory(db.Model):
    __tablename__ = "chat_history"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    context_id = db.Column(db.String(128), index=True, nullable=False)
    role = db.Column(db.String(16), nullable=False)
    content = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<ChatHistory {self.id}>"

# 通用四字段表：id,url,title,content
class AdjustPolicy(db.Model):
    __tablename__ = "adjust_policy"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    url = db.Column(db.String(2000))
    title = db.Column(db.String(1000))
    content = db.Column(db.Text)

    def to_plain_text(self):
        parts = []
        if self.title:
            parts.append(self.title)
        if self.content:
            parts.append(self.content)
        return "\n".join(parts)

class AdmissionPolicy(db.Model):
    __tablename__ = "admission_policy"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    url = db.Column(db.String(2000))
    title = db.Column(db.String(1000))
    content = db.Column(db.Text)

    def to_plain_text(self):
        parts = []
        if self.title:
            parts.append(self.title)
        if self.content:
            parts.append(self.content)
        return "\n".join(parts)

class EquivalentEducationExam(db.Model):
    __tablename__ = "equivalent_education_exam"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    url = db.Column(db.String(2000))
    title = db.Column(db.String(1000))
    content = db.Column(db.Text)

    def to_plain_text(self):
        parts = []
        if self.title:
            parts.append(self.title)
        if self.content:
            parts.append(self.content)
        return "\n".join(parts)

class HmtAdmissionPolicy(db.Model):
    __tablename__ = "hmt_admission_policy"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    url = db.Column(db.String(2000))
    title = db.Column(db.String(1000))
    content = db.Column(db.Text)

    def to_plain_text(self):
        parts = []
        if self.title:
            parts.append(self.title)
        if self.content:
            parts.append(self.content)
        return "\n".join(parts)

class SecondExamAdmission(db.Model):
    __tablename__ = "second_exam_admission"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    url = db.Column(db.String(2000))
    title = db.Column(db.String(1000))
    content = db.Column(db.Text)

    def to_plain_text(self):
        parts = []
        if self.title:
            parts.append(self.title)
        if self.content:
            parts.append(self.content)
        return "\n".join(parts)

class AdjustmentRequirement(db.Model):
    __tablename__ = "adjustment_requirement"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    url = db.Column(db.String(2000))
    college_name = db.Column(db.String(255))
    college_contacts = db.Column(db.Text)
    recruit_major = db.Column(db.Text)
    adjustment_requirements = db.Column(db.Text)
    first_exam_requirements = db.Column(db.Text)
    additions = db.Column(db.Text)
    research_direction = db.Column(db.Text)
    adjustment_quota = db.Column(db.String(255))
    title = db.Column(db.String(1000))

    def to_plain_text(self):
        """将对象转成可向量化的纯文本"""
        parts = []

        if self.college_name:
            parts.append(f"学院：{self.college_name}")
        if self.title:
            parts.append(f"标题：{self.title}")
        if self.recruit_major:
            parts.append(f"招生专业：{self.recruit_major}")
        if self.research_direction:
            parts.append(f"研究方向：{self.research_direction}")
        if self.adjustment_requirements:
            parts.append(f"调剂要求：{self.adjustment_requirements}")
        if self.first_exam_requirements:
            parts.append(f"初试要求：{self.first_exam_requirements}")
        if self.additions:
            parts.append(f"补充说明：{self.additions}")
        if self.college_contacts:
            parts.append(f"学院联系方式：{self.college_contacts}")
        if self.adjustment_quota:
            parts.append(f"调剂名额：{self.adjustment_quota}")
        if self.url:
            parts.append(f"来源链接：{self.url}")

        # 合并为多行文本
        return "\n".join(parts)

    def __repr__(self):
        return f"<AdjustmentRequirement {self.college_name or self.title or self.id}>"

class CommonQuestion(db.Model):
    __tablename__ = "common_question"
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    classification = db.Column(db.String(255))  # 问题分类
    question = db.Column(db.Text, nullable=False)
    answer = db.Column(db.Text, nullable=False)
    def to_plain_text(self):
        parts = []
        if self.classification:
            parts.append(f"分类：{self.classification}")
        if self.question:
            parts.append(f"问题：{self.question}")
        if self.answer:
            parts.append(f"答案：{self.answer}")
        return "\n".join(parts)
