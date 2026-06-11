"""
ORM 모델.

User       : 의료진 계정 (역할: paramedic / clinician / radiologist / admin)
Patient    : 소아 환자
Study      : X-ray 한 건 (촬영 → 업로드 → 추론 → 확정)
Diagnosis  : AI 추론 결과 + 영상의학과 전문의 최종 확정 의견
"""

import json
from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from .extensions import db


ROLES = ("paramedic", "clinician", "radiologist", "admin")
STUDY_STATUS = ("uploaded", "ai_analyzed", "under_review", "confirmed", "archived")


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    name = db.Column(db.String(80), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="paramedic")
    affiliation = db.Column(db.String(120))  # 소속 (예: ○○구급대, ○○병원 영상의학과)
    license_no = db.Column(db.String(40))    # 의사 면허번호 등
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active_flag = db.Column(db.Boolean, default=True)

    def set_password(self, raw: str):
        self.password_hash = generate_password_hash(raw)

    def check_password(self, raw: str) -> bool:
        return check_password_hash(self.password_hash, raw)

    @property
    def is_active(self) -> bool:  # Flask-Login
        return self.is_active_flag

    @property
    def is_radiologist(self) -> bool:
        return self.role in ("radiologist", "admin")

    @property
    def role_kor(self) -> str:
        return {
            "paramedic": "응급구조사",
            "clinician": "임상의",
            "radiologist": "영상의학과 전문의",
            "admin": "관리자",
        }.get(self.role, self.role)


class Patient(db.Model):
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    patient_code = db.Column(db.String(30), unique=True, nullable=False, index=True)
    name = db.Column(db.String(80), nullable=False)
    birth_date = db.Column(db.Date)
    sex = db.Column(db.String(1))  # 'M' / 'F'
    guardian_phone = db.Column(db.String(20))
    notes = db.Column(db.Text)
    created_by = db.Column(db.Integer, db.ForeignKey("users.id"))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    creator = db.relationship("User", backref="patients_registered")
    studies = db.relationship("Study", backref="patient", cascade="all, delete-orphan",
                              order_by="Study.captured_at.desc()")

    @property
    def age_years(self):
        if not self.birth_date:
            return None
        today = datetime.utcnow().date()
        return today.year - self.birth_date.year - (
            (today.month, today.day) < (self.birth_date.month, self.birth_date.day)
        )


class Study(db.Model):
    __tablename__ = "studies"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=False, index=True)
    uploader_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)

    image_filename = db.Column(db.String(255), nullable=False)
    captured_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    location = db.Column(db.String(120))  # 촬영 위치 (예: 구급차 / ○○ 보건소)
    clinical_note = db.Column(db.Text)     # 촬영 당시 임상 소견 메모
    status = db.Column(db.String(20), default="uploaded", index=True)

    uploader = db.relationship("User", backref="studies_uploaded")
    diagnosis = db.relationship("Diagnosis", uselist=False, backref="study",
                                cascade="all, delete-orphan")

    @property
    def status_kor(self) -> str:
        return {
            "uploaded": "업로드 완료",
            "ai_analyzed": "AI 분석 완료",
            "under_review": "전문의 검토 중",
            "confirmed": "전문의 확정",
            "archived": "보관",
        }.get(self.status, self.status)

    @property
    def status_color(self) -> str:
        return {
            "uploaded": "gray",
            "ai_analyzed": "blue",
            "under_review": "amber",
            "confirmed": "emerald",
            "archived": "slate",
        }.get(self.status, "gray")


class Diagnosis(db.Model):
    __tablename__ = "diagnoses"

    id = db.Column(db.Integer, primary_key=True)
    study_id = db.Column(db.Integer, db.ForeignKey("studies.id"), unique=True, nullable=False)

    predictions_json = db.Column(db.Text, nullable=False)  # {질환명: prob}
    positive_findings_json = db.Column(db.Text, nullable=False)  # ["Pneumonia", ...]
    top_finding = db.Column(db.String(40))
    top_prob = db.Column(db.Float)
    threshold = db.Column(db.Float, default=0.5)
    inference_ms = db.Column(db.Integer)
    gradcam_filename = db.Column(db.String(255))
    gradcam_class = db.Column(db.String(40))
    is_demo = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    # 전문의 확정 의견
    confirmed_by = db.Column(db.Integer, db.ForeignKey("users.id"))
    confirmed_at = db.Column(db.DateTime)
    final_findings_json = db.Column(db.Text)  # 영상의학과가 최종 채택한 질환
    radiologist_note = db.Column(db.Text)
    severity = db.Column(db.String(10))  # mild / moderate / severe / critical

    confirmer = db.relationship("User", foreign_keys=[confirmed_by])

    @property
    def predictions(self) -> dict:
        return json.loads(self.predictions_json)

    @property
    def positive_findings(self) -> list:
        return json.loads(self.positive_findings_json)

    @property
    def final_findings(self) -> list:
        return json.loads(self.final_findings_json) if self.final_findings_json else []

    @property
    def ranked(self) -> list:
        return sorted(self.predictions.items(), key=lambda kv: kv[1], reverse=True)
