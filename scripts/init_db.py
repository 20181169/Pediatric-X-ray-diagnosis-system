"""
DB 초기화 + 시연용 시드 데이터 생성.

  python scripts/init_db.py --reset --seed

옵션:
  --reset : 기존 DB 삭제 후 재생성
  --seed  : 데모용 계정/환자/검사 자동 생성
"""

import _bootstrap  # noqa: F401

import argparse
import os
import random
from datetime import date, datetime, timedelta

from src.web.app import create_app
from src.web.config import Config
from src.web.extensions import db
from src.web.models import Patient, Study, User


DEMO_USERS = [
    {"email": "medic@demo.kr",  "password": "demopass123",
     "name": "김응급",  "role": "paramedic",
     "affiliation": "○○소방서 119구급대"},
    {"email": "doctor@demo.kr", "password": "demopass123",
     "name": "박임상",  "role": "clinician",
     "affiliation": "○○보건의료센터", "license_no": "MD-12345"},
    {"email": "rad@demo.kr",    "password": "demopass123",
     "name": "이영상",  "role": "radiologist",
     "affiliation": "고려대학교 안암병원 영상의학과", "license_no": "MD-99001"},
    {"email": "admin@demo.kr",  "password": "demopass123",
     "name": "관리자",  "role": "admin", "affiliation": "운영팀"},
]

DEMO_PATIENTS = [
    ("PED-2026-0001", "김민준", "M", date(2020, 3, 12)),
    ("PED-2026-0002", "이서윤", "F", date(2018, 7, 1)),
    ("PED-2026-0003", "박지호", "M", date(2022, 11, 24)),
    ("PED-2026-0004", "최하은", "F", date(2019, 5, 30)),
]


def reset_db(db_path: str):
    if os.path.isfile(db_path):
        os.remove(db_path)
        print(f"[reset] {db_path} 삭제")


def seed(app):
    with app.app_context():
        # 계정
        for u in DEMO_USERS:
            if User.query.filter_by(email=u["email"]).first():
                continue
            user = User(
                email=u["email"], name=u["name"], role=u["role"],
                affiliation=u.get("affiliation"), license_no=u.get("license_no"),
            )
            user.set_password(u["password"])
            db.session.add(user)
        db.session.commit()

        medic = User.query.filter_by(email="medic@demo.kr").first()

        # 환자
        for code, name, sex, bd in DEMO_PATIENTS:
            if Patient.query.filter_by(patient_code=code).first():
                continue
            db.session.add(Patient(
                patient_code=code, name=name, sex=sex, birth_date=bd,
                guardian_phone="010-0000-0000", notes="시연용 가상 환자",
                created_by=medic.id,
            ))
        db.session.commit()

        print("[seed] 데모 계정 / 환자 생성 완료")
        print("       계정: medic@demo.kr / doctor@demo.kr / rad@demo.kr / admin@demo.kr")
        print("       비밀번호: demopass123")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--seed", action="store_true")
    args = parser.parse_args()

    app = create_app()
    db_uri = app.config["SQLALCHEMY_DATABASE_URI"]
    db_path = db_uri.replace("sqlite:///", "")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    if args.reset:
        reset_db(db_path)

    with app.app_context():
        db.create_all()
        print(f"[db] 테이블 생성 → {db_path}")

    if args.seed:
        seed(app)


if __name__ == "__main__":
    main()
