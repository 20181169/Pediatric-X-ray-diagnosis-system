"""앱 설정. 환경변수로 비밀키/체크포인트 경로 등을 주입할 수 있다."""

import os


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "change-me-in-production")
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL",
        f"sqlite:///{os.path.join(BASE_DIR, 'instance', 'app.db')}",
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    UPLOAD_DIR = os.path.join(BASE_DIR, "uploads", "xray")
    GRADCAM_DIR = os.path.join(BASE_DIR, "uploads", "gradcam")
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "dcm"}
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50MB

    # 분류기 체크포인트 (없으면 demo 모드로 동작)
    CLASSIFIER_CKPT = os.environ.get(
        "CLASSIFIER_CKPT",
        os.path.join(BASE_DIR, "outputs", "classifier", "best.pt"),
    )

    DEFAULT_THRESHOLD = float(os.environ.get("DEFAULT_THRESHOLD", "0.5"))
