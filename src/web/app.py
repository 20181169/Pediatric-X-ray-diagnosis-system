"""Flask 앱 팩토리."""

import os

from flask import Flask

from .ai_service import AIService
from .config import Config
from .extensions import db, login_manager
from .models import User


def create_app(config_object=Config) -> Flask:
    app = Flask(
        __name__,
        instance_relative_config=False,
        template_folder="templates",
        static_folder="static",
    )
    app.config.from_object(config_object)

    os.makedirs(os.path.dirname(app.config["SQLALCHEMY_DATABASE_URI"].replace("sqlite:///", "")),
                exist_ok=True)
    os.makedirs(app.config["UPLOAD_DIR"], exist_ok=True)
    os.makedirs(app.config["GRADCAM_DIR"], exist_ok=True)

    db.init_app(app)
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id):
        return User.query.get(int(user_id))

    # AI 서비스는 앱 단위로 단일 인스턴스
    app.extensions["ai_service"] = AIService(ckpt_path=app.config["CLASSIFIER_CKPT"])

    # 블루프린트 등록
    from .views.auth import auth_bp
    from .views.main import main_bp
    from .views.patients import patients_bp
    from .views.studies import studies_bp
    from .views.api import api_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(patients_bp, url_prefix="/patients")
    app.register_blueprint(studies_bp, url_prefix="/studies")
    app.register_blueprint(api_bp, url_prefix="/api")

    # Jinja 필터
    @app.template_filter("pct")
    def pct(v):
        try:
            return f"{float(v) * 100:.1f}%"
        except (TypeError, ValueError):
            return "-"

    @app.template_filter("dt")
    def dt(v, fmt="%Y-%m-%d %H:%M"):
        return v.strftime(fmt) if v else "-"

    @app.context_processor
    def inject_globals():
        return {"AI_DEMO_MODE": app.extensions["ai_service"].demo}

    return app
