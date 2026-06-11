"""대시보드 / 홈."""

from datetime import datetime, timedelta

from flask import Blueprint, redirect, render_template, url_for
from flask_login import current_user, login_required
from sqlalchemy import func

from ..extensions import db
from ..models import Diagnosis, Patient, Study


main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    return redirect(url_for("auth.login"))


@main_bp.route("/dashboard")
@login_required
def dashboard():
    since = datetime.utcnow() - timedelta(days=7)

    stats = {
        "patients_total": Patient.query.count(),
        "studies_total": Study.query.count(),
        "studies_7d": Study.query.filter(Study.captured_at >= since).count(),
        "pending_review": Study.query.filter(Study.status.in_(("ai_analyzed", "under_review"))).count(),
        "confirmed_7d": Study.query.filter(
            Study.status == "confirmed", Study.captured_at >= since
        ).count(),
    }

    # 본인이 업로드한 검사 (응급구조사/임상의 관점)
    my_studies = (
        Study.query.filter_by(uploader_id=current_user.id)
        .order_by(Study.captured_at.desc())
        .limit(8)
        .all()
    )

    # 검토 대기열 (영상의학과 관점)
    review_queue = (
        Study.query.filter(Study.status.in_(("ai_analyzed", "under_review")))
        .order_by(Study.captured_at.desc())
        .limit(8)
        .all()
    )

    # 질환별 누적 양성 건수 (최근 30일)
    since30 = datetime.utcnow() - timedelta(days=30)
    finding_counts = []
    diagnoses = (
        Diagnosis.query.join(Study)
        .filter(Study.captured_at >= since30)
        .all()
    )
    bucket = {}
    for d in diagnoses:
        for f in d.positive_findings:
            bucket[f] = bucket.get(f, 0) + 1
    finding_counts = sorted(bucket.items(), key=lambda kv: kv[1], reverse=True)[:8]

    return render_template(
        "dashboard.html",
        stats=stats,
        my_studies=my_studies,
        review_queue=review_queue,
        finding_counts=finding_counts,
    )
