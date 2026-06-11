"""검사(Study) 라우트: 업로드 → AI 추론 → 전문의 확정 → 리포트."""

import json
import os
import uuid
from datetime import datetime

from flask import (Blueprint, abort, current_app, flash, redirect, render_template,
                   request, send_from_directory, url_for)
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from src.data import DISEASE_LABELS

from ..extensions import db
from ..models import Diagnosis, Patient, Study


studies_bp = Blueprint("studies", __name__)


def _allowed(filename: str) -> bool:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


@studies_bp.route("/")
@login_required
def index():
    status = request.args.get("status")
    query = Study.query
    if status:
        query = query.filter_by(status=status)
    studies = query.order_by(Study.captured_at.desc()).limit(200).all()
    return render_template("studies/list.html", studies=studies, status=status)


@studies_bp.route("/new", methods=["GET", "POST"])
@login_required
def new():
    patient_id = request.args.get("patient_id", type=int)
    patient = Patient.query.get(patient_id) if patient_id else None

    if request.method == "POST":
        pid = request.form.get("patient_id", type=int)
        patient = Patient.query.get(pid) if pid else None
        if not patient:
            flash("환자를 먼저 선택해주세요.", "danger")
            return redirect(url_for("patients.index"))

        file = request.files.get("image")
        if not file or file.filename == "":
            flash("X-ray 이미지를 선택해주세요.", "danger")
            return redirect(request.url)
        if not _allowed(file.filename):
            flash("허용되지 않은 파일 형식입니다.", "danger")
            return redirect(request.url)

        ext = file.filename.rsplit(".", 1)[-1].lower()
        fname = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}.{ext}"
        fname = secure_filename(fname)
        save_path = os.path.join(current_app.config["UPLOAD_DIR"], fname)
        file.save(save_path)

        study = Study(
            patient_id=patient.id,
            uploader_id=current_user.id,
            image_filename=fname,
            location=request.form.get("location", "").strip(),
            clinical_note=request.form.get("clinical_note", "").strip(),
            status="uploaded",
        )
        db.session.add(study)
        db.session.commit()

        # 즉시 AI 분석 수행
        _run_inference(study)

        return redirect(url_for("studies.detail", study_id=study.id))

    patients = Patient.query.order_by(Patient.created_at.desc()).limit(50).all()
    return render_template("studies/new.html", patient=patient, patients=patients)


def _run_inference(study: Study):
    ai = current_app.extensions["ai_service"]
    threshold = current_app.config["DEFAULT_THRESHOLD"]
    image_path = os.path.join(current_app.config["UPLOAD_DIR"], study.image_filename)

    probs, ms = ai.predict(image_path, threshold=threshold)
    positives = [k for k, v in probs.items() if v >= threshold]
    top_name, top_prob = max(probs.items(), key=lambda kv: kv[1])

    # Grad-CAM 은 Top-1 클래스에 대해 자동 생성
    cam_name = f"cam_{study.id}_{top_name}.png"
    cam_path = os.path.join(current_app.config["GRADCAM_DIR"], cam_name)
    try:
        ai.gradcam(image_path, class_name=top_name, save_to=cam_path)
        cam_filename = cam_name
    except Exception as e:
        print(f"[GradCAM 실패] {e}")
        cam_filename = None

    diag = Diagnosis(
        study_id=study.id,
        predictions_json=json.dumps(probs),
        positive_findings_json=json.dumps(positives),
        top_finding=top_name,
        top_prob=top_prob,
        threshold=threshold,
        inference_ms=ms,
        gradcam_filename=cam_filename,
        gradcam_class=top_name if cam_filename else None,
        is_demo=ai.demo,
    )
    study.status = "ai_analyzed"
    db.session.add(diag)
    db.session.commit()


@studies_bp.route("/<int:study_id>")
@login_required
def detail(study_id):
    study = Study.query.get_or_404(study_id)
    return render_template("studies/detail.html",
                           study=study, labels=DISEASE_LABELS)


@studies_bp.route("/<int:study_id>/rerun_cam", methods=["POST"])
@login_required
def rerun_cam(study_id):
    """다른 질환에 대한 Grad-CAM 을 새로 생성."""
    study = Study.query.get_or_404(study_id)
    cls_name = request.form.get("class")
    if cls_name not in DISEASE_LABELS:
        flash("올바른 질환을 선택해주세요.", "danger")
        return redirect(url_for("studies.detail", study_id=study_id))

    ai = current_app.extensions["ai_service"]
    image_path = os.path.join(current_app.config["UPLOAD_DIR"], study.image_filename)
    cam_name = f"cam_{study.id}_{cls_name}.png"
    cam_path = os.path.join(current_app.config["GRADCAM_DIR"], cam_name)
    ai.gradcam(image_path, class_name=cls_name, save_to=cam_path)

    study.diagnosis.gradcam_filename = cam_name
    study.diagnosis.gradcam_class = cls_name
    db.session.commit()
    return redirect(url_for("studies.detail", study_id=study_id))


@studies_bp.route("/<int:study_id>/confirm", methods=["POST"])
@login_required
def confirm(study_id):
    """영상의학과 전문의 최종 확정."""
    if not current_user.is_radiologist:
        flash("영상의학과 전문의만 확정할 수 있습니다.", "warning")
        return redirect(url_for("studies.detail", study_id=study_id))

    study = Study.query.get_or_404(study_id)
    if not study.diagnosis:
        abort(400)

    final = request.form.getlist("final_findings")
    note = request.form.get("radiologist_note", "").strip()
    severity = request.form.get("severity") or None

    diag = study.diagnosis
    diag.final_findings_json = json.dumps(final)
    diag.radiologist_note = note
    diag.severity = severity
    diag.confirmed_by = current_user.id
    diag.confirmed_at = datetime.utcnow()
    study.status = "confirmed"
    db.session.commit()
    flash("최종 판독 의견이 저장되었습니다.", "success")
    return redirect(url_for("studies.detail", study_id=study_id))


@studies_bp.route("/<int:study_id>/claim", methods=["POST"])
@login_required
def claim(study_id):
    """전문의가 '내가 검토 중' 으로 표시."""
    study = Study.query.get_or_404(study_id)
    if study.status == "ai_analyzed":
        study.status = "under_review"
        db.session.commit()
    return redirect(url_for("studies.detail", study_id=study_id))


@studies_bp.route("/<int:study_id>/report")
@login_required
def report(study_id):
    study = Study.query.get_or_404(study_id)
    return render_template("studies/report.html", study=study)


@studies_bp.route("/image/<path:filename>")
@login_required
def image(filename):
    return send_from_directory(current_app.config["UPLOAD_DIR"], filename)


@studies_bp.route("/gradcam/<path:filename>")
@login_required
def gradcam(filename):
    return send_from_directory(current_app.config["GRADCAM_DIR"], filename)
