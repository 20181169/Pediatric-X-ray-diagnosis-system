"""환자 등록 / 조회."""

from datetime import datetime

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from ..extensions import db
from ..models import Patient


patients_bp = Blueprint("patients", __name__)


@patients_bp.route("/")
@login_required
def index():
    q = request.args.get("q", "").strip()
    query = Patient.query
    if q:
        like = f"%{q}%"
        query = query.filter((Patient.name.ilike(like)) | (Patient.patient_code.ilike(like)))
    patients = query.order_by(Patient.created_at.desc()).limit(200).all()
    return render_template("patients/list.html", patients=patients, q=q)


@patients_bp.route("/new", methods=["GET", "POST"])
@login_required
def new():
    if request.method == "POST":
        code = request.form.get("patient_code", "").strip()
        name = request.form.get("name", "").strip()
        sex = request.form.get("sex") or None
        birth_date = request.form.get("birth_date") or None
        phone = request.form.get("guardian_phone", "").strip()
        notes = request.form.get("notes", "").strip()

        errors = []
        if not code:
            errors.append("환자코드를 입력해주세요.")
        if not name:
            errors.append("이름을 입력해주세요.")
        if Patient.query.filter_by(patient_code=code).first():
            errors.append("이미 존재하는 환자코드입니다.")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("patients/new.html", form=request.form), 400

        patient = Patient(
            patient_code=code,
            name=name,
            sex=sex,
            birth_date=datetime.strptime(birth_date, "%Y-%m-%d").date() if birth_date else None,
            guardian_phone=phone,
            notes=notes,
            created_by=current_user.id,
        )
        db.session.add(patient)
        db.session.commit()
        flash("환자 정보가 등록되었습니다.", "success")
        return redirect(url_for("patients.detail", patient_id=patient.id))

    return render_template("patients/new.html", form={})


@patients_bp.route("/<int:patient_id>")
@login_required
def detail(patient_id):
    patient = Patient.query.get_or_404(patient_id)
    return render_template("patients/detail.html", patient=patient)
