"""로그인 / 회원가입 / 로그아웃."""

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from ..extensions import db
from ..models import ROLES, User


auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()
        if not user or not user.check_password(password):
            flash("이메일 또는 비밀번호가 올바르지 않습니다.", "danger")
            return render_template("auth/login.html"), 401
        if not user.is_active_flag:
            flash("비활성 계정입니다. 관리자에게 문의하세요.", "warning")
            return render_template("auth/login.html"), 403
        login_user(user, remember=True)
        flash(f"환영합니다, {user.name} {user.role_kor}님.", "success")
        next_url = request.args.get("next") or url_for("main.dashboard")
        return redirect(next_url)

    return render_template("auth/login.html")


@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        name = request.form.get("name", "").strip()
        role = request.form.get("role", "paramedic")
        affiliation = request.form.get("affiliation", "").strip()
        license_no = request.form.get("license_no", "").strip()

        errors = []
        if not email or "@" not in email:
            errors.append("올바른 이메일을 입력해주세요.")
        if len(password) < 8:
            errors.append("비밀번호는 8자 이상이어야 합니다.")
        if not name:
            errors.append("이름을 입력해주세요.")
        if role not in ROLES:
            errors.append("올바른 역할을 선택해주세요.")
        if User.query.filter_by(email=email).first():
            errors.append("이미 가입된 이메일입니다.")
        if role in ("clinician", "radiologist") and not license_no:
            errors.append("의료진 역할은 면허번호를 입력해야 합니다.")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("auth/signup.html", form=request.form, roles=ROLES), 400

        user = User(
            email=email, name=name, role=role,
            affiliation=affiliation, license_no=license_no,
        )
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        login_user(user)
        flash("회원가입이 완료되었습니다.", "success")
        return redirect(url_for("main.dashboard"))

    return render_template("auth/signup.html", form={}, roles=ROLES)


@auth_bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("로그아웃되었습니다.", "info")
    return redirect(url_for("auth.login"))
