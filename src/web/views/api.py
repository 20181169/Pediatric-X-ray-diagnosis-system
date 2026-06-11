"""
JSON API.

웹 페이지가 fetch 로 호출하거나, 외부 시스템(EMR/구급차 단말)에서
직접 연동할 때 사용. 모든 엔드포인트는 로그인 세션을 요구한다.
"""

import os
import uuid

from flask import Blueprint, current_app, jsonify, request
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename


api_bp = Blueprint("api", __name__)


@api_bp.route("/healthz")
def healthz():
    ai = current_app.extensions["ai_service"]
    return jsonify({
        "status": "ok",
        "mode": "demo" if ai.demo else "production",
    })


@api_bp.route("/inference", methods=["POST"])
@login_required
def inference():
    """
    임시 추론 (DB 저장 X) - 업로드 폼에서 미리보기 용도.
    실제 검사 등록은 POST /studies/new 를 사용.
    """
    file = request.files.get("image")
    if not file or file.filename == "":
        return jsonify({"error": "이미지가 필요합니다."}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower()
    fname = f"tmp_{uuid.uuid4().hex}.{ext}"
    fname = secure_filename(fname)
    save_path = os.path.join(current_app.config["UPLOAD_DIR"], fname)
    file.save(save_path)

    ai = current_app.extensions["ai_service"]
    threshold = float(request.form.get("threshold", current_app.config["DEFAULT_THRESHOLD"]))
    probs, ms = ai.predict(save_path, threshold=threshold)
    positives = sorted([k for k, v in probs.items() if v >= threshold])
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)

    return jsonify({
        "mode": "demo" if ai.demo else "production",
        "elapsed_ms": ms,
        "threshold": threshold,
        "probabilities": probs,
        "ranked": [{"name": k, "prob": v} for k, v in ranked],
        "positives": positives,
        "preview_url": f"/studies/image/{fname}",
        "uploaded_by": current_user.email,
    })
