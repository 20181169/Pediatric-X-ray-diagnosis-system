"""
AI 추론 서비스 계층.

- 학습된 분류기 체크포인트가 존재하면 실제 모델로 추론
- 없으면 'demo 모드' 로 합성 확률을 반환 (서비스 시연/UI 테스트 용)
"""

import os
import random
import time
from typing import Dict, Optional, Tuple

import numpy as np

from src.data import DISEASE_LABELS


class AIService:
    def __init__(self, ckpt_path: Optional[str]):
        self.ckpt_path = ckpt_path
        self.engine = None
        self.demo = True
        self._try_load()

    def _try_load(self):
        if not self.ckpt_path or not os.path.isfile(self.ckpt_path):
            print(f"[AI] 체크포인트가 없어 demo 모드로 동작합니다: {self.ckpt_path}")
            return
        try:
            from src.classifier import XrayDiagnosticEngine
            self.engine = XrayDiagnosticEngine(ckpt_path=self.ckpt_path)
            self.demo = False
            print(f"[AI] 체크포인트 로드 완료: {self.ckpt_path}")
        except Exception as e:  # pragma: no cover
            print(f"[AI] 로드 실패 → demo 모드: {e}")

    # ----------------------------- 추론 ----------------------------- #

    def predict(self, image_path: str, threshold: float = 0.5) -> Tuple[Dict, int]:
        t0 = time.time()
        if self.engine:
            preds = self.engine.predict(image_path, threshold=threshold)
            result = {k: float(v["prob"]) for k, v in preds.items()}
        else:
            result = self._demo_predict(image_path)
        elapsed_ms = int((time.time() - t0) * 1000)
        return result, elapsed_ms

    def gradcam(self, image_path: str, class_name: str, save_to: str) -> Tuple[str, float]:
        """Grad-CAM heatmap 을 PNG 로 저장 후 (저장경로, prob) 반환."""
        if class_name not in DISEASE_LABELS:
            raise ValueError(f"알 수 없는 클래스: {class_name}")
        idx = DISEASE_LABELS.index(class_name)

        if self.engine:
            cam, prob = self.engine.gradcam(image_path, class_index=idx)
        else:
            cam, prob = self._demo_gradcam(image_path)

        self._save_overlay(image_path, cam, save_to)
        return save_to, float(prob)

    # ------------------------- demo 모드 ------------------------- #

    def _demo_predict(self, image_path: str) -> Dict[str, float]:
        # 파일명을 시드로 사용 → 같은 이미지엔 같은 결과
        seed = abs(hash(os.path.basename(image_path))) % (2 ** 31)
        rng = random.Random(seed)
        probs = {}
        # 1~3 개 질환에만 높은 확률을 배정
        positives = rng.sample(DISEASE_LABELS, k=rng.randint(1, 3))
        for name in DISEASE_LABELS:
            if name in positives:
                probs[name] = round(rng.uniform(0.55, 0.95), 4)
            else:
                probs[name] = round(rng.uniform(0.02, 0.35), 4)
        return probs

    def _demo_gradcam(self, image_path: str):
        from PIL import Image

        img = Image.open(image_path).convert("L")
        w, h = img.size
        # 무작위 중심의 가우시안 heatmap 생성
        seed = abs(hash(os.path.basename(image_path) + "cam")) % (2 ** 31)
        rng = np.random.default_rng(seed)
        cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
        ys, xs = np.mgrid[0:h, 0:w]
        sigma = min(w, h) * 0.15
        cam = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        prob = rng.uniform(0.6, 0.9)
        return cam, float(prob)

    def _save_overlay(self, image_path: str, cam: np.ndarray, save_to: str):
        from PIL import Image

        img = Image.open(image_path).convert("L").resize((cam.shape[1], cam.shape[0]))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        heat = (cam * 255).astype(np.uint8)
        base = (arr * 255).astype(np.uint8)
        rgb = np.stack([
            np.clip(base.astype(np.int32) + heat.astype(np.int32) // 2, 0, 255).astype(np.uint8),
            np.clip(base.astype(np.int32) - heat.astype(np.int32) // 4, 0, 255).astype(np.uint8),
            np.clip(base.astype(np.int32) - heat.astype(np.int32) // 4, 0, 255).astype(np.uint8),
        ], axis=-1)
        os.makedirs(os.path.dirname(save_to), exist_ok=True)
        Image.fromarray(rgb).save(save_to, format="PNG")
