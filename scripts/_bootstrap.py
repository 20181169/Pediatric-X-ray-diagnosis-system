"""scripts/ 에서 `src.*` 패키지 임포트가 가능하도록 프로젝트 루트를 sys.path 에 추가."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
