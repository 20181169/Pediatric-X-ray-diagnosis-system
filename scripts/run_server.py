"""원격 진단 지원 서버 실행 엔트리."""

import _bootstrap  # noqa: F401

from src.remote.server import main


if __name__ == "__main__":
    main()
