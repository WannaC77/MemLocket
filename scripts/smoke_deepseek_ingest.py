r"""Optional real-API smoke test for Week 2 DeepSeek ingest.

Run only when DEEPSEEK_API_KEY is configured (or MEMLOCKET_LLM_API_KEY):
    $env:PYTHONUTF8="1"
    python scripts/smoke_deepseek_ingest.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from memlocket import MemLocket  # noqa: E402
from memlocket.core.llm import LLMConfig, OpenAICompatLLM  # noqa: E402
from memlocket.core.vector import HashTestEmbedder  # noqa: E402

TURNS = [
    "我长期偏爱清淡饮食，早餐固定燕麦和黑咖啡。",
    "今天中午和朋友吃了火锅，有点辣。",
    "我想清楚了：长期改成爱吃辣，尤其喜欢川菜。",
]


def main() -> int:
    if not (os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("MEMLOCKET_LLM_API_KEY")):
        print("SKIP: DEEPSEEK_API_KEY is not configured; real API smoke was not run.")
        return 0

    config = LLMConfig.from_env()
    config.model = os.environ.get("MEMLOCKET_LLM_MODEL", "deepseek-v4.1-flash")
    config.timeout_sec = max(30.0, config.timeout_sec)
    config.max_tokens = max(2048, config.max_tokens)
    llm = OpenAICompatLLM(config)

    with tempfile.TemporaryDirectory(prefix="memlocket-week2-smoke-") as temp_dir:
        db_path = Path(temp_dir) / "deepseek-smoke.db"
        with MemLocket(db_path, embedder=HashTestEmbedder()) as ml:
            for index, user_text in enumerate(TURNS, start=1):
                print(f"\n===== Turn {index} =====")
                print(f"USER: {user_text}")
                result = ml.ingest_turn(
                    user_text,
                    vault_id="life",
                    session_id="deepseek-smoke-session",
                    source_msg_id=f"smoke-{index}",
                    llm=llm,
                )
                print(result.model_dump_json(indent=2))

            pack = ml.pack("我的长期饮食偏好是什么？", vault_id="life")
            print("\n===== Final ContextPackReport =====")
            print(pack.report.model_dump_json(indent=2))
            print("\n===== Rendered Context =====")
            print(pack.rendered_context)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
