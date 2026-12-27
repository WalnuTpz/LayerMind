"""离线比较第 21 题的两份答卷。两者只差一个工时数值。"""
import json
from pathlib import Path

from evaluation import evaluate


def main():
    raw = Path(__file__).with_name("prediction.json").read_text(encoding="utf-8")
    original = evaluate("21", raw)
    changed = json.loads(raw)
    changed["evidence"]["cost"] += 1
    misreported = evaluate("21", json.dumps(changed))

    for label, report in [("参考解", original), ("工时多报 1", misreported)]:
        print(label, "主答案正确", report["main_correct"], "完整通过", report["passed"],
              "得分", report["score"])


if __name__ == "__main__":
    main()
