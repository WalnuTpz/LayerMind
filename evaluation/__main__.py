"""读取 LayerMind 题目或在本地给答卷评分。"""
import argparse
import json
from pathlib import Path

from . import DATA, ITEMS, evaluate, question, summarize


def score_file(item, path):
    raw = path.read_text(encoding="utf-8")
    attempts = path.parent / ".attempts" / f"{item}.jsonl"
    if raw == "null" and attempts.is_file():
        records = [json.loads(line) for line in attempts.read_text(encoding="utf-8").splitlines()]
        if (len(records) == 2 and records[0]["request_id"] == records[1]["request_id"]
                and all(r["finish_reason"] == "length" for r in records)):
            from .scoring import result
            return result(False, 0, errors=["达到生成上限，未给出最终作答"])
    return evaluate(item, raw)


def main():
    cli = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    read = commands.add_parser("show", help="显示题面和图片路径")
    read.add_argument("item", choices=ITEMS, metavar="题号", help="两位题号，如 21")
    score = commands.add_parser("score", help="给一道题的回复评分")
    score.add_argument("item", choices=ITEMS, metavar="题号", help="两位题号，如 21")
    score.add_argument("file", type=Path, metavar="答卷文件", help="保存回复原文的文件，如 predictions/21.json")
    batch = commands.add_parser("batch", help="批量评分并汇总结果")
    batch.add_argument("folder", type=Path, metavar="答卷目录", help="按 01.json 至 40.json 命名，每题一份文件")
    args = cli.parse_args()

    if args.command == "show":
        text, images = question(args.item)
        result = dict(instruction=text, images=[p.relative_to(DATA.parent).as_posix() for p in images])
    elif args.command == "score":
        result = score_file(args.item, args.file)
    else:
        files = sorted(args.folder.glob("*.json"))
        if not files or any(p.stem not in ITEMS for p in files):
            cli.error("请将答卷按 01.json 至 40.json 命名，并传入所在目录，如 predictions/")
        reports = {p.stem: score_file(p.stem, p) for p in files}
        result = dict(summary=summarize(reports), items=reports)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
