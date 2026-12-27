"""读取 LayerMind 题目，给模型回复评分并汇总结果。"""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "dataset"
INDEX = json.loads((DATA / "index.json").read_bytes())["items"]
ITEMS = {q["id"]: q for q in INDEX}


def question(item_id):
    """按两位题号读取中文题面和依次排列的 PNG 路径。"""
    item = ITEMS[item_id]
    text = (DATA / item["instruction"]).read_text(encoding="utf-8")
    return text, [DATA / name for name in item["images"]]


def evaluate(item_id, response):
    """给单题评分。传入回复原文，评分器会保留数值精度并检查重复键。"""
    from .scoring import grade
    ref = DATA / "references" / ITEMS[item_id]["id"]
    scene = json.loads((ref / "scene.json").read_bytes())
    gold = json.loads((ref / "gold.json").read_bytes())
    if scene["item"] != int(item_id):
        raise ValueError(f"{item_id} 场景编号不匹配")
    return grade(scene, gold, response)


def summarize(reports):
    """列出缺题，收齐 40 题后计算平均分和完整通过率。"""
    missing = sorted(ITEMS.keys() - reports.keys())
    if reports.keys() - ITEMS.keys():
        raise ValueError("存在未知题号")
    summary = dict(scored=len(reports), missing=missing, mean_score=None, pass_rate=None)
    if not missing:
        from statistics import mean
        summary.update(mean_score=mean(r["score"] for r in reports.values()),
                       pass_rate=mean(int(r["passed"]) for r in reports.values()))
    return summary
