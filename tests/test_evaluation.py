"""在本机复核正式卷输入、参考解、部分分和等价解。"""
import json
import unittest

from evaluation import DATA, INDEX, ITEMS, evaluate, question, summarize


def reference(item):
    gold = json.loads((DATA / "references" / item / "gold.json").read_bytes())
    return {key: gold[key] for key in ("answer", "evidence")}


class EvaluationTests(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual([q["id"] for q in INDEX], [f"{n:02}" for n in range(1, 41)])
        count = 0
        for item in ITEMS:
            text, images = question(item)
            self.assertIn("## 输出格式", text)
            self.assertEqual(images, sorted((DATA / "questions" / item).glob("*.png")))
            for path in images:
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            count += len(images)
        self.assertEqual(count, 229)

    def test_reference_and_summary(self):
        reports = {}
        for item in ITEMS:
            with self.subTest(item=item):
                report = evaluate(item, json.dumps(reference(item)))
                self.assertTrue(report["passed"])
                self.assertEqual(report["score"], 1)
                reports[item] = report
        self.assertEqual(summarize(reports)["pass_rate"], 1)
        reports.pop("01")
        self.assertIsNone(summarize(reports)["pass_rate"])

    def test_partial_and_invalid(self):
        response = reference("01")
        response["evidence"] = {}
        self.assertEqual(evaluate("01", response)["score"], 0.5)
        for raw in ("", "[]", '{"answer":{}, "answer":{}, "evidence":{}}'):
            self.assertEqual(evaluate("01", raw)["score"], 0)

    def test_equivalent_swaps(self):
        response = reference("21")
        swaps = response["evidence"]["swaps"]
        swaps[0].reverse()
        self.assertNotEqual(response, reference("21"))
        self.assertTrue(evaluate("21", response)["passed"])
