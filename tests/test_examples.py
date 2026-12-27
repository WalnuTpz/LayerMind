"""离线核对示例答卷和模型请求。"""
import base64
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation import DATA, evaluate, question
from evaluation.__main__ import score_file
from examples import predict


class ExampleTests(unittest.TestCase):
    @patch("http.client.HTTPSConnection")
    def test_output_limit(self, connect):
        client = connect.return_value
        response = client.getresponse.return_value
        response.status = 200
        correct = (DATA.parent / "examples/prediction.json").read_text(encoding="utf-8")

        def respond(finish, content):
            choice = {"finish_reason": finish, "message": {"content": content}}
            response.read.return_value = json.dumps({"choices": [choice], "usage": {"total_tokens": 100}})

        for first, second, finish in [(None, "", "length"), ("", None, "length"),
                                      ('{"answer":', correct, "stop"), (None, "格式错误", "stop")]:
            with self.subTest(first=first, finish=finish), TemporaryDirectory() as folder:
                args = ["21", "--endpoint", "https://example.invalid/chat/completions",
                        "--output-dir", folder, "--model", "test"]
                target = Path(folder) / "21.json"
                client.reset_mock()
                respond("length", first)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    predict.main(args)
                self.assertFalse(target.exists())
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    predict.main(args[:-1] + ["other"])
                client.request.assert_called_once()

                respond(finish, second)
                with redirect_stdout(StringIO()):
                    predict.main(args)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    predict.main(args)
                self.assertEqual(client.request.call_count, 2)
                self.assertEqual(client.request.call_args_list[0], client.request.call_args_list[1])
                report = score_file("21", target)
                if finish == "length":
                    self.assertFalse(report["passed"])
                    self.assertEqual(report["score"], 0)
                    self.assertIn("达到生成上限，未给出最终作答", report["errors"])
                else:
                    self.assertEqual(target.read_text(encoding="utf-8"), second)
                    self.assertEqual(report, evaluate("21", second))

    @patch("http.client.HTTPSConnection")
    def test_technical_failure_is_missing(self, connect):
        response = connect.return_value.getresponse.return_value
        response.status = 503
        with TemporaryDirectory() as folder:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                predict.main(["21", "--model", "test", "--endpoint", "https://example.invalid/chat/completions",
                              "--output-dir", folder])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_reported_cost(self):
        raw = (DATA.parent / "examples/prediction.json").read_text(encoding="utf-8")
        self.assertTrue(evaluate("21", raw)["passed"])
        reply = json.loads(raw)
        reply["evidence"]["cost"] += 1
        report = evaluate("21", json.dumps(reply))
        self.assertTrue(report["main_correct"])
        self.assertFalse(report["evidence_correct"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["score"], 0.875)

    @patch.dict("os.environ", {"LAYERMIND_API_KEY": "test-key"})
    @patch("http.client.HTTPSConnection")
    def test_direct_request(self, connect):
        client = connect.return_value
        response = client.getresponse.return_value
        response.status = 200
        raw = "  保留回复原文，即使格式不正确。\r\n"
        response.read.return_value = json.dumps({"choices": [{"message": {"content": raw}}]})
        with TemporaryDirectory() as folder:
            args = ["21", "--endpoint", "https://example.invalid/chat/completions",
                    "--model", "test", "--output-dir", folder]
            with redirect_stdout(StringIO()):
                predict.main(args)
            self.assertEqual((Path(folder) / "21.json").read_bytes(), raw.encode())
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                predict.main(args)

        client.request.assert_called_once()
        method, path, body, headers = client.request.call_args.args
        self.assertEqual((method, path), ("POST", "/chat/completions"))
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        text, images = question("21")
        content = [{"type": "text", "text": text}]
        for image in images:
            data = base64.b64encode(image.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + data, "detail": "high"}})
        self.assertEqual(json.loads(body), {
            "model": "test", "messages": [{"role": "user", "content": content}]})
