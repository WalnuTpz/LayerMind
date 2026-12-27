"""通过兼容 Chat Completions 的多模态接口，单轮作答一道题。"""
import argparse
import base64
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from evaluation import ITEMS, question


def message(item):
    instruction, images = question(item)
    content = [{"type": "text", "text": instruction}]
    for image in images:
        data = base64.b64encode(image.read_bytes()).decode("ascii")
        url = "data:image/png;base64," + data
        content.append({"type": "image_url", "image_url": {"url": url, "detail": "high"}})
    return {"role": "user", "content": content}


def predict(item, endpoint, model, attempts):
    url = urlsplit(endpoint)
    if not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("请填写完整接口地址，密钥通过 LAYERMIND_API_KEY 提供")
    if url.scheme == "https":
        connection = http.client.HTTPSConnection
    elif url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}:
        connection = http.client.HTTPConnection
    else:
        raise ValueError("远程接口请使用 HTTPS，本机接口可用 HTTP")

    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("LAYERMIND_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    body = json.dumps({"model": model, "messages": [message(item)]}).encode("utf-8")
    request_id = sha256(endpoint.encode() + b"\n" + body).hexdigest()
    retry = attempts.exists()
    if retry:
        records = [json.loads(line) for line in attempts.read_text(encoding="utf-8").splitlines()]
        if len(records) != 1 or records[0]["finish_reason"] != "length":
            raise ValueError("本题已补测")
        if records[0]["request_id"] != request_id:
            raise ValueError("补测须使用原题、原模型和原接口")
    client = connection(url.hostname, url.port, timeout=600)
    try:
        client.request("POST", url.path or "/", body, headers)
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"接口返回 HTTP {response.status}")
        data = json.load(response)
        choice = data["choices"][0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise ValueError("接口未返回有效消息")
        finish = choice.get("finish_reason")
        reply = choice["message"].get("content")
        if finish in ("content_filter", "tool_calls", "function_call"):
            raise ValueError("接口未返回有效的单轮答卷")
        if finish != "length" and not isinstance(reply, str):
            raise ValueError("接口未返回文本答卷")
    finally:
        client.close()

    if finish == "length" or retry:
        attempts.parent.mkdir(parents=True, exist_ok=True)
        record = dict(request_id=request_id, finish_reason=finish, content=reply, usage=data.get("usage"))
        with attempts.open("a" if retry else "x", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
    if finish == "length":
        if not retry:
            raise ValueError("达到生成上限，请重新运行同一条命令补测一次")
        print("两次均达到生成上限，本题计一次零分")
        return "null"
    return reply


def main(argv=None):
    cli = argparse.ArgumentParser(prog="python -m examples.predict", description=__doc__)
    cli.add_argument("item", choices=ITEMS, metavar="题号", help="两位题号，如 21")
    cli.add_argument("--endpoint", required=True, help="完整的 Chat Completions 接口地址")
    cli.add_argument("--model", required=True, help="模型名称")
    cli.add_argument("--output-dir", type=Path, default=Path("predictions"), help="答卷目录")
    args = cli.parse_args(argv)
    target = args.output_dir / f"{args.item}.json"
    if target.exists():
        cli.error(f"{target} 已存在，请用 --output-dir 指定其他目录")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        attempts = target.parent / ".attempts" / f"{args.item}.jsonl"
        reply = predict(args.item, args.endpoint, args.model, attempts)
        with target.open("xb") as output:
            output.write(reply.encode("utf-8"))
    except (OSError, http.client.HTTPException, ValueError) as exc:
        cli.error(str(exc))
    except (KeyError, IndexError, TypeError):
        cli.error("接口响应缺少 choices[0].message.content")
    print(target)


if __name__ == "__main__":
    main()
