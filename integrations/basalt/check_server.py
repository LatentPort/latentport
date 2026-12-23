"""Exercise a dedicated, idle LPTune Basalt server. No generated code is executed."""
import argparse
import json
from pathlib import Path
import time
import urllib.request


def check(port, log, zero):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def count():
        if log is None or not log.exists():
            return 0
        return log.read_bytes().count(b"applied slot=")

    def request(prompt, effort, stream=False, **options):
        data = dict(model="qwen4", messages=[{"role": "user", "content": prompt}],
                    temperature=0, seed=51793, reasoning_effort=effort, stream=stream, **options)
        req = urllib.request.Request(url, json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        before = count()
        with http.open(req, timeout=240) as response:
            if stream:
                text, finish, done = [], None, False
                for raw in response:
                    if not raw.startswith(b"data:"):
                        continue
                    payload = raw[5:].strip()
                    if payload == b"[DONE]":
                        done = True
                        break
                    for part in json.loads(payload)["choices"]:
                        text.append(part.get("delta", {}).get("content") or "")
                        finish = part.get("finish_reason") or finish
                if not done or not "".join(text).strip() or finish != "stop":
                    raise RuntimeError("Incomplete streaming response")
                result = None
            else:
                result = json.load(response)
        if log:
            expected = 0 if zero or options.get("max_tokens") == 1 else 1
            deadline = time.monotonic() + 2
            while count() - before < expected and time.monotonic() < deadline:
                time.sleep(0.04)
            if count() - before != expected:
                raise RuntimeError(f"Expected {expected} edits, saw {count() - before}")
        return result

    question = ("In a Python API client, requests.get(url).json() sometimes fails on a 204 response. "
                "Show a short, safe fix that handles HTTP errors and keeps the empty response "
                "distinct from an empty JSON object.")
    for effort in ("none", "low", "high", "xhigh"):
        first = request(question, effort, max_tokens=1)
        if first["usage"]["completion_tokens"] != 1:
            raise RuntimeError("Expected exactly one generated token")
        full = request(question, effort)
        choice = full["choices"][0]
        if choice["finish_reason"] != "stop" or not (choice["message"].get("content") or "").strip():
            raise RuntimeError(f"Missing complete answer at {effort}")
        print(effort, "clean stop")
    request(question, "low", stream=True)
    print("Streaming complete")
    spec = dict(name="get_issue", description="Look up a GitHub issue.",
                parameters={"type": "object", "properties": {"repository": {"type": "string"},
                            "number": {"type": "integer"}}, "required": ["repository", "number"]})
    tools = [{"type": "function", "function": spec}]
    reply = request("Use the repository tool to look up issue 947 in latentport/runtime. "
                    "Do not guess the result.", "low", tools=tools, tool_choice="auto")
    calls = reply["choices"][0]["message"].get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "get_issue":
        raise RuntimeError("Expected one get_issue tool call")
    if json.loads(calls[0]["function"]["arguments"]) != {"repository": "latentport/runtime", "number": 947}:
        raise RuntimeError("Wrong tool arguments")
    if log and not log.is_file():
        raise RuntimeError("Missing engine log")
    print("Tool call and arguments verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--engine-log", type=Path)
    parser.add_argument("--zero", action="store_true")
    args = parser.parse_args()
    check(args.port, args.engine_log, args.zero)
