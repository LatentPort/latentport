"""Probe one isolated, LPTune-enabled llama-server across Qwen4's native effort levels."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def probe(url, log):
    def post(endpoint, data):
        req = Request(url.rstrip("/") + endpoint, json.dumps(data).encode(),
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=120) as response:
            return json.load(response)

    def edits():
        return log.read_bytes().count(b"LPTune-Qwen4-35b-Efficient applied slot=0 layers=30")

    if b"LPTune-Qwen4-35b-Efficient verified" not in log.read_bytes():
        raise RuntimeError("Expected a single-slot LPTune server log")
    results = []
    for requested in (None, "off", "none", "low", "high", "xhigh"):
        effort = "off" if requested == "none" else requested or "high"
        data = dict(model="qwen4", temperature=0, seed=171,
                    messages=[dict(role="user", content="Explain why a package lockfile helps reproducible builds.")])
        if requested is not None:
            data["reasoning_effort"] = requested
        prompt = post("/apply-template", data)["prompt"]
        assert f"Reasoning effort is set to {effort}." in prompt, (requested, prompt)
        assert prompt.endswith("<think></think>" if effort == "off" else "<think>"), prompt
        before = edits()
        # These are boundary tests only. The one-token request cannot consume its first sample.
        for limit in (1, 8):
            response = post("/v1/chat/completions", dict(data, max_tokens=limit))
            assert response["usage"]["completion_tokens"] == limit
            assert edits() - before == int(limit > 1), (requested, limit, edits() - before)
        results.append(dict(requested=requested, effective=effort, early_stop_edits=0,
                            continuing_turn_edits=1, layers=30))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("url")
    cli.add_argument("log", type=Path)
    args = cli.parse_args()
    print(json.dumps(probe(args.url, args.log), indent=2))
