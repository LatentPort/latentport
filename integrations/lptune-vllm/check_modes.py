"""Pinned vLLM request rendering and GPU fixture check. No model weights needed.

Run in the worker image with the verified Qwen4 tokenizer at /tokenizer.
"""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import torch
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.renderers.qwen4 import Qwen4Renderer

from lptune_vllm import THINKING_MODES, openai_chat_options
from lptune_vllm.bundle import ADAPTER, BASE, DIGEST, resolve
from lptune_vllm.operator import Operator, first_decode


def main():
    directory = Path("/tokenizer")
    for file, digest in {
        "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
        "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
        "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
        "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    }.items():
        if hashlib.sha256((directory/file).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unexpected tokenizer asset {file}")
    sys.path.insert(0, "/")
    from tokenizer.tokenization_qwen4 import Qwen4Tokenizer

    tokenizer = Qwen4Tokenizer.from_pretrained(str(directory), local_files_only=True)
    renderer = NS(get_tokenizer=lambda: tokenizer)
    messages = [{"role": "user", "content": "Explain why a package lockfile helps reproducible builds."}]
    op = Operator({"path": resolve(ADAPTER, offline=True), "sha256": DIGEST}, "cuda:0")
    states = torch.randn(30, 2, 32, 128, 128, device="cuda")
    initial = states.clone()
    s = initial[:, 1]
    expected = s + .07 * (op.b + op.g.unsqueeze(2) * (s / ((s*s).mean(-2, keepdim=True) + 1e-12).sqrt()))
    views = [(0, layer) for layer in states]
    table = (torch.tensor([[1]], device="cuda"),)
    edited = set()
    results = []
    for mode in (None, *THINKING_MODES):
        req = ChatCompletionRequest(model=BASE, messages=messages, **openai_chat_options(mode))
        params = req.build_chat_params(None, "auto")
        prompt = Qwen4Renderer._apply_chat_template(renderer, messages, params)
        target = tokenizer.apply_chat_template(messages, reasoning_effort=mode or "high",
                                               tokenize=True, add_generation_prompt=True)
        assert prompt == target, mode
        n = len(prompt)
        batch = NS(num_reqs=1, req_ids=["request"], idx_mapping_np=[0], num_scheduled_tokens=[1])
        cached = NS(prompt_len=NS(np=[n]), prefill_len=NS(np=[n]), num_computed_tokens_np=[n-1],
                    num_computed_tokens=NS(gpu=torch.tensor([n-1], device="cuda")))
        states.copy_(initial)
        assert not first_decode(batch, cached, edited)
        cached.num_computed_tokens_np[0] = n
        cached.num_computed_tokens.gpu[0] = n
        assert first_decode(batch, cached, edited)
        op.apply(views, table)
        edited.add("request")
        assert not first_decode(batch, cached, edited)
        edited.clear()
        torch.testing.assert_close(states[:, 1], expected, atol=2e-7, rtol=2e-6)
        assert torch.equal(states[:, 0], initial[:, 0])
        results.append(dict(mode=mode or "default", prompt_tokens=n, native_ids_match=True,
                            fixture_layers=30, edits=1))
    print(json.dumps(results))


if __name__ == "__main__":
    main()
