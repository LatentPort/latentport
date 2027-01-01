#!/usr/bin/env python3
"""Experimental local Qwen3.8-27B MLX path; no model downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gpu-is-free", action="store_true", required=True)
    parser.add_argument("--allow-local-unqualified-model", action="store_true", required=True,
                        help="Experimental local checkpoint; does not certify a model revision.")
    parser.add_argument("--max-tokens", type=int, default=12)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--panel", action="store_true", help="Run a small paired exact-answer synthetic coding panel.")
    mode.add_argument("--reasoning-panel", action="store_true", help="Run harder bounded thinking-mode cases.")
    args = parser.parse_args()
    ceiling = 512 if args.reasoning_panel else 32
    if not 1 <= args.max_tokens <= ceiling:
        raise SystemExit(f"This smoke test allows only 1–{ceiling} output tokens.")
    if not args.model.is_dir() or not args.adapter.is_dir():
        raise SystemExit("Both model and adapter must be existing local directories.")
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import ArraysCache
    from latentport.lptune.mlx_operator import MLXLPTune

    config_path = args.model / "config.json"
    raw = config_path.read_bytes()
    config = json.loads(raw)
    text = config.get("text_config", config)
    geometry = tuple(text.get(k) for k in ("hidden_size", "num_hidden_layers",
                         "linear_num_value_heads", "linear_key_head_dim",
                         "linear_value_head_dim", "full_attention_interval"))
    if config.get("model_type") != "qwen3_5" or geometry != (5120,64,48,128,128,4):
        raise SystemExit("This smoke test accepts only the dense Qwen3.8-compatible geometry.")
    if config.get("model_file") or config.get("auto_map"):
        raise SystemExit("Custom model code is unsupported.")
    if not mx.is_available(mx.gpu):
        raise SystemExit("Metal GPU unavailable.")
    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(32 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)
    start = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(args.model), trust_remote_code=False,
                                   tokenizer_config={"trust_remote_code":False})
    load_s = time.perf_counter() - start
    adapter = MLXLPTune(args.adapter, dense=True)
    expected_layers = tuple(i for i in range(64) if i % 4 != 3)
    if adapter.layers != expected_layers:
        raise RuntimeError("Incompatible adapter layers.")
    def tokenize_prompt(text):
        prompt = tokenizer.apply_chat_template([{"role":"user","content":text}],
                                               add_generation_prompt=True, tokenize=True, enable_thinking=args.reasoning_panel)
        ids = mx.array(prompt)
        if ids.ndim != 1 or not 1 <= ids.size <= 512:
            raise ValueError("Unexpected prompt geometry.")
        return ids
    eos = set(tokenizer.eos_token_ids)
    def run(tuned, ids):
        cache = model.make_cache()
        actual_layers = tuple(i for i,c in enumerate(cache) if type(c) is ArraysCache)
        if len(cache) != 64 or actual_layers != expected_layers:
            raise RuntimeError("Unexpected cache layout.")
        start = time.perf_counter()
        logits = model(ids[None], cache=cache)[:, -1, :]
        first = int(mx.argmax(logits, axis=-1).item())
        first_latency = time.perf_counter()-start
        first_token = first
        output = [first]
        edit_count = 0
        # Native sample above is complete; never edit when the response ends.
        if tuned and first not in eos and args.max_tokens > 1:
            # Build every replacement and realize all before changing any slot.
            planned = []
            for layer in expected_layers:
                c = cache[layer]
                if c[0] is None or c[1] is None or c[1].shape != (1,48,128,128):
                    raise RuntimeError("Unpopulated or incompatible recurrent cache.")
                planned.append(adapter.edit(layer, c[1]))
            mx.eval(*planned)
            for layer, value in zip(expected_layers, planned):
                cache[layer][1] = value
                edit_count += 1
        while len(output) < args.max_tokens and output[-1] not in eos:
            logits = model(mx.array([[output[-1]]]), cache=cache)[:, -1, :]
            output.append(int(mx.argmax(logits, axis=-1).item()))
        return {"first_token":first_token,"token_ids":output,"text":tokenizer.decode(output, skip_special_tokens=True),
                "raw_text":tokenizer.decode(output, skip_special_tokens=False), "capped":len(output)==args.max_tokens and output[-1] not in eos,
                "first_token_s":first_latency,"elapsed_s":time.perf_counter()-start,
                "edited_layers":edit_count}
    def pair(question, expected, tune_first):
        ids = tokenize_prompt(question)
        if tune_first:
            tuned = run(True, ids)
            native = run(False, ids)
        else:
            native = run(False, ids)
            tuned = run(True, ids)
        if native["first_token"] != tuned["first_token"]:
            raise RuntimeError("First native sample differs; cannot qualify boundary.")
        if native["edited_layers"] != 0 or tuned["edited_layers"] != (0 if tuned["first_token"] in eos or args.max_tokens == 1 else 48):
            raise RuntimeError("Unexpected edit count.")
        for row in (native,tuned):
            answer = row["text"].strip()
            if args.reasoning_panel:
                # Only grade the completed answer after the actual think terminator.
                raw = row["raw_text"]
                answer = raw.rsplit("</think>",1)[1].split("<|im_end|>",1)[0].strip() if "</think>" in raw else ""
            row["final_answer"] = answer
            row["correct"] = answer == expected and not row["capped"]
        return {"prompt_tokens":ids.size, "expected":expected, "tuned_first":tune_first,
                "native":native,"tuned":tuned}
    cases = [
      ("Return only the number of characters in the word cat.", "3"),
      ("Python: print(sum([2, 4, 6])). Return only the output, no explanation.", "12"),
      ("Python: print('abc'[::-1]). Return only the output.", "cba"),
      ("Python: print(7 % 3). Return only the output.", "1"),
      ("Python: print(len(set([1, 1, 2]))). Return only the output.", "2"),
      ("SQL: SELECT 4 * 5; Return only the numeric result.", "20"),
      ("JavaScript: console.log([1,2,3].length). Return only the output.", "3"),
      ("Python: print('Hello'.lower()). Return only the output.", "hello"),
      ("Python: print(2 ** 5). Return only the result.", "32"),
      ("What is decimal integer 16 represented in hexadecimal without a 0x prefix? Return only the result.", "10"),
    ]
    if args.reasoning_panel:
        cases = [
          ("Determine the output exactly. Python: a=[3,1,4,1,5]; s=0; for each i,x from enumerate(a) add x*(i+1) if x is odd, otherwise subtract x. What is s? After reasoning return only the integer.", "30"),
          ("SQL: A(id,v) has (1,5),(1,7),(2,3),(3,9); B(id,tag) has (1,x),(1,y),(3,x). Evaluate SELECT SUM(a.v) FROM A a JOIN B b ON a.id=b.id WHERE b.tag='x'. After reasoning return only the sum.", "21"),
          ("A function f has f(0)=1, f(1)=3, and f(n)=f(n-1)+f(n-2)+n for n>=2. Find f(6). After reasoning return only the integer.", "67"),
          ("Undirected graph edges with costs A-B 4, A-C 2, C-B 1, B-D 5, C-D 8, C-E 10, D-E 2. Find minimum cost from A to E. After reasoning return only the integer.", "10"),
        ]
    # Warm both paths without including initial compilation in measurements.
    if args.panel or args.reasoning_panel:
        warm = tokenize_prompt("Return only the integer 7.")
        run(False,warm)
        run(True,warm)
    results = [pair(q,e,i%2==1) for i,(q,e) in enumerate(cases if args.panel or args.reasoning_panel else cases[:1])]
    import statistics
    summary = {
        name: {"correct":sum(r[name]["correct"] for r in results),
               "tokens":sum(len(r[name]["token_ids"]) for r in results),
               "capped":sum(r[name]["capped"] for r in results),
               "median_first_token_s":statistics.median(r[name]["first_token_s"] for r in results),
               "median_elapsed_s":statistics.median(r[name]["elapsed_s"] for r in results)}
        for name in ("native","tuned")
    }
    print(json.dumps({"status":"experimental_smoke_pass","config_sha256":hashlib.sha256(raw).hexdigest(),
        "model_revision_verified":False,"load_s":load_s,"peak_metal_bytes":mx.get_peak_memory(),
        "panel":args.panel,"reasoning_panel":args.reasoning_panel,"cases":len(results),"summary":summary,"results":results,
        "limitations":"small greedy synthetic exact-answer panel, no MTP/batching/SWE quality claim; local quantized model not upstream-revision-certified"}, indent=2))


if __name__ == "__main__":
    main()
