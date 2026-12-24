"""Keep vLLM's prompt-block reuse and make the edit boundary and later blocks private."""
import secrets


def isolate_tail(request, hash_block_size):
    """Apply before lookup. The last state block may change on the first decode.

    vLLM hashes completed blocks, including the generated continuation. Only keys
    ending strictly inside the prompt can be shared between requests. Retain
    their original multimodal, tokenizer and cache-salt semantics. A private
    key is also needed for an exactly block-aligned prompt, even on cancellation.
    """
    if request.resumable:
        raise ValueError("LPTune requires complete chat requests, not streaming input sessions")
    if not hash_block_size or hash_block_size < 1 or request._block_hasher is None:
        raise RuntimeError("Cannot isolate the vLLM cache without a block hasher")
    share = max(0, (request.num_prompt_tokens - 1) // hash_block_size)
    def protect(keys, offset):
        return [key if i < share else secrets.token_bytes(len(key))
                for i, key in enumerate(keys, offset)]
    original = request._block_hasher
    request.block_hashes[:] = protect(request.block_hashes, 0)
    def private_hashes(req):
        return protect(original(req), len(req.block_hashes))
    request._block_hasher = private_hashes
