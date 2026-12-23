FROM vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
COPY wheels/lptune_vllm-*.whl /tmp/lptune/
RUN python3 -m pip install --no-cache-dir --no-deps --no-index /tmp/lptune/*.whl && lptune doctor
RUN HF_HUB_OFFLINE=1 python3 -c "from lptune_vllm.bundle import resolve, sha256, FILE; assert sha256(resolve()/FILE) == '8614f0cfdfc876b8bc3d4d9bb8e64223b96bce10ad52cf31ecadc74b2280c6b8'"
ENTRYPOINT ["vllm"]
CMD ["--help"]
