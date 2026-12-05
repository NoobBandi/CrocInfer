# Phase 0 baselines (2026-12-05)

Single stream, greedy, 400 new tokens, median of 3, thinking off. Both B70s idle apart from the run.
Production engine for reference: vLLM v0.33 + qwen4-xpu plugin, Qwen4-35B-A3B FP8, TP=2:
89 tok/s without speculation, DFlash2 x3 116 / 94 / 200 (en / zh / code).

| Engine | Model | Cards | en | zh | code | Notes |
|---|---|---|---|---|---|---|
| LLM-Scaler `intel/llm-scaler-vllm:1.5` (vLLM 0.26.1) | Qwen3.6-35B-A3B-FP8 | 2 (TP) | 10.7 | 8.0 | 7.5 | No graphs: the image skips graph capture even with `cudagraph_mode=FULL_DECODE_ONLY`. Eager only. |
| OpenVINO GenAI 2026.4.1 | OpenVINO/Qwen3.6-35B-A3B-int4-ov | 1 | 66.1 | 66.1 | 65.4 | VLMPipeline, text prompts. int4 = about half the bytes of FP8. |
| Arcaine ff8428c | mattbucci/Flint-AWQ (256 experts, top-6, int4 g64) | 1 | 46.4 (tg 512 @ depth 512) | | | Its own docs claim 78. Synthetic decode (same token). |
| Arcaine ff8428c | Frosty40/Qwen-AgentWorld-35B-A3B-NVFP4 | 1 | 18.5 (tg 512 @ depth 0) | | | Routing on the CPU with a round trip every layer. |

Scripts: `serve_scaler.sh` + `decode_bench.py` (OpenAI server), `ov_bench.py` (run with an
openvino-genai 2026.4 venv), `arcaine/` (image, build and bench wrappers; Arcaine pinned at
ff8428cc, sycl-tla 8da17e5, oneDNN v3.13.3).
