import statistics
import time

MODEL = "facebook/opt-125m"
BATCH_PROMPTS = 32
MAX_TOKENS = 64
SINGLE_RUNS = 5


def available():
    try:
        import vllm
    except ImportError:
        return False
    return True


def run():
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL,
        dtype="half",
        max_model_len=512,
        gpu_memory_utilization=0.6,
        enforce_eager=True,
    )
    params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)
    prompts = ["Explain how a GPU executes a matrix multiply."] * BATCH_PROMPTS

    llm.generate(prompts[:4], params)

    start = time.perf_counter()
    outputs = llm.generate(prompts, params)
    elapsed = time.perf_counter() - start
    generated = sum(len(o.outputs[0].token_ids) for o in outputs)

    latencies = []
    for _ in range(SINGLE_RUNS):
        start = time.perf_counter()
        llm.generate(prompts[:1], params)
        latencies.append(time.perf_counter() - start)

    return {
        "tokens_per_sec": generated / elapsed,
        "request_latency_ms": statistics.median(latencies) * 1000,
    }
