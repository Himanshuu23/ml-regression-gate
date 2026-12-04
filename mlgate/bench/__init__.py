from mlgate.bench import matmul, serving, transformer

REGISTRY = {
    "matmul": matmul.run,
    "transformer": transformer.run,
    "serving": serving.run,
}
