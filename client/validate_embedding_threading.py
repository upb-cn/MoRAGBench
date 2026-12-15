#!/usr/bin/env python3
"""Compare saved Android embeddings against a Python ONNX Runtime CPU reference."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


SENTENCE = "The quick brown fox jumps over the lazy dog."

MODELS = {
    "bge-small-en-v1.5": {
        "directory": "bge-small-en-v1.5_float32",
        "dtype": "float32",
        "prefix": "Represent this sentence for searching relevant passages: ",
        "pooling": "cls",
        "dim": 384,
    },
    "bge-base-en-v1.5": {
        "directory": "bge-base-en-v1.5_float32",
        "dtype": "float32",
        "prefix": "Represent this sentence for searching relevant passages: ",
        "pooling": "cls",
        "dim": 768,
    },
    "all-minilm-l6-v2": {
        "directory": "all-minilm-l6-v2_int8",
        "dtype": "int8",
        "prefix": "",
        "pooling": "mean",
        "dim": 384,
    },
}

# Preserve the original CLI names as aliases for historical configurations.
MODEL_ALIASES = {
    name: f"{name}_{config['dtype']}"
    for name, config in MODELS.items()
}

MODELS = {
    MODEL_ALIASES[name]: {"name": name, **config}
    for name, config in MODELS.items()
}

MODELS.update({
    "bge-large-en-v1.5_float32": {
        "name": "bge-large-en-v1.5",
        "directory": "bge-large-en-v1.5_float32",
        "dtype": "float32",
        "prefix": "Represent this sentence for searching relevant passages: ",
        "pooling": "cls",
        "dim": 1024,
    },
    "all-minilm-l6-v2_float32": {
        "name": "all-minilm-l6-v2",
        "directory": "all-minilm-l6-v2_float32",
        "dtype": "float32",
        "prefix": "",
        "pooling": "mean",
        "dim": 384,
    },
    "all-minilm-l12-v2_float32": {
        "name": "all-minilm-l12-v2",
        "directory": "all-minilm-l12-v2_float32",
        "dtype": "float32",
        "prefix": "",
        "pooling": "mean",
        "dim": 384,
    },
    "all-minilm-l12-v2_int8": {
        "name": "all-minilm-l12-v2",
        "directory": "all-minilm-l12-v2_int8",
        "dtype": "int8",
        "prefix": "",
        "pooling": "mean",
        "dim": 384,
    },
    "embeddinggemma_float32": {
        "name": "embeddinggemma",
        "directory": "embeddinggemma_float32",
        "dtype": "float32",
        "prefix": "",
        "pooling": "mean",
        "dim": 768,
    },
})


def reference_embedding(model_dir, config):
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    encoded = tokenizer.encode(config["prefix"] + SENTENCE)

    inputs = {
        "input_ids": np.asarray([encoded.ids], dtype=np.int64),
        "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
        "token_type_ids": np.asarray([encoded.type_ids], dtype=np.int64),
    }

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_dir / "model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    required_inputs = {item.name for item in session.get_inputs()}
    output = session.run(None, {k: v for k, v in inputs.items() if k in required_inputs})[0]

    if output.ndim == 3:
        tokens = output[0]
        if config["pooling"] == "cls":
            pooled = tokens[0]
        else:
            mask = inputs["attention_mask"][0].astype(np.float32)
            pooled = (tokens * mask[:, None]).sum(axis=0) / max(float(mask.sum()), 1.0)
    elif output.ndim == 2:
        pooled = output[0]
    else:
        raise ValueError(f"Unexpected ONNX output shape: {output.shape}")

    vector = validate_vector(
        pooled, config["dim"], f"Python reference: {model_dir}"
    )
    return vector / np.linalg.norm(vector)


def validate_vector(values, expected_dim, label):
    vector = np.asarray(values, dtype=np.float64)

    if vector.shape != (expected_dim,):
        raise ValueError(
            f"{label}: expected shape ({expected_dim},), got {vector.shape}"
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{label}: embedding contains NaN or infinity")

    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"{label}: invalid embedding norm {norm}")

    return vector


def compare(reference, android):
    android = np.asarray(android, dtype=np.float64)
    if android.shape != reference.shape:
        raise ValueError(f"Shape mismatch: {android.shape} versus {reference.shape}")
    cosine = float(np.dot(reference, android) / (
        np.linalg.norm(reference) * np.linalg.norm(android)
    ))
    max_difference = float(np.max(np.abs(reference - android)))
    return cosine, max_difference


def report_repeatability(vectors, threading, expected_count=6):
    if expected_count < 2 or len(vectors) != expected_count:
        raise ValueError(
            f"{threading}: expected {expected_count} embeddings, "
            f"got {len(vectors)}"
        )

    pairs = list(combinations(vectors, 2))
    metrics = [compare(a, b) for a, b in pairs]
    identical = all(np.array_equal(a, b) for a, b in pairs)

    print(
        f"  Repeatability ({threading}):"
        f" exact_match={identical}"
        f" min_cosine={min(c for c, _ in metrics):.12f}"
        f" max_abs_diff={max(d for _, d in metrics):.9g}"
    )
    return identical


def report_baseline_comparison(vectors_by_threading):
    baseline = vectors_by_threading["single"][0]

    for threading, vectors in vectors_by_threading.items():
        exact_matches = sum(
            np.array_equal(baseline, vector)
            for vector in vectors
        )
        metrics = [compare(baseline, vector) for vector in vectors]

        print(
            f"  Android baseline ({threading}):"
            f" exact_matches={exact_matches}/{len(vectors)}"
            f" min_cosine={min(c for c, _ in metrics):.12f}"
            f" max_abs_diff={max(d for _, d in metrics):.12g}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("client/task_files/embedding"),
    )
    parser.add_argument(
        "--android-results",
        type=Path,
        default=Path("client/embedding_threading_validation"),
    )
    parser.add_argument(
        "--run-dirs",
        type=Path,
        nargs="+",
        metavar="RUN_DIR",
        help="Two or more Android result directories; defaults to the original results and repeat_2",
    )
    parser.add_argument(
        "--model",
        choices=sorted(set(MODELS) | set(MODEL_ALIASES)),
        action="append",
        help="Select a model configuration or legacy model name; may be specified more than once",
    )
    args = parser.parse_args()
    result_dirs = (
        tuple(args.run_dirs)
        if args.run_dirs
        else (args.android_results, args.android_results / "repeat_2")
    )
    if len(result_dirs) < 2:
        parser.error("At least two experimental run directories are required")

    if len({directory.resolve() for directory in result_dirs}) != len(result_dirs):
        parser.error("Result directories must be distinct experimental runs")

    requested_models = args.model or [
        "bge-base-en-v1.5",
        "all-minilm-l6-v2",
    ]
    selected_models = list(dict.fromkeys(
        MODEL_ALIASES.get(key, key) for key in requested_models
    ))

    print(f"Python ONNX Runtime: {ort.__version__}")
    print(f"NumPy: {np.__version__}")
    print("Requested execution provider: CPUExecutionProvider")
    print(f"Available execution providers: {ort.get_available_providers()}")

    for key in selected_models:
        config = MODELS[key]
        name = config["name"]
        model_dir = args.models_dir / config["directory"]
        reference = reference_embedding(model_dir, config)
        print(f"\n{name} ({config['dtype']}, {config['pooling']} pooling)")

        vectors_by_threading = {"default": [], "single": []}
        for result_dir in result_dirs:
            if not result_dir.is_dir():
                raise FileNotFoundError(f"Missing Android results directory: {result_dir}")
            for threading in ("default", "single"):
                for repetition in range(3):
                    path = result_dir / (
                        f"{name}_{config['dtype']}_{threading}_{repetition}.json"
                    )
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing Android result: {path}")
                    data = json.loads(path.read_text())
                    expected = {
                        "model": name,
                        "dtype": config["dtype"],
                        "threading": threading,
                        "intra_op_threads": 1 if threading == "single" else None,
                        "repetition": repetition,
                        "input_text": config["prefix"] + SENTENCE,
                        "pooling": config["pooling"].upper(),
                        "normalized": True,
                    }
                    for field, value in expected.items():
                        if data.get(field) != value:
                            raise ValueError(
                                f"{path}: {field} expected {value!r}, "
                                f"got {data.get(field)!r}"
                            )
                    vector = validate_vector(
                        data["embedding"], config["dim"], str(path)
                    )

                    vectors_by_threading[threading].append(vector)
                    cosine, max_diff = compare(reference, vector)
                    print(
                        f"  {result_dir.name:>30} {threading:>7} run={repetition}"
                        f" cosine={cosine:.12f} max_abs_diff={max_diff:.9g}"
                        f" norm={np.linalg.norm(vector):.12f}"
                    )
        expected_count = 3 * len(result_dirs)
        repeatability = {
            threading: report_repeatability(vectors, threading, expected_count)
            for threading, vectors in vectors_by_threading.items()
        }

        report_baseline_comparison(vectors_by_threading)

        if name.startswith("bge-"):
            if not repeatability["single"]:
                raise AssertionError(
                    f"{name} single-thread Android embeddings are not "
                    f"identical across all {expected_count} embeddings"
                )
            print(f"  PASS: all {expected_count} {name} single-thread Android embeddings are identical")


if __name__ == "__main__":
    main()
