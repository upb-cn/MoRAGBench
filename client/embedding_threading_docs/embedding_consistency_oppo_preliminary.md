# Extended Android embedding consistency validation

## Scope

This investigation extends the existing Android embedding threading
investigation with additional embedding configurations:

- all-minilm-l6-v2 (FP32)
- all-minilm-l12-v2 (FP32)
- all-minilm-l12-v2 (INT8)
- embeddinggemma (FP32)

The objectives are to evaluate embedding repeatability under default
and single-threaded CPU execution and compare Android embeddings
against Python ONNX Runtime references.

The production embedding configuration was unchanged at the time
of this preliminary investigation. Following review, MiniLM-L12
was configured to use one intra-op thread for CPU inference.
See the [controlled validation report](embedding_consistency_coverage.md)
for the updated production policy.

This investigation covers standard FP32 and INT8 MiniLM
artifacts, not the optimized FP32-O1, FP32-O2, FP32-O3,
or FP32-O4 variants.

EmbeddingGemma coverage is limited to the FP32 artifact.
Other precision and quantization configurations remain
outside the scope of this investigation.

## Environment

| Component | Value |
|---|---|
| Device | OPPO Find X9 Pro (CPH2791) |
| Android version | 16 |
| Android API level | 36 |
| Architecture | arm64-v8a |
| Android ORT resolved dependency | 1.25.0 |
| Python ONNX Runtime | 1.30.0 |
| NumPy | 2.4.3 |
| Python tokenizers | 0.23.2 |
| Python platform | macOS 15.3 |
| Python architecture | arm64 |
| Execution provider | CPU |

Experiments were performed on December 10, 2026.

The Android embedding modules declare ONNX Runtime 1.23.0,
while the LLM module declares 1.25.0. Gradle conflict resolution
selects 1.25.0 for both the CLI debug runtime classpath and the
Android instrumentation runtime classpath.

Inspection of the packaged ARM64 libonnxruntime.so also
identified version 1.25.0.

The loaded runtime version was not queried directly in-process.
The runtime version of the historical experiments was not
independently verified.

Both platforms use the ARM64 architecture family, but
differ in hardware, operating systems, and ONNX Runtime
versions. Therefore, their numerical differences cannot
be attributed to threading or quantization alone.

Tokenizer artifact checksums match across platforms.
Independent tokenizer diagnostics also confirmed exact
Android-to-Python token array equality for all three
additional MiniLM configurations.

## Test input

The same input sentence as the previous investigation was used:

> The quick brown fox jumps over the lazy dog.

All additional configurations use an empty query prefix.

## Experimental methodology

Each successful instrumentation execution evaluates three
MiniLM configurations under two threading modes:

- Default: no explicit intra-op thread count.
- Single: intra-op thread count explicitly set to 1.

Three embeddings are generated per model and threading mode,
using the same initialized session within each mode.

Two independent successful instrumentation executions provide
six embeddings per configuration and threading mode.

This produces 36 MiniLM embedding vectors for the primary
analysis. An additional 18 vectors from the aborted combined
execution are evaluated separately, giving 54 collected
MiniLM vectors overall.

Android embeddings are generated using CPU execution and L2
normalization. MiniLM uses attention-mask-aware mean pooling.

The Python reference uses CPUExecutionProvider, ONNX Runtime
graph optimizations, mean pooling for token-level outputs,
and L2 normalization.

The validation script checks metadata, vector dimensions,
finite values and nonzero norms.

The following numerical metrics are reported:

- Cosine similarity against the Python reference.
- Maximum absolute component-wise difference.
- L2 norm.
- Exact equality within each threading mode.
- Minimum pairwise cosine similarity.
- Maximum pairwise absolute difference.

An additional direct comparison evaluates default-threaded
Android embeddings against the single-threaded Android baseline.

## Model artifacts

The following local model directories were used:

| Configuration | Directory |
|---|---|
| MiniLM-L6 FP32 | all-minilm-l6-v2_float32 |
| MiniLM-L12 FP32 | all-minilm-l12-v2_float32 |
| MiniLM-L12 INT8 | all-minilm-l12-v2_int8 |
| EmbeddingGemma FP32 | embeddinggemma_float32 |

All four model and tokenizer pairs were verified using SHA-256
checksums on both the Python host and the Android device.

### Model SHA-256 checksums

MiniLM-L6 FP32:

    6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452

MiniLM-L12 FP32:

    84c56795d395593cbee215e2d635a8f0ad3199ae99f99299c44cf1eaecff3ad4

MiniLM-L12 INT8:

    d37479e69ddcb2f7af2ae225a41cb57b0b6fd547dd8740aef4f0c8e5b41d4fcf

EmbeddingGemma FP32:

    46292c91c67bde3478820b1fd8e53ff1866d85db27a729523223d7cca4aebd71

### Tokenizer SHA-256 checksums

All three MiniLM configurations:

    be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037

EmbeddingGemma FP32:

    4dda02faaf32bc91031dc8c88457ac272b00c1016cc679757d1c441b248b9c47

## Observations

### Android repeatability

| Configuration | Threading | Exact equality | Minimum pairwise cosine | Maximum pairwise absolute difference |
|---|---|---|---:|---:|
| MiniLM-L6 FP32 | Default | Yes | 1.000000000000 | 0 |
| MiniLM-L6 FP32 | Single | Yes | 1.000000000000 | 0 |
| MiniLM-L12 FP32 | Default | No | 0.993687434328 | 0.020170778 |
| MiniLM-L12 FP32 | Single | Yes | 1.000000000000 | 0 |
| MiniLM-L12 INT8 | Default | Yes | 1.000000000000 | 0 |
| MiniLM-L12 INT8 | Single | Yes | 1.000000000000 | 0 |

### Android-to-Python comparison

The table reports the worst observed cosine similarity and
largest absolute difference across six vectors per mode.

| Configuration | Threading | Minimum cosine | Maximum absolute difference |
|---|---|---:|---:|
| MiniLM-L6 FP32 | Default | 1.000000000000 | 1.70620587e-07 |
| MiniLM-L6 FP32 | Single | 1.000000000000 | 1.70620587e-07 |
| MiniLM-L12 FP32 | Default | 0.995586430170 | 0.0155478798 |
| MiniLM-L12 FP32 | Single | 0.999999999999 | 1.77501041e-07 |
| MiniLM-L12 INT8 | Default | 0.998174975869 | 0.00976669273 |
| MiniLM-L12 INT8 | Single | 0.998174975869 | 0.00976669273 |

### Cross-threading comparison

Each default-threaded Android vector was compared directly
against the first single-threaded Android vector.

| Configuration | Exact matches | Maximum absolute difference |
|---|---:|---:|
| MiniLM-L6 FP32 | 6/6 | 0 |
| MiniLM-L12 FP32 | 4/6 | 0.0155479856767 |
| MiniLM-L12 INT8 | 6/6 | 0 |

### MiniLM-L6 FP32

All 12 Android embeddings are exactly identical across both
threading modes and both successful instrumentation executions.

Android and Python embeddings agree closely, with a maximum
absolute difference of approximately 1.71e-07.

No default-threading inconsistency was observed under the
tested conditions.

### MiniLM-L12 FP32

Two of six default-threaded embeddings differ from the
single-threaded Android baseline.

Both divergent embeddings occur in the first successful
instrumentation execution, at repetitions 0 and 1.

Their cosine similarities against the Python reference are:

- Repetition 0: 0.998597892626
- Repetition 1: 0.995586430170

The remaining four default-threaded embeddings are exactly
identical to the single-threaded Android baseline.

All six single-threaded embeddings are exactly identical
and agree closely with the Python reference.

This extends the observed default-threading inconsistency
beyond the previously investigated BGE model family.

A shared underlying root cause has not been established.

### MiniLM-L12 INT8

All 12 Android embeddings from the two successful executions
are exactly identical across both threading modes.

However, Android-to-Python cosine similarity is approximately
0.998175, with a maximum absolute difference of 0.00976669273.

This resembles the cross-runtime discrepancy previously
reported for MiniLM-L6 INT8.

The cause of the discrepancy remains unresolved.

### MiniLM tokenizer parity

Independent Android instrumentation tests captured tokenizer
outputs for all three additional MiniLM configurations using
the same input sentence and verified tokenizer artifacts.

The Android arrays were compared element by element against
the Python tokenizer outputs.

| Configuration | Input IDs | Attention mask | Token type IDs |
|---|---|---|---|
| MiniLM-L6 FP32 | Exact | Exact | Exact |
| MiniLM-L12 FP32 | Exact | Exact | Exact |
| MiniLM-L12 INT8 | Exact | Exact | Exact |

Each array contains 128 elements. All nine array comparisons
passed, representing 1,152 matching individual elements.

The raw Android tokenizer outputs are preserved in:

    client/embedding_threading_validation/coverage_oppo_tokenizer/

These results establish tokenizer parity for the tested
sentence in independent diagnostic executions. They do not
retrospectively verify the inputs of every embedding
measurement or establish universal tokenizer equivalence.

The observed embedding discrepancies therefore persist
despite verified tokenizer parity in these diagnostics.
Their numerical root causes remain unresolved.

### Supplementary analysis of the aborted execution

The initial combined execution produced all 18 expected MiniLM
vectors before aborting during EmbeddingGemma tokenization.

These vectors are preserved separately in:

    client/embedding_threading_validation/coverage_oppo_run_1_partial/

Each vector was compared against the corresponding model's
first single-threaded vector from coverage_oppo_run_2.

All six MiniLM-L6 FP32 vectors and all six MiniLM-L12 FP32
vectors from the partial execution exactly match their
respective single-threaded baselines.

However, two MiniLM-L12 INT8 default-threaded vectors differ
from the single-threaded baseline:

| Repetition | Cosine to Android baseline | Maximum absolute difference |
|---|---:|---:|
| 0 | 0.998676224719 | 0.00794500112534 |
| 2 | 0.999095167473 | 0.00595503760269 |

All three single-threaded MiniLM-L12 INT8 vectors exactly
match the baseline.

Combining the partial execution with the two successful
executions gives the following exact-match counts against
the corresponding single-threaded Android baselines:

| Configuration | Default | Single |
|---|---:|---:|
| MiniLM-L6 FP32 | 9/9 | 9/9 |
| MiniLM-L12 FP32 | 7/9 | 9/9 |
| MiniLM-L12 INT8 | 7/9 | 9/9 |

The supplementary results demonstrate that the observed
default-threading inconsistency is not exclusive to FP32
models and is not restricted to the first inference.

All 27 single-threaded vectors match their respective
model baselines exactly.

The partial execution is reported separately because the
overall instrumentation test did not complete successfully.
Its MiniLM results nevertheless provide relevant numerical
evidence and must not be discarded.

A common root cause for the FP32 and INT8 deviations has
not been established.

### EmbeddingGemma FP32

The Python reference successfully generates a finite,
normalized 768-dimensional embedding using the current
first-output selection behavior.

Android instrumentation aborts during native tokenization.

The failure was observed in an execution containing all four
additional configurations and reproduced independently in an
EmbeddingGemma-only execution.

The native crash reports SIGABRT in libhftokenizer.so.
Relevant stack frames include:

- core::result::unwrap_failed
- AddedVocabulary::split_with_indices
- AddedVocabulary::extract_and_normalize
- HFTokenizer_tokenize

The observed failure occurs during tokenization, before ONNX
inference for the failing input.

No Android EmbeddingGemma vectors were produced.

The exact tokenizer failure mechanism remains unresolved.

A separate output-selection concern was also identified.
The inspected ONNX artifact exposes last_hidden_state as its
first output and sentence_embedding as its second output.

The current Android and Python validation paths select the
first output, although the Android model configuration names
sentence_embedding.

A Python diagnostic comparison between normalized masked
mean pooling of last_hidden_state and normalized
sentence_embedding produced cosine similarity of approximately
0.033383.

This observation warrants a separate investigation.
It does not establish Android numerical agreement or retrieval
quality for EmbeddingGemma.

No tokenizer or production output-selection changes are
introduced by this investigation.

## Reproduction

### Android model provisioning

Place the model and tokenizer files in the application-private
files/embedding_threading_models/ directory.

Use the provisioning procedure described in README.md.

The additional configurations expect these filenames:

| Configuration | Model filename | Tokenizer filename |
|---|---|---|
| MiniLM-L6 FP32 | minilm-l6-float32-model.onnx | minilm-l6-float32-tokenizer.json |
| MiniLM-L12 FP32 | minilm-l12-float32-model.onnx | minilm-l12-float32-tokenizer.json |
| MiniLM-L12 INT8 | minilm-l12-int8-model.onnx | minilm-l12-int8-tokenizer.json |
| EmbeddingGemma FP32 | embeddinggemma-float32-model.onnx | embeddinggemma-float32-tokenizer.json |

Verify model and tokenizer checksums before running the tests.

### Build and install

From the repository root:

    (cd android && ./gradlew :cli:assembleDebug :cli:assembleDebugAndroidTest)

    adb -s YOUR_DEVICE_SERIAL install -r \
      android/cli/build/outputs/apk/debug/cli-debug.apk

    adb -s YOUR_DEVICE_SERIAL install -r -t \
      android/cli/build/outputs/apk/androidTest/debug/cli-debug-androidTest.apk

### Run the MiniLM experiment

    adb -s YOUR_DEVICE_SERIAL shell am instrument -w \
      -e class com.example.cli.EmbeddingThreadingValidationTest \
      -e embedding_models all-minilm-l6-v2_float32,all-minilm-l12-v2_float32,all-minilm-l12-v2_int8 \
      com.example.cli.test/androidx.test.runner.AndroidJUnitRunner

Run the instrumentation twice independently.

Collect the 18 generated JSON files immediately after each
successful execution, before starting another execution,
because subsequent executions overwrite the output files.

Android results are written to:

    /sdcard/Android/data/com.example.cli/files/embedding_threading_validation/

The committed successful datasets are located in:

- client/embedding_threading_validation/coverage_oppo_run_2/
- client/embedding_threading_validation/coverage_oppo_run_3/

The directory numbering preserves the original experimental
sequence. Run 1 was an aborted combined experiment. Its 18 MiniLM
vectors are preserved in coverage_oppo_run_1_partial/
and evaluated separately in the supplementary analysis.

### Python comparison

From the repository root:

    python client/validate_embedding_threading.py \
      --run-dirs \
      client/embedding_threading_validation/coverage_oppo_run_2 \
      client/embedding_threading_validation/coverage_oppo_run_3 \
      --model all-minilm-l6-v2_float32 \
      --model all-minilm-l12-v2_float32 \
      --model all-minilm-l12-v2_int8

The original Python model identifiers remain supported as
aliases for the historical configurations.

The Android instrumentation also preserves its original
default model selection when embedding_models is omitted.

### Supplementary comparison across all three executions

The validator accepts two or more distinct result directories.
To reproduce the combined analysis of all 54 MiniLM vectors,
run the following command from the repository root:

    python client/validate_embedding_threading.py \
      --run-dirs \
      client/embedding_threading_validation/coverage_oppo_run_2 \
      client/embedding_threading_validation/coverage_oppo_run_3 \
      client/embedding_threading_validation/coverage_oppo_run_1_partial \
      --model all-minilm-l6-v2_float32 \
      --model all-minilm-l12-v2_float32 \
      --model all-minilm-l12-v2_int8

The first single-threaded vector from the first supplied
directory is used as the Android comparison baseline.
Run 2 is deliberately listed first to reproduce the
documented baseline comparisons.

The expected Android baseline exact-match counts are:

| Configuration | Default | Single |
|---|---:|---:|
| MiniLM-L6 FP32 | 9/9 | 9/9 |
| MiniLM-L12 FP32 | 7/9 | 9/9 |
| MiniLM-L12 INT8 | 7/9 | 9/9 |

The combined analysis includes the partial execution and
does not replace the primary two-execution analysis.

### MiniLM tokenizer parity reproduction

Run the following instrumentation command separately for
each additional MiniLM configuration:

    adb -s YOUR_DEVICE_SERIAL shell am instrument -w \
      -e class com.example.cli.EmbeddingTokenizerValidationTest \
      -e embedding_model all-minilm-l6-v2_float32 \
      com.example.cli.test/androidx.test.runner.AndroidJUnitRunner

Repeat with all-minilm-l12-v2_float32 and
all-minilm-l12-v2_int8 as the embedding_model argument.

The Android token JSON files are generated under:

    /sdcard/Android/data/com.example.cli/files/embedding_tokenizer_validation/

Retrieve the three configuration-specific JSON files using
adb pull. The original MiniLM-L6 INT8 diagnostic remains
the default when no embedding_model argument is supplied.

To reproduce the comparison using the preserved Android
outputs, execute the following Python code from the
repository root:

    import json
    from pathlib import Path
    from tokenizers import Tokenizer

    models = Path("client/task_files/embedding")
    results = Path(
        "client/embedding_threading_validation/coverage_oppo_tokenizer"
    )
    sentence = "The quick brown fox jumps over the lazy dog."

    for config in (
        "all-minilm-l6-v2_float32",
        "all-minilm-l12-v2_float32",
        "all-minilm-l12-v2_int8",
    ):
        android = json.loads(
            (results / f"{config}_android_tokens.json").read_text()
        )
        assert android["model"] == config.rsplit("_", 1)[0]
        assert android["input_text"] == sentence

        tokenizer = Tokenizer.from_file(
            str(models / config / "tokenizer.json")
        )
        encoded = tokenizer.encode(sentence)

        for field, expected in {
            "ids": encoded.ids,
            "attention_mask": encoded.attention_mask,
            "token_type_ids": encoded.type_ids,
        }.items():
            assert android[field] == expected, (config, field)
            print(f"{config}: {field}: exact match")

All nine array comparisons are expected to pass.

### Isolated EmbeddingGemma reproduction

    adb -s YOUR_DEVICE_SERIAL shell am instrument -w \
      -e class com.example.cli.EmbeddingThreadingValidationTest \
      -e embedding_models embeddinggemma_float32 \
      com.example.cli.test/androidx.test.runner.AndroidJUnitRunner

This configuration is currently blocked by the native
tokenizer failure on the tested device and model artifact.

### Python regression tests

From the repository root, run the validator-specific tests:

    python -m unittest discover -s client/tests -p 'test_validate_embedding_threading.py' -v

To run the complete client Python test suite:

    (cd client/tests && python -m unittest discover -v)

The validator-specific suite contains 13 tests covering
vector validation, numerical comparisons, repeatability,
baseline comparisons, and run-directory argument validation.

All 13 validator tests and all 26 tests in the complete
client Python test suite passed in the tested environment.

The validator-specific unit tests require neither an Android
device nor downloaded model artifacts.

## Interpretation and limitations

- The experiments cover one Android device and one input sentence.
- The primary sample size is six embeddings per configuration
  and threading mode, with three additional measurements per
  configuration and mode from the partial execution.
- MiniLM-L12 FP32 exhibits intermittent default-threading
  inconsistency under the tested conditions.
- Single threading eliminates the observed MiniLM-L12 FP32
  variation in the collected successful executions.
- MiniLM-L6 FP32 does not exhibit the same inconsistency
  in the collected successful executions.
- MiniLM-L12 INT8 is repeatable in the successful executions
  but differs numerically from the Python reference.
- The initial aborted combined execution is analyzed
  separately from the two successful executions.
- Its MiniLM-L12 INT8 results reveal two divergent
  default-threaded embeddings, despite exact repeatability
  in the two successful executions.
- Across all three executions, all 27 single-threaded
  MiniLM vectors match their respective model baselines.
- The observed inconsistency is not exclusive to FP32
  models or restricted to the first inference.
- No universal FP32 threading policy can be inferred.
- No controlled Android ONNX Runtime version comparison
  has been performed.
- Cross-runtime numerical differences cannot be attributed
  solely to quantization without further investigation.
- EmbeddingGemma Android numerical validation remains blocked.
- Retrieval quality and performance were not evaluated.

Further investigation should evaluate additional devices,
input sentences, runtime versions, session initialization
behavior, INT8 numerical discrepancies, and EmbeddingGemma
tokenization and output selection.
