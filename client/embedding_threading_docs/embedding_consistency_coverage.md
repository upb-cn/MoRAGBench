# Extended Android embedding consistency validation

## Summary

This investigation extends the embedding consistency investigation
in issue #24 and PR #26 to additional model configurations and
three Android devices.

The controlled experiment collected 252 embedding vectors from
42 successful instrumentation executions across seven model
configurations.

The main findings are:

- All seven successful configurations exhibit exact single-thread
  repeatability within each tested device.
- Default-threading inconsistencies are reproduced on the OPPO
  for BGE-small, BGE-base, BGE-large and MiniLM-L12 FP32.
- No default-threading inconsistencies are observed on the OnePlus
  or Samsung in the controlled sample.
- MiniLM INT8 embeddings exhibit substantially larger cross-device
  and Android-to-Python numerical differences than FP32 embeddings.
- All tested MiniLM tokenizer arrays exactly match Python.
- EmbeddingGemma FP32 remains blocked by a native tokenizer crash
  reproduced on all three devices.

Following review, MiniLM-L12 is configured to use one intra-op
thread for CPU inference, covering both FP32 and INT8 configurations.
This is a mitigation based on the observed repeatability results,
not a root-cause fix. The reported experiments were conducted before
this production configuration change, with threading explicitly
selected by the instrumentation test.
No tokenizer implementation or ONNX Runtime dependency is changed.

### Production mitigation validation

Following the MiniLM-L12 threading configuration change, the
`validateMiniLML12ProductionThreading` instrumentation test passed
on the OPPO CPH2791 using the isolated debug application.

The test inherits the production registry's threading setting
without overriding `intraOpNumThreads`. Both FP32 and INT8
configurations were evaluated using two independent generator
initializations and three inferences per initialization.

All 12 embeddings had the expected dimension of 384, contained
finite values and were nonzero. Exact repeatability was observed
within each precision configuration.

The production regression test is now isolated in
`MiniLML12ProductionThreadingTest` so that the original
`EmbeddingThreadingValidationTest` reproduction commands do not
require additional MiniLM-L12 artifacts.

After building and installing the isolated debug and test APKs,
and provisioning both MiniLM-L12 model and tokenizer pairs, run:

```bash
adb -s YOUR_DEVICE_SERIAL shell am instrument -w \
  -e class com.example.cli.MiniLML12ProductionThreadingTest \
  com.example.cli.embeddingvalidation.test/androidx.test.runner.AndroidJUnitRunner
```

The targeted instrumentation execution completed with `OK (1 test)`.
This validates the mitigation for the tested input and device,
not universal determinism or end-to-end benchmark performance.
The underlying threading root cause and Android-to-Python INT8
numerical discrepancies remain unresolved.

The earlier OPPO investigation is preserved separately in
[Preliminary OPPO investigation](embedding_consistency_oppo_preliminary.md).
Its additional observations are not discarded when they are not
reproduced in the controlled experiment.

## Scope

| Configuration | Dimension | Pooling | Controlled status |
|---|---:|---|---|
| BGE-small FP32 | 384 | CLS | Completed |
| BGE-base FP32 | 768 | CLS | Completed |
| BGE-large FP32 | 1024 | CLS | Completed |
| MiniLM-L6 FP32 | 384 | MEAN | Completed |
| MiniLM-L6 INT8 | 384 | MEAN | Completed |
| MiniLM-L12 FP32 | 384 | MEAN | Completed |
| MiniLM-L12 INT8 | 384 | MEAN | Completed |
| EmbeddingGemma FP32 | 768 | MEAN | Blocked by tokenizer crash |

The investigation covers standard FP32 and INT8 MiniLM artifacts.
Optimized FP32-O1 through FP32-O4 variants and additional
EmbeddingGemma precision configurations are outside its scope.

## Environment

The controlled experiments were performed on December 14, 2026.

| Device | Model identifier | Android | API | Architecture |
|---|---|---|---:|---|
| OPPO | CPH2791 | 16 | 36 | arm64-v8a |
| OnePlus | CPH2653 | 16 | 36 | arm64-v8a |
| Samsung | SM-S948B | 16 | 36 | arm64-v8a |

### Software environment

| Component | Version or configuration |
|---|---|
| Android packaged ONNX Runtime | 1.25.0 |
| Python ONNX Runtime | 1.30.0 |
| NumPy | 2.4.3 |
| Python tokenizers | 0.23.2 |
| Python platform | macOS 15.3 |
| Python architecture | arm64 |
| Execution provider | CPU |

The Android embedding modules declare ONNX Runtime 1.23.0,
while the LLM module declares 1.25.0. Gradle conflict resolution
selects 1.25.0 for the CLI debug and instrumentation runtime
classpaths.

Inspection of the packaged ARM64 libonnxruntime.so identified
version 1.25.0. The loaded version was not queried directly
in-process.

The historical investigation reported Android ONNX Runtime
1.23.0, but its APK was not independently inspected.

Consequently, this investigation does not constitute a controlled
comparison between ONNX Runtime versions.

### Device build fingerprints

OPPO:

    OPPO/CPH2791EEA/OP5E8EL1:16/BP2A.250605.015/B.R4T3.1c61f13_4a32db_4a32dc:user/release-keys

OnePlus:

    OnePlus/CPH2653EEA/OP5D55L1:16/BP2A.250605.015/V.R4T3.11f6bd7_e90d13_e8a4fa:user/release-keys

Samsung:

    samsung/m3qxeea/m3q:16/BP4A.251205.006/S948BXXU2AZDE_OXM2AZDE:user/release-keys

### APK provenance

An opt-in isolated debug application was built using the Gradle
property embeddingValidation=true.

Application ID:

    com.example.cli.embeddingvalidation

Instrumentation application ID:

    com.example.cli.embeddingvalidation.test

This avoids replacing existing MoRAGBench installations or
interfering with their application data.

The same application and instrumentation APK artifacts were
installed on all three devices.

Application APK SHA-256:

    bcd6b8b54e51d6c3b82790715a601b5c1483aded0ddafc7e2dedac36b6b625d7

Instrumentation APK SHA-256:

    31703089b275af5cc84b8b8dd2fd48e1a884821b6f82ca7eea5c5c4e5b3dd65f

Both local APK checksums were verified again after completion
of the controlled experiments.

## Experimental methodology

### Test input

The same sentence as the historical investigation was used:

> The quick brown fox jumps over the lazy dog.

All three BGE configurations use the query prefix:

    Represent this sentence for searching relevant passages:

A trailing space separates the prefix from the sentence.
MiniLM and EmbeddingGemma use an empty query prefix.

### Threading and repetition protocol

Each configuration is evaluated independently using two modes:

- Default: no explicit intra-op thread count.
- Single: intra-op thread count explicitly set to 1.

Each mode initializes its own embedding session and generates
three embeddings using that session.

Two independent instrumentation executions per configuration
and device produce six vectors per threading mode.

The controlled dataset therefore contains:

- Seven successful configurations per device.
- Fourteen successful instrumentation executions per device.
- Forty-two successful instrumentation executions overall.
- Eighty-four embedding vectors per device.
- Two hundred and fifty-two embedding vectors overall.

EmbeddingGemma is attempted separately so that its tokenizer
failure cannot invalidate the other configurations' executions.

Android and Python use CPU execution and L2 normalization.
BGE uses CLS pooling and MiniLM uses attention-mask-aware mean
pooling for token-level outputs.

The Python reference uses CPUExecutionProvider and
ORT_ENABLE_ALL graph optimization.

### Numerical metrics

The analysis reports:

- Exact numerical equality.
- Cosine similarity.
- Maximum absolute component-wise difference.
- Minimum pairwise cosine similarity within each threading mode.
- Maximum pairwise absolute difference within each threading mode.
- L2 norm.

Default-threaded embeddings are additionally compared against
the first single-threaded embedding for the same configuration
and device.

Cross-device comparisons use the first single-threaded vector
from each device after establishing within-device repeatability.

Vectors from different devices are not pooled when calculating
within-device repeatability.

## Model artifacts

All eight model and tokenizer pairs were verified using SHA-256
checksums on the Python host and each Android device.

| Configuration | Local model directory (canonical name) |
|---|---|
| BGE-small FP32 | bge-small-en-v1.5_float32 |
| BGE-base FP32 | bge-base-en-v1.5_float32 |
| BGE-large FP32 | bge-large-en-v1.5_float32 |
| MiniLM-L6 FP32 | all-minilm-l6-v2_float32 |
| MiniLM-L6 INT8 | all-minilm-l6-v2_int8 |
| MiniLM-L12 FP32 | all-minilm-l12-v2_float32 |
| MiniLM-L12 INT8 | all-minilm-l12-v2_int8 |
| EmbeddingGemma FP32 | embeddinggemma_float32 |

### Model SHA-256 checksums

BGE-small FP32:

    828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35

BGE-base FP32:

    9bc579acdba21c253c62a9bf866891355a63ffa3442b52c8a37d75b2ccb91848

BGE-large FP32:

    69ed3f810d3b6d13f70dff9ca89966f39c0a0e877fb88211be7bcc070df2a2ce

MiniLM-L6 FP32:

    6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452

MiniLM-L6 INT8:

    4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474

MiniLM-L12 FP32:

    84c56795d395593cbee215e2d635a8f0ad3199ae99f99299c44cf1eaecff3ad4

MiniLM-L12 INT8:

    d37479e69ddcb2f7af2ae225a41cb57b0b6fd547dd8740aef4f0c8e5b41d4fcf

EmbeddingGemma FP32:

    46292c91c67bde3478820b1fd8e53ff1866d85db27a729523223d7cca4aebd71

### Tokenizer SHA-256 checksums

All three BGE configurations:

    d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66

All four MiniLM configurations:

    be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037

EmbeddingGemma FP32:

    4dda02faaf32bc91031dc8c88457ac272b00c1016cc679757d1c441b248b9c47

## Dataset integrity

All 252 controlled embedding JSON files were independently
checked for:

- Exact expected filenames.
- Model and precision metadata.
- Threading mode and requested intra-op thread count.
- Repetition index.
- Input text and query prefix.
- Pooling and normalization metadata.
- Expected embedding dimensions.
- Finite numerical values.
- L2 norm within 1e-6 of unity.

All checks passed.

The maximum observed absolute L2 norm error was
5.320668816644e-08.

These checks establish dataset integrity, not numerical
correctness of the embeddings.

## Results

### Within-device repeatability

The following counts compare each threading mode against the
first single-threaded vector of the corresponding configuration
and device.

| Configuration | OPPO default | OPPO single | OnePlus default | OnePlus single | Samsung default | Samsung single |
|---|---:|---:|---:|---:|---:|---:|
| BGE-small FP32 | 5/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| BGE-base FP32 | 3/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| BGE-large FP32 | 5/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| MiniLM-L6 FP32 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| MiniLM-L6 INT8 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| MiniLM-L12 FP32 | 5/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| MiniLM-L12 INT8 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| Total | 36/42 | 42/42 | 42/42 | 42/42 | 42/42 | 42/42 |

All 126 single-threaded vectors match their respective
within-device baselines.

Of the 126 default-threaded vectors, 120 match their respective
single-threaded baselines.

All six divergent default-threaded vectors occur on the OPPO.

These counts describe the collected sample and should not be
interpreted as estimates of general failure probabilities.

### OPPO default-threading deviations

| Configuration | Minimum pairwise cosine | Maximum pairwise absolute difference |
|---|---:|---:|
| BGE-small FP32 | 0.960507392946 | 0.106986642 |
| BGE-base FP32 | 0.966061115473 | 0.0291728824 |
| BGE-large FP32 | 0.986234726695 | 0.0166051835 |
| MiniLM-L12 FP32 | 0.908544918271 | 0.096754916 |

The remaining OPPO configurations exhibit exact repeatability
under both threading modes.

All OnePlus and Samsung configurations exhibit exact
repeatability under both threading modes.

### Individual divergent vectors

The following table reports every divergent default-threaded
vector in the controlled experiment, compared against Python.

Repetition indices are zero-based.

| Configuration | Run | Repetition | Cosine to Python | Maximum absolute difference |
|---|---:|---:|---:|---:|
| BGE-small FP32 | 1 | 0 | 0.960507403135 | 0.106986653 |
| BGE-base FP32 | 1 | 2 | 0.994053090431 | 0.0121885546 |
| BGE-base FP32 | 2 | 0 | 0.994708425596 | 0.0130457078 |
| BGE-base FP32 | 2 | 1 | 0.969765169722 | 0.0280799649 |
| BGE-large FP32 | 2 | 0 | 0.986234692321 | 0.016605198 |
| MiniLM-L12 FP32 | 1 | 1 | 0.908544923422 | 0.0967549596 |

The deviations are not restricted to the first inference
of an initialized session.

The results reproduce the historical BGE threading
inconsistency with an APK containing ONNX Runtime 1.25.0.

They also reproduce the preliminary MiniLM-L12 FP32
default-threading inconsistency.

A shared root cause has not been established.

### Android-to-Python single-thread comparison

The single-threaded embeddings are exactly repeatable within
each device, so the following metrics describe each device's
stable single-thread baseline.

| Configuration | OPPO cosine | OPPO max diff | OnePlus cosine | OnePlus max diff | Samsung cosine | Samsung max diff |
|---|---:|---:|---:|---:|---:|---:|
| BGE-small FP32 | 1.000000000000 | 1.59775478e-07 | 0.999999999999 | 1.69931444e-07 | 1.000000000000 | 1.59775478e-07 |
| BGE-base FP32 | 0.999999999998 | 2.35601001e-07 | 0.999999999997 | 3.49124843e-07 | 0.999999999998 | 2.35601001e-07 |
| BGE-large FP32 | 0.999999999999 | 1.70305803e-07 | 0.999999999999 | 1.62742243e-07 | 0.999999999999 | 1.70305803e-07 |
| MiniLM-L6 FP32 | 1.000000000000 | 1.70620587e-07 | 1.000000000000 | 1.62224723e-07 | 1.000000000000 | 1.70620587e-07 |
| MiniLM-L6 INT8 | 0.997797120365 | 0.0102672692 | 0.993130045624 | 0.0211025205 | 0.997797120365 | 0.0102672692 |
| MiniLM-L12 FP32 | 0.999999999999 | 1.77501041e-07 | 0.999999999999 | 1.77501041e-07 | 0.999999999999 | 1.77501041e-07 |
| MiniLM-L12 INT8 | 0.998174975869 | 0.00976669273 | 0.992618035972 | 0.0200605401 | 0.998174975869 | 0.00976669273 |

FP32 single-threaded embeddings agree closely with Python
across all three devices.

Both MiniLM INT8 configurations exhibit larger numerical
differences from their corresponding Python INT8 references.

The INT8 discrepancies are larger on the OnePlus than on
the OPPO or Samsung.

These observations do not establish the underlying numerical
cause or the impact on retrieval quality.

### Direct cross-device comparison

The first single-threaded vector from each device was compared
against the corresponding vector from each other device.

Seven configurations and three device pairs produce 21
cross-device comparisons.

| Configuration | OPPO vs Samsung exact | OPPO vs OnePlus cosine | OPPO vs OnePlus max diff |
|---|---|---:|---:|
| BGE-small FP32 | Yes | 1.000000000000 | 1.192092895508e-07 |
| BGE-base FP32 | Yes | 0.999999999998 | 2.719461917877e-07 |
| BGE-large FP32 | Yes | 0.999999999999 | 1.601874828339e-07 |
| MiniLM-L6 FP32 | Yes | 1.000000000000 | 1.210719347000e-07 |
| MiniLM-L6 INT8 | Yes | 0.992452696748 | 2.098411135375e-02 |
| MiniLM-L12 FP32 | Yes | 1.000000000000 | 1.452863216400e-07 |
| MiniLM-L12 INT8 | Yes | 0.992409402907 | 2.025482058525e-02 |

OPPO and Samsung produce exactly identical single-thread
embeddings for all seven successful configurations.

None of the OnePlus single-thread baselines is exactly
identical to the corresponding OPPO or Samsung baseline.

Because OPPO and Samsung baselines are identical, the
OnePlus-to-Samsung comparison metrics equal the corresponding
OnePlus-to-OPPO metrics.

Seven of the 21 cross-device comparisons are exact.

The FP32 cross-device differences are small, while the
INT8 differences are approximately five orders of magnitude
larger in maximum absolute component-wise difference.

Within-device repeatability does not imply cross-device
numerical equality.

The cause of the cross-device INT8 differences remains
unresolved.

### MiniLM tokenizer parity

Independent tokenizer instrumentation tests were executed
for all four MiniLM configurations on all three devices.

For each configuration, Android and Python tokenizer outputs
were compared element by element.

| Device | Input IDs | Attention masks | Token type IDs | Matching elements |
|---|---|---|---|---:|
| OPPO | 4/4 exact | 4/4 exact | 4/4 exact | 1536/1536 |
| OnePlus | 4/4 exact | 4/4 exact | 4/4 exact | 1536/1536 |
| Samsung | 4/4 exact | 4/4 exact | 4/4 exact | 1536/1536 |

Each array contains 128 elements.

All 36 arrays and all 4608 individual elements match exactly.

The observed embedding discrepancies persist despite the
tokenizer agreement established in these diagnostic executions.

These separate diagnostics do not retrospectively verify
every inference input or establish universal tokenizer
equivalence.

### Preliminary MiniLM-L12 INT8 observation

The preliminary OPPO investigation collected two divergent
MiniLM-L12 INT8 default-threaded embeddings during an
execution that subsequently aborted during EmbeddingGemma
tokenization.

Their cosine similarities against the single-threaded Android
baseline were 0.998676224719 and 0.999095167473.

The maximum absolute differences were 0.00794500112534
and 0.00595503760269, respectively.

The deviations occurred at repetitions 0 and 2.

This inconsistency was not reproduced in the controlled
three-device experiment.

The earlier evidence is retained because non-reproduction
in a finite sample does not invalidate a previously observed
deviation.

See the [preliminary OPPO report](embedding_consistency_oppo_preliminary.md)
for the complete methodology, numerical results and reproduction
instructions.

### EmbeddingGemma FP32

Two independent primary attempts were made on each device.

| Device | Failed attempts | Android embedding vectors |
|---|---:|---:|
| OPPO | 2/2 | 0 |
| OnePlus | 2/2 | 0 |
| Samsung | 2/2 | 0 |

All six primary attempts abort during native tokenization
with SIGABRT in libhftokenizer.so.

An additional supplementary OPPO attempt reproduces the
same failure.

Relevant crash signatures include:

- core::result::unwrap_failed
- AddedVocabulary::split_with_indices
- PreTokenizedString::split
- AddedVocabulary::extract_and_normalize
- HFTokenizer_tokenize
- SentenceEmbedding.encode

The failure occurs before ONNX inference for the failing
input. No Android EmbeddingGemma vectors were collected.

The underlying Rust panic reason remains unresolved.

See the [sanitized crash evidence](../embedding_threading_validation/embeddinggemma_crash_summary.md).

Raw crash logs and tombstones are excluded from the repository
because they may contain unrelated or sensitive diagnostic data.

### Separate EmbeddingGemma output-selection concern

The preliminary investigation identified a separate concern
in the current output-selection behavior.

The inspected ONNX artifact exposes last_hidden_state as its
first output and sentence_embedding as its second output.

The Android and Python validation paths select the first
output, although the Android configuration names
sentence_embedding.

A Python diagnostic comparison between normalized masked
mean pooling of last_hidden_state and normalized
sentence_embedding produced cosine similarity of approximately
0.033383.

This observation warrants separate investigation.

It does not explain the tokenizer crash, establish Android
numerical agreement, or establish retrieval quality.

## Interpretation and limitations

- The controlled experiment covers three devices and one input
  sentence.
- Each successful configuration has six measurements per
  threading mode and device.
- All seven successful configurations exhibit exact
  within-device single-thread repeatability in the collected
  sample.
- Default-threading inconsistency is reproduced on the OPPO
  for all three BGE configurations and MiniLM-L12 FP32.
- The absence of observed deviations on OnePlus and Samsung
  does not establish that these devices are universally
  unaffected.
- The preliminary MiniLM-L12 INT8 inconsistency is not
  reproduced in the controlled experiment.
- The observed deviations are not exclusive to FP32 models
  or restricted to the first inference.
- No universal FP32 threading policy can be inferred.
- The threading root cause remains unresolved.
- No controlled Android ONNX Runtime version comparison
  has been performed.
- Cross-device differences cannot be attributed solely to
  hardware.
- Cross-runtime numerical differences cannot be attributed
  solely to quantization.
- MiniLM tokenizer agreement is established only for the
  tested sentence and separate diagnostic executions.
- EmbeddingGemma Android numerical validation remains blocked.
- Retrieval quality, latency and resource consumption were
  not evaluated.

Further investigation should address the threading root cause,
controlled ONNX Runtime version comparisons, MiniLM INT8
numerical discrepancies, additional input sentences and
EmbeddingGemma tokenization and output selection.

## Reproduction

### Prerequisites

- Android device accessible through ADB.
- Python environment with the client dependencies installed.
- All required ONNX models and tokenizer artifacts.
- Android build environment configured for the repository.

Execute the following commands from the repository root.

### Build the isolated validation APKs

    (cd android && ./gradlew :cli:assembleDebug :cli:assembleDebugAndroidTest -PembeddingValidation=true)

The embeddingValidation property adds an application ID suffix
to the debug application. Normal builds retain the original
application ID when this property is omitted.

The isolated build is intended for the targeted embedding and
tokenizer validation instrumentation tests documented below.
The existing ExampleInstrumentedTest assumes the standard
application ID (com.example.cli), so running the complete
instrumentation suite against the isolated application is not
part of this validation procedure.

The standard debug application and instrumentation APKs were
also rebuilt successfully without the isolation property,
and their original application IDs were verified.

Install the application and instrumentation APKs:

    adb -s YOUR_DEVICE_SERIAL install -r \
      android/cli/build/outputs/apk/debug/cli-debug.apk

    adb -s YOUR_DEVICE_SERIAL install -r -t \
      android/cli/build/outputs/apk/androidTest/debug/cli-debug-androidTest.apk

Verify the registered instrumentation runner:

    adb -s YOUR_DEVICE_SERIAL shell pm list instrumentation

The expected runner is:

    com.example.cli.embeddingvalidation.test/androidx.test.runner.AndroidJUnitRunner

Do not uninstall an existing MoRAGBench installation to
resolve application signing conflicts.

### Android model provisioning

Create the application-private model directory:

    adb -s YOUR_DEVICE_SERIAL shell run-as \
      com.example.cli.embeddingvalidation \
      mkdir -p files/embedding_threading_models

The instrumentation expects the following filenames:

| Configuration | Model filename | Tokenizer filename |
|---|---|---|
| BGE-small FP32 | bge-small-model.onnx | bge-small-tokenizer.json |
| BGE-base FP32 | bge-base-model.onnx | bge-base-tokenizer.json |
| BGE-large FP32 | bge-large-model.onnx | bge-large-tokenizer.json |
| MiniLM-L6 FP32 | minilm-l6-float32-model.onnx | minilm-l6-float32-tokenizer.json |
| MiniLM-L6 INT8 | minilm-model.onnx | minilm-tokenizer.json |
| MiniLM-L12 FP32 | minilm-l12-float32-model.onnx | minilm-l12-float32-tokenizer.json |
| MiniLM-L12 INT8 | minilm-l12-int8-model.onnx | minilm-l12-int8-tokenizer.json |
| EmbeddingGemma FP32 | embeddinggemma-float32-model.onnx | embeddinggemma-float32-tokenizer.json |

Use adb push to transfer each artifact to a temporary
location under /data/local/tmp, then use run-as to copy
it into the isolated application's private directory.

For example, provision the BGE-small model:

    adb -s YOUR_DEVICE_SERIAL push \
      client/task_files/embedding/bge-small-en-v1.5_float32/model.onnx \
      /data/local/tmp/bge-small-model.onnx

    adb -s YOUR_DEVICE_SERIAL shell run-as \
      com.example.cli.embeddingvalidation \
      cp -n /data/local/tmp/bge-small-model.onnx \
      files/embedding_threading_models/bge-small-model.onnx

Verify the destination checksum:

    adb -s YOUR_DEVICE_SERIAL shell run-as \
      com.example.cli.embeddingvalidation \
      sha256sum files/embedding_threading_models/bge-small-model.onnx

Compare the result against the documented model checksum
before removing the temporary file.

Repeat for all required model and tokenizer artifacts.

### Run embedding validation

The supported configuration identifiers are:

    bge-small-en-v1.5_float32
    bge-base-en-v1.5_float32
    bge-large-en-v1.5_float32
    all-minilm-l6-v2_float32
    all-minilm-l6-v2_int8
    all-minilm-l12-v2_float32
    all-minilm-l12-v2_int8
    embeddinggemma_float32

Run each configuration independently.

For example:

    adb -s YOUR_DEVICE_SERIAL shell am instrument -w \
      -e class com.example.cli.EmbeddingThreadingValidationTest \
      -e embedding_models bge-small-en-v1.5_float32 \
      com.example.cli.embeddingvalidation.test/androidx.test.runner.AndroidJUnitRunner

Each successful execution produces six JSON files:
three default-threaded and three single-threaded embeddings.

Android embedding results are written to:

    /sdcard/Android/data/com.example.cli.embeddingvalidation/files/embedding_threading_validation/

Collect the six configuration-specific files immediately
after each execution, before repeating the same configuration.

Subsequent executions overwrite existing output filenames.

For example, using a shell that supports brace expansion:

    mkdir -p results/run_1

    adb -s YOUR_DEVICE_SERIAL pull \
      /sdcard/Android/data/com.example.cli.embeddingvalidation/files/embedding_threading_validation/bge-small-en-v1.5_float32_{default,single}_{0,1,2}.json \
      results/run_1/

Repeat the instrumentation independently and collect the
second execution's files in results/run_2/.

Repeat this procedure for all seven successful configurations
on each device, keeping each device's results separate.

Run EmbeddingGemma independently. Its current tokenizer
failure must not interrupt the other configurations.

The instrumentation retains its original default model
selection when embedding_models is omitted.

### Preserved controlled datasets

All directories below are relative to
client/embedding_threading_validation/.

| Device | First execution dataset | Second execution dataset |
|---|---|---|
| OPPO | coverage_oppo_controlled_run_1 | coverage_oppo_controlled_run_2 |
| OnePlus | coverage_oneplus_run_1 | coverage_oneplus_run_2 |
| Samsung | coverage_samsung_run_1 | coverage_samsung_run_2 |

Each directory contains 42 embedding JSON files.

The controlled dataset contains 252 embedding JSON files
in total.

The preliminary OPPO datasets remain separate.

### Reproduce Android-to-Python comparisons

Run the Python validator separately for each device.

For example, reproduce the controlled OPPO analysis:

    python client/validate_embedding_threading.py \
      --run-dirs \
      client/embedding_threading_validation/coverage_oppo_controlled_run_1 \
      client/embedding_threading_validation/coverage_oppo_controlled_run_2 \
      --model bge-small-en-v1.5_float32 \
      --model bge-base-en-v1.5_float32 \
      --model bge-large-en-v1.5_float32 \
      --model all-minilm-l6-v2_float32 \
      --model all-minilm-l6-v2_int8 \
      --model all-minilm-l12-v2_float32 \
      --model all-minilm-l12-v2_int8

Substitute the corresponding OnePlus and Samsung result
directories to reproduce their analyses.

Do not combine directories from different devices in a
within-device repeatability analysis.

The original Python model identifiers remain supported
as aliases for the historical configurations.

### Reproduce direct cross-device comparisons

The following Python code compares the preserved
single-thread baselines:

    import json
    from itertools import combinations
    from pathlib import Path
    import numpy as np

    root = Path("client/embedding_threading_validation")

    devices = {
        "OPPO": "coverage_oppo_controlled_run_1",
        "OnePlus": "coverage_oneplus_run_1",
        "Samsung": "coverage_samsung_run_1",
    }

    configs = (
        "bge-small-en-v1.5_float32",
        "bge-base-en-v1.5_float32",
        "bge-large-en-v1.5_float32",
        "all-minilm-l6-v2_float32",
        "all-minilm-l6-v2_int8",
        "all-minilm-l12-v2_float32",
        "all-minilm-l12-v2_int8",
    )

    for config in configs:
        vectors = {}

        for device, directory in devices.items():
            path = root / directory / f"{config}_single_0.json"
            data = json.loads(path.read_text())
            vectors[device] = np.asarray(
                data["embedding"], dtype=np.float64
            )

        for first, second in combinations(devices, 2):
            a, b = vectors[first], vectors[second]
            assert a.shape == b.shape

            cosine = np.dot(a, b) / (
                np.linalg.norm(a) * np.linalg.norm(b)
            )

            print(
                config, first, second,
                "exact=", np.array_equal(a, b),
                "cosine=", f"{cosine:.12f}",
                "max_diff=", f"{np.max(np.abs(a-b)):.12e}",
            )

The preserved dataset produces 21 comparisons,
of which seven are exactly equal.

### Reproduce MiniLM tokenizer diagnostics

Run the tokenizer instrumentation independently for
each of the four MiniLM configuration identifiers.

For example:

    adb -s YOUR_DEVICE_SERIAL shell am instrument -w \
      -e class com.example.cli.EmbeddingTokenizerValidationTest \
      -e embedding_model all-minilm-l6-v2_float32 \
      com.example.cli.embeddingvalidation.test/androidx.test.runner.AndroidJUnitRunner

Repeat with:

    all-minilm-l6-v2_int8
    all-minilm-l12-v2_float32
    all-minilm-l12-v2_int8

Tokenizer JSON files are written to:

    /sdcard/Android/data/com.example.cli.embeddingvalidation/files/embedding_tokenizer_validation/

The MiniLM-L6 INT8 diagnostic retains its historical
output filename, minilm_android_tokens.json.

The remaining filenames use the configuration identifier
followed by _android_tokens.json.

Retrieve all four files for each device.

The preserved tokenizer datasets are:

- coverage_oppo_controlled_tokenizer/
- coverage_oneplus_tokenizer/
- coverage_samsung_tokenizer/

These directories are located under
client/embedding_threading_validation/.

The following Python code reproduces the comparisons:

    import json
    from pathlib import Path
    from tokenizers import Tokenizer

    root = Path("client/embedding_threading_validation")
    models = Path("client/task_files/embedding")
    sentence = "The quick brown fox jumps over the lazy dog."

    configs = {
        "all-minilm-l6-v2_int8": (
            "all-minilm-l6-v2_int8",
            "minilm_android_tokens.json",
        ),
        "all-minilm-l6-v2_float32": (
            "all-minilm-l6-v2_float32",
            "all-minilm-l6-v2_float32_android_tokens.json",
        ),
        "all-minilm-l12-v2_float32": (
            "all-minilm-l12-v2_float32",
            "all-minilm-l12-v2_float32_android_tokens.json",
        ),
        "all-minilm-l12-v2_int8": (
            "all-minilm-l12-v2_int8",
            "all-minilm-l12-v2_int8_android_tokens.json",
        ),
    }

    arrays = 0
    elements = 0

    for directory in (
        "coverage_oppo_controlled_tokenizer",
        "coverage_oneplus_tokenizer",
        "coverage_samsung_tokenizer",
    ):
        for config, (model_dir, filename) in configs.items():
            android = json.loads(
                (root / directory / filename).read_text()
            )
            assert android["input_text"] == sentence

            tokenizer = Tokenizer.from_file(
                str(models / model_dir / "tokenizer.json")
            )
            encoded = tokenizer.encode(sentence)

            for field, expected in {
                "ids": encoded.ids,
                "attention_mask": encoded.attention_mask,
                "token_type_ids": encoded.type_ids,
            }.items():
                assert android[field] == expected, (
                    directory, config, field
                )
                arrays += 1
                elements += len(expected)

    print("Matching arrays:", arrays)
    print("Matching elements:", elements)

The preserved datasets produce 36 matching arrays
and 4608 matching individual elements.

### Reproduce the EmbeddingGemma blocker

Run EmbeddingGemma separately:

    adb -s YOUR_DEVICE_SERIAL shell am instrument -w \
      -e class com.example.cli.EmbeddingThreadingValidationTest \
      -e embedding_models embeddinggemma_float32 \
      com.example.cli.embeddingvalidation.test/androidx.test.runner.AndroidJUnitRunner

The tested artifact currently reproduces a native tokenizer
crash on all three devices.

Inspect the Android crash log locally. Do not publish complete
logcat captures or tombstones without reviewing and sanitizing
their contents.

### Python regression tests

Run the validator-specific unit tests:

    python -m unittest discover -s client/tests -p 'test_validate_embedding_threading.py' -v

Run the complete client Python test suite:

    (cd client/tests && python -m unittest discover -v)

The validator-specific tests require neither Android devices
nor downloaded model artifacts.
