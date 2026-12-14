# EmbeddingGemma FP32 crash evidence

Controlled Android embedding validation.
Two primary attempts per device.

The following summaries retain only selected crash signatures.
They are not verbatim or complete stack traces.

## OPPO CPH2791

### Attempt 1

- `SIGABRT`
- `core::result::unwrap_failed`
- `AddedVocabulary::split_with_indices`
- `PreTokenizedString::split`
- `AddedVocabulary::extract_and_normalize`
- `HFTokenizer_tokenize`
- `SentenceEmbedding.encode`

### Attempt 2

- `SIGABRT`
- `core::result::unwrap_failed`
- `AddedVocabulary::split_with_indices`
- `PreTokenizedString::split`
- `AddedVocabulary::extract_and_normalize`
- `HFTokenizer_tokenize`
- `SentenceEmbedding.encode`

## OnePlus CPH2653

### Attempt 1

- `SIGABRT`
- `core::result::unwrap_failed`
- `AddedVocabulary::split_with_indices`
- `PreTokenizedString::split`
- `AddedVocabulary::extract_and_normalize`
- `HFTokenizer_tokenize`
- `SentenceEmbedding.encode`

### Attempt 2

- `SIGABRT`
- `core::result::unwrap_failed`
- `AddedVocabulary::split_with_indices`
- `PreTokenizedString::split`
- `AddedVocabulary::extract_and_normalize`
- `HFTokenizer_tokenize`
- `SentenceEmbedding.encode`

## Samsung SM-S948B

### Attempt 1

- `SIGABRT`
- `core::result::unwrap_failed`
- `AddedVocabulary::split_with_indices`
- `PreTokenizedString::split`
- `AddedVocabulary::extract_and_normalize`
- `HFTokenizer_tokenize`
- `SentenceEmbedding.encode`

### Attempt 2

- `SIGABRT`
- `core::result::unwrap_failed`
- `AddedVocabulary::split_with_indices`
- `PreTokenizedString::split`
- `AddedVocabulary::extract_and_normalize`
- `HFTokenizer_tokenize`
- `SentenceEmbedding.encode`

## Interpretation and limitations

- All six primary attempts failed with a native tokenizer crash.
- No EmbeddingGemma embedding vectors were collected.
- An additional OPPO attempt reproduced the failure.
- The underlying Rust panic reason remains undetermined.
- These observations do not establish an ONNX inference defect.
- Complete raw logs are retained privately and excluded from Git.
