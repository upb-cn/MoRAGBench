package com.example.cli

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.ml.shubham0204.sentence_embeddings.HFTokenizer
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class EmbeddingTokenizerValidationTest {

    @Test
    fun captureMiniLMTokenization() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        data class TokenizerConfig(
            val model: String,
            val tokenizerFilename: String,
            val outputFilename: String
        )

        val configurations = mapOf(
            "all-minilm-l6-v2_int8" to TokenizerConfig(
                "all-minilm-l6-v2",
                "minilm-tokenizer.json",
                "minilm_android_tokens.json"
            ),
            "all-minilm-l6-v2_float32" to TokenizerConfig(
                "all-minilm-l6-v2",
                "minilm-l6-float32-tokenizer.json",
                "all-minilm-l6-v2_float32_android_tokens.json"
            ),
            "all-minilm-l12-v2_float32" to TokenizerConfig(
                "all-minilm-l12-v2",
                "minilm-l12-float32-tokenizer.json",
                "all-minilm-l12-v2_float32_android_tokens.json"
            ),
            "all-minilm-l12-v2_int8" to TokenizerConfig(
                "all-minilm-l12-v2",
                "minilm-l12-int8-tokenizer.json",
                "all-minilm-l12-v2_int8_android_tokens.json"
            )
        )

        val requestedModel = InstrumentationRegistry.getArguments()
            .getString("embedding_model") ?: "all-minilm-l6-v2_int8"

        val config = requireNotNull(configurations[requestedModel]) {
            "Unknown tokenizer configuration: '$requestedModel'. " +
                "Available: ${configurations.keys.joinToString(", ")}"
        }

        val tokenizerFile = File(
            context.filesDir,
            "embedding_threading_models/${config.tokenizerFilename}"
        )
        check(tokenizerFile.isFile) { "Missing tokenizer: $tokenizerFile" }

        val text = "The quick brown fox jumps over the lazy dog."
        val tokenizer = HFTokenizer(tokenizerFile.readBytes())

        try {
            val tokens = tokenizer.tokenize(text)
            val result = JSONObject().apply {
                put("model", config.model)
                put("input_text", text)
                put("ids", JSONArray(tokens.ids.toList()))
                put("attention_mask", JSONArray(tokens.attentionMask.toList()))
                put("token_type_ids", JSONArray(tokens.tokenTypeIds.toList()))
            }

            val outputDir = File(
                context.getExternalFilesDir(null),
                "embedding_tokenizer_validation"
            )
            check(outputDir.exists() || outputDir.mkdirs())

            File(outputDir, config.outputFilename).writeText(result.toString())
        } finally {
            tokenizer.close()
        }
    }
}
