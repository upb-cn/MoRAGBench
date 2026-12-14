package com.example.cli

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.onnxtok.EmbeddingGenerator
import com.example.shared.SupportedEmbeddingModels
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class EmbeddingThreadingValidationTest {

    @Test
    fun validateMiniLML12ProductionThreading() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val baseDir = File(context.filesDir, "embedding_threading_models")
        val original = SupportedEmbeddingModels.findByName("all-minilm-l12-v2")

        assertEquals(1, original.intraOpNumThreads)

        for (dtype in listOf("float32", "int8")) {
            val modelFile = File(baseDir, "minilm-l12-$dtype-model.onnx")
            val tokenizerFile = File(baseDir, "minilm-l12-$dtype-tokenizer.json")

            check(modelFile.isFile) { "Missing model: $modelFile" }
            check(tokenizerFile.isFile) { "Missing tokenizer: $tokenizerFile" }

            val config = original.copy(
                modelPath = modelFile.absolutePath,
                tokenizerPath = tokenizerFile.absolutePath
            )

            val inputText = config.queryPrefix +
                "The quick brown fox jumps over the lazy dog."

            var baseline: FloatArray? = null

            repeat(2) {
                EmbeddingGenerator(context).use { generator ->
                    generator.initialize(
                        embeddingModel = config,
                        backend = "cpu",
                        normalizeEmbeddings = true
                    )

                    repeat(3) {
                        val vector = generator.generate(inputText)
                        assertEquals(384, vector.size)
                        check(vector.all { it.isFinite() })
                        check(vector.any { it != 0f })

                        val reference = baseline
                        if (reference == null) {
                            baseline = vector.copyOf()
                        } else {
                            check(reference.contentEquals(vector)) {
                                "Inconsistent MiniLM-L12 $dtype embedding"
                            }
                        }
                    }
                }
            }
        }
    }

    @Test
    fun compareDefaultAndSingleThreadEmbeddings() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val baseDir = File(context.filesDir, "embedding_threading_models")
        val outputDir = File(context.getExternalFilesDir(null), "embedding_threading_validation")
        check(outputDir.exists() || outputDir.mkdirs())

        val sentence = "The quick brown fox jumps over the lazy dog."

        data class TestModel(
            val name: String,
            val dtype: String,
            val expectedDim: Int,
            val modelFilename: String,
            val tokenizerFilename: String
        )

        val defaultModels = listOf(
            TestModel("bge-small-en-v1.5", "float32", 384, "bge-small-model.onnx", "bge-small-tokenizer.json"),
            TestModel("bge-base-en-v1.5", "float32", 768, "bge-base-model.onnx", "bge-base-tokenizer.json"),
            TestModel("all-minilm-l6-v2", "int8", 384, "minilm-model.onnx", "minilm-tokenizer.json")
        )

        val additionalModels = listOf(
            TestModel("bge-large-en-v1.5", "float32", 1024, "bge-large-model.onnx", "bge-large-tokenizer.json"),
            TestModel("all-minilm-l6-v2", "float32", 384, "minilm-l6-float32-model.onnx", "minilm-l6-float32-tokenizer.json"),
            TestModel("all-minilm-l12-v2", "float32", 384, "minilm-l12-float32-model.onnx", "minilm-l12-float32-tokenizer.json"),
            TestModel("all-minilm-l12-v2", "int8", 384, "minilm-l12-int8-model.onnx", "minilm-l12-int8-tokenizer.json"),
            TestModel("embeddinggemma", "float32", 768, "embeddinggemma-float32-model.onnx", "embeddinggemma-float32-tokenizer.json")
        )

        val availableModels = (defaultModels + additionalModels)
            .associateBy { "${it.name}_${it.dtype}" }

        val requestedModels = InstrumentationRegistry.getArguments()
            .getString("embedding_models")

        val models = if (requestedModels == null) {
            defaultModels
        } else {
            requestedModels.split(",")
                .map { it.trim() }
                .distinct()
                .map { key ->
                    requireNotNull(availableModels[key]) {
                        "Unknown embedding configuration: '$key'. " +
                            "Available: ${availableModels.keys.joinToString(", ")}"
                    }
                }
        }

        for ((name, dtype, expectedDim, modelFilename, tokenizerFilename) in models) {
            val modelFile = File(baseDir, modelFilename)
            val tokenizerFile = File(baseDir, tokenizerFilename)

            check(modelFile.isFile) { "Missing model: $modelFile" }
            check(tokenizerFile.isFile) { "Missing tokenizer: $tokenizerFile" }

            val original = SupportedEmbeddingModels.findByName(name)
            val inputText = original.queryPrefix + sentence

            for ((threadLabel, threadCount) in listOf(
                "default" to null,
                "single" to 1
            )) {
                val config = original.copy(
                    modelPath = modelFile.absolutePath,
                    tokenizerPath = tokenizerFile.absolutePath,
                    intraOpNumThreads = threadCount
                )

                EmbeddingGenerator(context).use { generator ->
                    generator.initialize(
                        embeddingModel = config,
                        backend = "cpu",
                        normalizeEmbeddings = true
                    )

                    repeat(3) { repetition ->
                        val vector = generator.generate(inputText)
                        assertEquals(expectedDim, vector.size)

                        val result = JSONObject().apply {
                            put("model", name)
                            put("dtype", dtype)
                            put("threading", threadLabel)
                            put("intra_op_threads", threadCount ?: JSONObject.NULL)
                            put("repetition", repetition)
                            put("input_text", inputText)
                            put("pooling", original.poolingStrategy.name)
                            put("normalized", true)
                            put("embedding", JSONArray(vector.map { it.toDouble() }))
                        }

                        File(
                            outputDir,
                            "${name}_${dtype}_${threadLabel}_${repetition}.json"
                        ).writeText(result.toString())
                    }
                }
            }
        }
    }
}
