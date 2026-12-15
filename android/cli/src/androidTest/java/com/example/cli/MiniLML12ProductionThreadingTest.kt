package com.example.cli

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.onnxtok.EmbeddingGenerator
import com.example.shared.SupportedEmbeddingModels
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class MiniLML12ProductionThreadingTest {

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
}
