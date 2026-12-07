package com.example.cli

import DownstreamTask
import TaskConfig
import android.content.Context
import android.os.SystemClock
import com.example.cli.BenchmarkManager.getDB
import com.example.cli.CacheManager.buildTaskSignature
import com.example.cli.CacheManager.hashSignature
import com.example.cli.Progress.ProgressPhase
import com.example.cli.Progress.State
import com.example.cli.Progress.TaskProgress
import com.example.faiss.EmbeddingDb
import com.example.faiss.EmbeddingRow
import com.example.faiss.FaissIndex
import com.example.faiss.PendingChunk
import com.example.local_llm.GenerationMetrics
import com.example.local_llm.LocalLLM
import com.example.local_llm.PromptIntent
import com.example.local_llm.TokenizerSource
import com.example.onnxtok.EmbeddingGenerator
import com.example.onnxtok.EmbeddingModel
import com.example.onnxtok.ExternalTokenizerSource
import com.example.onnxtok.TextChunker
import com.example.shared.ModelPathOverrides
import com.example.shared.SupportedEmbeddingModels
import com.example.shared.SupportedLLMs
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonPrimitive
import java.io.File


// Default number of vectors copied into the native training buffer per step
private const val DEFAULT_TRAIN_BATCH_SIZE = 2000
class TaskBenchmark(private val context: Context) {
    private val benchmarkScope = CoroutineScope(
        SupervisorJob() + Dispatchers.Default
    )
    private var benchmarkJob: Job? = null

    private val taskConfig: TaskConfig
        get() {
            val parser = Parser(context)
            return parser.readTaskConfig()
        }

    private val parser: Parser
        get() {
            val parser = Parser(context)
            return parser
        }

    var progress: TaskProgress = TaskProgress()
    val overallMetrics: OverallMetrics = OverallMetrics()

    lateinit var textChunker: TextChunker

    fun getHash(task: DownstreamTask): String {
        val signature = buildTaskSignature(taskConfig, task)
        val hash = hashSignature(signature)

        return hash
    }

    fun stop() {
        benchmarkJob?.cancel()
        benchmarkJob = null
    }

    fun start(resume: Boolean = false) {
        val taskName = taskConfig.downstreamTask.name

        // Init Logger
        val logDir = context.getExternalFilesDir(null)!!
            .resolve(Constants.TASK_RESULTS_DIR)
            .resolve(taskName)
        FileLogger.init(logDir)

        // Check if progress is initialized
        val progressSnapshot = progress.getSnapshot()
        if (progressSnapshot != null && progressSnapshot.overallState == State.RUNNING) return

        // Record start time
        val benchmarkTimeStart = System.nanoTime()

        // Clean up old result files if not resuming
        if (!resume) {
            val resultsDir = context.getExternalFilesDir(null)!!
                .resolve(Constants.TASK_RESULTS_DIR)
                .resolve(taskName)
            resultsDir.listFiles()?.forEach { it.delete() }
        }

        // ****** Read downstream tasks ******
        val taskFiles = parser.readDownstreamTaskFiles(taskName)

        benchmarkJob = benchmarkScope.launch {
            var hardwareMetricsEngine: HardwareMetricsEngine? = null
            var metricsSaved = false
            try {
                // Init progress
                val downstreamTask = taskConfig.downstreamTask
                progress.init(downstreamTask)

                // Start metrics engine
                hardwareMetricsEngine = HardwareMetricsEngine(
                    context = context,
                    scope = benchmarkScope,
                    intervalMs = 20L
                ).also { it.start() }

                // Run the benchmark
                runBenchmark(taskFiles, downstreamTask,resume)

                // Write the files before reporting COMPLETED, so the client finds them
                saveOverallAndHardwareMetrics(taskName, resume, completed = true,
                    hardwareMetricsEngine, benchmarkTimeStart)
                metricsSaved = true

                // Update progress: Complete
                progress.complete()
            } catch (e: Exception) {
                // Also catches the CancellationException from stop()
                // Update progress: Fail
                progress.fail(e.stackTraceToString())
            } finally {
                // Stopped (stop()) or failed run: still write overall / hardware metrics
                // (with completed = false), like faiss_metrics.json.
                // NonCancellable: the write must not be skipped by the cancellation itself.
                if (!metricsSaved) {
                    withContext(NonCancellable) {
                        try {
                            saveOverallAndHardwareMetrics(taskName, resume, completed = false,
                                hardwareMetricsEngine, benchmarkTimeStart)
                        } catch (e: Exception) {
                            android.util.Log.w("TaskBenchmark", "Could not write overall/hardware metrics", e)
                        }
                    }
                }
            }
        }
    }

    // Writes overall.json and hardware_metrics.json
    // (or overall_resume_N.json / hardware_metrics_resume_N.json on resume).
    private fun saveOverallAndHardwareMetrics(
        taskName: String,
        resume: Boolean,
        completed: Boolean,
        hardwareMetricsEngine: HardwareMetricsEngine?,
        benchmarkTimeStart: Long
    ) {
        // Stop metrics engine (also stops its sampling job after stop() / a failure)
        val metricsResult = hardwareMetricsEngine?.stop()
            ?.copy(resumed = resume, completed = completed)

        // Update overall metrics
        val benchmarkTimeEnd = System.nanoTime()
        overallMetrics.benchmarkTimeMs = (benchmarkTimeEnd - benchmarkTimeStart) / 1_000_000L
        overallMetrics.indexSource = progress.getIndexSource()
        overallMetrics.resumed = resume
        overallMetrics.completed = completed

        val resultsDir = context.getExternalFilesDir(null)!!
            .resolve(Constants.TASK_RESULTS_DIR)
            .resolve(taskName)

        // Determine file names based on resume count
        val overallFileName = if (!resume) Constants.OVERALL_METRICS_FILE
            else nextResumeFileName(resultsDir, Constants.OVERALL_METRICS_FILE)
        writeMetricsToFile(overallMetrics, resultsDir.resolve(overallFileName))

        // Save hardware metrics JSON (missing only if the engine never started)
        if (hardwareMetricsEngine != null && metricsResult != null) {
            val hardwareFileName = if (!resume) Constants.HARDWARE_METRICS_FILE
                else nextResumeFileName(resultsDir, Constants.HARDWARE_METRICS_FILE)
            hardwareMetricsEngine.writeMetricsJson(metricsResult, resultsDir.resolve(hardwareFileName))
        }
    }

    private fun nextResumeFileName(resultsDir: File, baseFileName: String): String {
        val base = baseFileName.removeSuffix(".json")
        val highest = resultsDir.listFiles().orEmpty()
            .mapNotNull { it.name.substringAfter("${base}_resume_", "").removeSuffix(".json").toIntOrNull() }
            .maxOrNull() ?: 0
        return "${base}_resume_${highest + 1}.json"
    }

    // Reads the FAISS stats and writes faiss_metrics.json
    // (or faiss_metrics_resume_N.json on resume, like the other metric files).
    private fun saveFaissMetrics(
        faissIndex: FaissIndex,
        faissMetrics: FaissMetrics,
        downstreamTask: DownstreamTask,
        resume: Boolean
    ) {
        // If reading the stats fails, log a warning and keep going,
        // so a finished benchmark is not marked as failed.
        try {
            when (faissIndex.currentIndexType) {
                FaissIndex.IndexType.FLAT -> {
                    faissMetrics.flatStats = faissIndex.getFlatStats()
                }
                FaissIndex.IndexType.HNSW -> {
                    faissMetrics.hnswStats = faissIndex.getHnswStats()
                }
                FaissIndex.IndexType.IVF -> {
                    faissMetrics.ivfStats = faissIndex.getIvfStats()
                }
                FaissIndex.IndexType.IVFSQ8 -> {
                    faissMetrics.ivfStats = faissIndex.getIvfStats()
                }
                FaissIndex.IndexType.IVFPQ -> {
                    faissMetrics.ivfPqStats = faissIndex.getIvfPqStats()
                }
                FaissIndex.IndexType.BINARY_FLAT -> {
                    faissMetrics.binaryStats = faissIndex.getBinaryStats()
                }
                FaissIndex.IndexType.BINARY_IVF -> {
                    faissMetrics.binaryStats = faissIndex.getBinaryStats()
                }
                FaissIndex.IndexType.NONE -> {
                    // No index was built (aug_method = "none"): leave the stats empty
                }
            }
        } catch (e: Exception) {
            android.util.Log.w("FAISS", "Could not read FAISS stats", e)
            LiveLogger.info("WARNING: FAISS stats could not be read: ${e.message}")
        }

        val faissResultsDir = context.getExternalFilesDir(null)!!
            .resolve(Constants.TASK_RESULTS_DIR)
            .resolve(downstreamTask.name)
        val faissFileName = if (!resume) Constants.FAISS_SETUP_FILE
            else nextResumeFileName(faissResultsDir, Constants.FAISS_SETUP_FILE)
        writeMetricsToFile(faissMetrics, faissResultsDir.resolve(faissFileName))
    }

    private suspend fun runBenchmark(
        taskFiles: Map<String, JsonElement>,
        downstreamTask: DownstreamTask,
        resume: Boolean = false
    ) {
        // ****** Initialize embedding model ******
        LiveLogger.info("Initializing embedding model...")
        val embeddingInitStart = System.nanoTime()

        val embeddingConfig = taskConfig.ragPipeline.embedding
        val embeddingModel: EmbeddingModel = SupportedEmbeddingModels.findByName(embeddingConfig.modelName)

        // Append baseDir path to modelPath and tokenizerPath
        val baseDir = context.getExternalFilesDir(null)!!.resolve(Constants.TASK_BASE_DIR)
        val embeddingFolderName = "${embeddingConfig.modelName}_${embeddingConfig.dtype}"
        embeddingModel.modelPath = File(baseDir, "embedding/$embeddingFolderName/model.onnx").canonicalPath
        embeddingModel.tokenizerPath = File(baseDir, "embedding/$embeddingFolderName/tokenizer.json").canonicalPath

        // Log to verify correct model is being used
        LiveLogger.info("Loading embedding model from: ${embeddingModel.modelPath}")
        LiveLogger.info("Loading tokenizer from: ${embeddingModel.tokenizerPath}")

        val embeddingGenerator = EmbeddingGenerator(context)
        embeddingGenerator.initialize(embeddingModel, backend = embeddingConfig.backend)

        // Record the embedding execution configuration used for this benchmark.
        overallMetrics.embeddingBackend = embeddingConfig.backend
        overallMetrics.embeddingIntraOpNumThreads =
            if (embeddingConfig.backend.equals("cpu", ignoreCase = true)) {
                embeddingModel.intraOpNumThreads
            } else {
                null
            }

        // Update overall metrics
        val embeddingInitEnd = System.nanoTime()
        overallMetrics.embeddingInitTimeMs = (embeddingInitEnd - embeddingInitStart) / 1_000_000L
        LiveLogger.info("Embedding model initialized in ${overallMetrics.embeddingInitTimeMs / 1000} s")

        // Set tokenizer path
        val embeddingTokenizerPath = parser.getTokenizerPath(
            taskConfig.ragPipeline.embedding.modelName,
            taskConfig.ragPipeline.embedding.dtype
        )

        // ****** Initialize LLM ******
        LiveLogger.info("Initializing LLM...")
        val llmInitStart = System.nanoTime()

        val llmConfig = taskConfig.ragPipeline.llm

        // Prepare llm Dir
        val llmDir = context.getExternalFilesDir(null)!!
            .resolve(Constants.LLM_DIR)
            .resolve("${llmConfig.modelName}_${llmConfig.dtype}")

        // Get model and tokenizer paths
        val modelPath = llmDir.resolve("model.onnx").canonicalPath
        val tokenizerPath = llmDir.resolve("tokenizer.json").canonicalPath

        // Get model config
        val config = SupportedLLMs.findByName(
            context,
            "${llmConfig.modelName}-${llmConfig.dtype}",
            overrides = ModelPathOverrides(
                modelPath = modelPath,
                tokenizer = TokenizerSource.File(tokenizerPath),
            )
        )
        // Change some configurations based on config
        config.backend = llmConfig.backend
        config.temperature = llmConfig.temp.toFloat()
        config.topP = llmConfig.topP.toFloat()
        config.topK = llmConfig.topK
        config.doSample = llmConfig.useSampling
        config.repetitionPenalty = llmConfig.repetitionPenalty.toFloat()
        config.defaultSystemPrompt = llmConfig.systemPrompt
        config.kvWindow = llmConfig.kvWindow
        config.prefillChunkSize = llmConfig.prefillChunkSize

        // init llm
        val llm = LocalLLM(context, config)
        llm.initialize()

        // Update overall metrics
        val llmInitEnd = System.nanoTime()
        overallMetrics.llmInitTimeMs = (llmInitEnd - llmInitStart) / 1_000_000L
        LiveLogger.info("LLM initialized in ${overallMetrics.llmInitTimeMs / 1000} s")


        // ****** Init Faiss Index ******

        // Update progress: Start task
        progress.startTask()

        // aug_method = "none" is the no-RAG baseline: the corpus is never chunked,
        // embedded or indexed, and every question is sent to the LLM on its own.
        val noContext = llmConfig.augMethod.equals("none", ignoreCase = true)

        val (faissIndex, faissMetrics) = if (noContext) {
            LiveLogger.info("aug_method=none: skipping retrieval, running LLM-only")
            Pair(FaissIndex(), FaissMetrics())
        } else {
            val documentCount = parser.countDocuments(downstreamTask.name)
            initFaissIndex(
                task = downstreamTask,
                documentCount = documentCount,
                documentStream = { action -> parser.forEachDocument(downstreamTask.name, action) },
                embeddingModel = embeddingModel,
                embeddingGenerator = embeddingGenerator,
                embeddingTokenizerPath = embeddingTokenizerPath
            )
        }

        // Update progress: Change phase
        progress.setPhase(ProgressPhase.EVALUATING)

        faissIndex.resetStats()
        faissMetrics.resumed = resume
        try {
            // ****** Benchmark Task ******
            benchmarkTask(
                questions = taskFiles["questions"]!!.jsonArray,
                embeddingGenerator = embeddingGenerator,
                queryPrefix = embeddingModel.queryPrefix,
                faissIndex = faissIndex,
                task = downstreamTask,
                llm = llm,
                noContext = noContext,
                resume = resume
            )
            faissMetrics.completed = true
        } finally {
            // Also runs when the job is cancelled by stop() or fails, so a partial
            // run still leaves a faiss_metrics file (with completed = false).
            // NonCancellable: the write must not be skipped by the cancellation itself.
            withContext(NonCancellable) {
                saveFaissMetrics(faissIndex, faissMetrics, downstreamTask, resume)
            }
        }

        // Update progress: End task
        progress.completeTask()

        // Close
        faissIndex.clear()
        llm.shutdown()
        embeddingGenerator.close()
    }


    private suspend fun initFaissIndex(
        task: DownstreamTask,
        documentCount: Int,
        documentStream: ((String, String) -> Unit) -> Unit,
        embeddingModel: EmbeddingModel,
        embeddingGenerator: EmbeddingGenerator,
        embeddingTokenizerPath: String
    ): Pair<FaissIndex, FaissMetrics> {
        // -------------------------------
        // READ/WRITE FAISS FROM/TO DISK
        // -------------------------------

        // The idea is to save the index for future use (only when use_cache
        // is true, which is the default). To know that a saved file is valid,
        // we use hashing: the params that could invalidate the index go into
        // the hash (see CacheManager). train_batch_size does not: it only changes
        // how the training sample is copied, not the index. When reading,
        // if no file with that hash exists, we rebuild the index.

        // Create metrics instance
        val faissMetrics = FaissMetrics()

        // Update progress: Start Initializing Index
        progress.initIndex()

        // Init faissIndex instance
        val faissIndex = FaissIndex()

        // Retrieve cache dir. Make sure it exists
        val cacheDir = context.getExternalFilesDir(null)!!.resolve(Constants.TASK_CACHE_DIR)
        if (!cacheDir.exists()) {
            cacheDir.mkdirs()
        }

        // Build signature and hash
        val hash = getHash(task)

        // Derive index path
        val indexPath = File(cacheDir, "faiss_$hash.index")
        val completePath = File(cacheDir, "faiss_$hash.complete")
        val cachedCount = completePath.takeIf { it.isFile }?.readText()?.trim()?.toLongOrNull()

        if (taskConfig.ragPipeline.faiss.useCache && indexPath.exists() && cachedCount != null) {
            // Only load indexes from a completed, verified build.

            // Update progress: Set source to cache
            progress.setIndexSourceToCache(documentCount)

            // Load from disk and measure time
            val loadStart = System.nanoTime()
            if (!faissIndex.loadFrom(indexPath.absolutePath)) {
                throw IllegalStateException("Failed to load cached index: ${indexPath.absolutePath}")
            }
            val dbCount = getDB(hash, context).use { it.countEmbeddings() }
            check(faissIndex.getTotal() == cachedCount && dbCount == cachedCount) {
                "Cached FAISS index and database do not match; rebuild with use_cache=false"
            }
            val loadEnd = System.nanoTime()
            faissMetrics.loadTimeNs = loadEnd - loadStart

            // The cache is shared across nprobe / ef_search values, so apply this run's values
            taskConfig.ragPipeline.faiss.config.nprobe?.let { faissIndex.setNprobe(it) }
            taskConfig.ragPipeline.faiss.config.efSearch?.let { faissIndex.setEfSearch(it) }
        } else {
            // Else (caching off, or no saved index), build index from scratch
            check(!completePath.exists() || completePath.delete()) { "Failed to invalidate FAISS cache" }

            // Update progress: Set source to scratch
            progress.setIndexSourceToScratch(documentCount)

            buildFaissIndex(
                faissIndex = faissIndex,
                embeddingModel = embeddingModel,
                embeddingTokenizerPath = embeddingTokenizerPath,
                documentCount = documentCount,
                documentStream = documentStream,
                embeddingGenerator = embeddingGenerator,
                task = task,
                faissMetrics = faissMetrics
            )
            // Saving is skipped entirely when use_cache is false
            if (taskConfig.ragPipeline.faiss.useCache) {
                // Update progress: Update status to saving
                progress.startSaving()

                // Save to cache and measure time
                val saveStart = System.nanoTime()
                faissIndex.saveTo(indexPath.absolutePath)
                completePath.writeText(faissIndex.getTotal().toString())
                val saveEnd = System.nanoTime()
                faissMetrics.saveTimeNs = saveEnd - saveStart
            }
        }

        // Update progress: Complete Index Phase
        progress.completeIndex()

        // Trigger calculation of avg
        faissMetrics.calcAvg()

        return Pair(faissIndex, faissMetrics)
    }


    private suspend fun buildFaissIndex(
        embeddingModel: EmbeddingModel,
        documentCount: Int,
        documentStream: ((String, String) -> Unit) -> Unit,
        embeddingGenerator: EmbeddingGenerator,
        embeddingTokenizerPath: String,
        faissIndex: FaissIndex,
        task: DownstreamTask,
        faissMetrics: FaissMetrics
    ) {
        val faissConfig = taskConfig.ragPipeline.faiss
        val dim = embeddingModel.dim
        val distanceMetric = FaissIndex.DistanceMetric.fromString(faissConfig.metric)
        val indexMethod = faissConfig.method

        val hash = getHash(task)
        val db = getDB(hash, context)

        // Rebuilding FAISS must rebuild its ID-to-text mapping too.
        db.clearAll()

        fun addChunksAndPersist(pending: List<PendingChunk>) {
            if (pending.isEmpty()) return

            val batchSize = pending.size
            val buffer = FloatArray(batchSize * dim)

            // Build contiguous FAISS buffer
            var offset = 0
            for (p in pending) {
                System.arraycopy(p.vec, 0, buffer, offset, dim)
                offset += dim
            }

            val ids = faissIndex.add(buffer, batchSize)

            // persist mapping into SQLite DB synchronously
            val nowSec = SystemClock.elapsedRealtime() / 1000L
            for (i in pending.indices) {
                val p = pending[i]

                val row = EmbeddingRow(
                    faissId = ids[i],
                    docId = p.docId,
                    chunkId = p.chunkId,
                    chunkText = p.chunkText,
                    dim = dim,
                    model = p.model,
                    metaJson = null,
                    createdAt = nowSec
                )

                db.insertEmbedding(row)
            }
        }

        // -------------------------------
        // INIT INDEX
        // -------------------------------

        // Initialize text chunker
        val chunkerConfig = taskConfig.ragPipeline.embedding.chunker
        val chunkingMethod = chunkerConfig.method
        val chunkSize = chunkerConfig.size
        val overlapEnabled = chunkerConfig.overlapEnabled
        val overlapSize = chunkerConfig.overlapSize

        textChunker = TextChunker(
            tokenizerSource = ExternalTokenizerSource(
                context,
                embeddingTokenizerPath
            ),
            chunkingMethod = chunkingMethod,
            chunkSize = chunkSize,
            overlap = if (overlapEnabled) overlapSize else 0
        )
        textChunker.initialize()

        // Start init time
        val initFaissStart = System.nanoTime()
        var initFaissEnd: Long
        try {
            when (indexMethod) {
                "flat" -> {
                    faissIndex.initFlat(
                        dim,
                        FaissIndex.FlatConfig(metric = distanceMetric)
                    )

                    // Record end time
                    initFaissEnd = System.nanoTime()
                }

                "hnsw" -> {
                    faissIndex.initHnsw(
                        dim,
                        FaissIndex.HnswConfig(
                            M = faissConfig.config.m!!,
                            efConstruction = faissConfig.config.efConstruction!!,
                            efSearch = faissConfig.config.efSearch!!,
                            metric = distanceMetric
                        )
                    )

                    // Record end time
                    initFaissEnd = System.nanoTime()
                }

                "ivf", "ivfsq8" -> {
                    val nprobe = faissConfig.config.nprobe!!
                    val nlist = faissConfig.config.nlist!!
                    var numTrainingVectors = faissConfig.config.numTrainingVectors!!

                    if (indexMethod == "ivfsq8") {
                        // IVF with 8-bit scalar quantization (1 byte per dimension)
                        faissIndex.initIvfSq8(
                            dim,
                            FaissIndex.IvfSq8Config(
                                nlist = nlist,
                                nprobe = nprobe,
                                metric = distanceMetric
                            )
                        )
                    } else {
                        faissIndex.initIvf(
                            dim,
                            FaissIndex.IvfConfig(
                                nlist = nlist,
                                nprobe = nprobe,
                                metric = distanceMetric
                            )
                        )
                    }

                    // Record end time
                    initFaissEnd = System.nanoTime()

                    // -------------------------------
                    // COLLECT TRAINING  VECTORS
                    // -------------------------------

                    // Sampling algorithm: Reservoir Sampling
                    // Intuition:
                    //  Keep a buffer of size numTrainingVectors
                    //  Fill it initially
                    //  For each additional chunk:
                    //      Replace a random element with probability numTrainingVectors / seenChunks
                    //      This guarantees even sampling across the entire stream.

                    // In order to avoid vector recomputation later, we will do the following:
                    // - Generate embeddings once
                    // - Write them to a temp binary file
                    // - Use them twice, for train, and for adding

                    // Update progress: Training task
                    progress.startTraining()

                    EmbeddingsPool(dim).use { spool ->
                        val buildStart = System.nanoTime()

                        // STREAM DOCS → DISK
                        documentStream { docId, text ->
                            // TODO: I am currently increasing stats here
                            //       instead of when its actually added to
                            //       the index since most of the time will be
                            //       spend here. This is not very accurate.

                            // Chunk document and measure time
                            val chunkStart = System.nanoTime()
                            val chunks = runBlocking { textChunker.chunkText(text) }
                            val chunkEnd = System.nanoTime()
                            faissMetrics.chunkingTimeNs.add(chunkEnd - chunkStart)


                            // Update progress: Increment documents
                            progress.incrementDocuments()

                            chunks.forEachIndexed { chunkId, chunkText ->
                                // Generate embeddings for chunk and measure time
                                val embeddingStart = System.nanoTime()
                                val vec = runBlocking { embeddingGenerator.generate(chunkText) }
                                val embeddingEnd = System.nanoTime()
                                faissMetrics.embeddingTimeNs.add(embeddingEnd - embeddingStart)

                                // Add to embeddings pool (disk)
                                spool.append(vec, docId, chunkId, chunkText)
                            }

                            // Update progress: Increment chunks
                            progress.incrementChunks(chunks.size)
                        }

                        // Adjust numTrainingVectors to be sensible
                        if (numTrainingVectors > spool.recordCount) {
                            // can't train with more vectors than available
                            numTrainingVectors = spool.recordCount
                            LiveLogger.info("WARNING: Number of training vectors adjusted to $numTrainingVectors")
                        }

                        // --- Quality floor check: warn (don't block) if the configured number
                        // falls below FAISS's minimum recommended training size for this nlist. ---
                        val minRecommended = 30 * nlist
                        if (numTrainingVectors < minRecommended) {
                            LiveLogger.info(
                                "WARNING: numTrainingVectors ($numTrainingVectors) is below FAISS's " +
                                        "minimum recommended $minRecommended for nlist=$nlist (30x guideline). " +
                                        "Clustering quality may be reduced; consider reducing nlist or increasing " +
                                        "available memory (e.g. a smaller embedding/LLM model)."
                            )
                        }
                        // TRAIN IVF

                        val requestedTrainBatch = faissConfig.config.trainBatchSize ?: DEFAULT_TRAIN_BATCH_SIZE
                        require(requestedTrainBatch in 1..100_000) {
                            "train_batch_size must be between 1 and 100000, got $requestedTrainBatch"
                        }
                        val trainBatchSize = minOf(requestedTrainBatch, numTrainingVectors).coerceAtLeast(1)

                        val trainStart = System.nanoTime()
                        try {
                            spool.sampleReservoirToNativeBuffer(
                                faissIndex = faissIndex,
                                k = numTrainingVectors,
                                dim = dim,
                                seed = taskConfig.downstreamTask.seed,
                                batchSize = trainBatchSize
                            )
                            faissIndex.trainIvfFromBuffer(numTrainingVectors)
                        } finally {
                            faissIndex.freeTrainBuffer()
                        }
                        val trainEnd = System.nanoTime()
                        faissMetrics.trainingTimeNs = trainEnd - trainStart

                        // Update progress. Start building phase
                        progress.startBuilding()

                        // ADD ALL VECTORS; Build index and measure time
                        val batchSize = faissConfig.batchSize
                        val pending = ArrayList<PendingChunk>(batchSize)
                        var counter = 0
                        spool.streamAll { record ->
                            counter++
                            pending.add(
                                PendingChunk(
                                    docId = record.docId,
                                    chunkId = record.chunkId,
                                    chunkText = record.chunkText,
                                    model = embeddingModel.modelPath,
                                    vec = record.vector
                                )
                            )

                            // When batch full → flush to FAISS + DB
                            if (pending.size == batchSize || counter == spool.recordCount) {
                                // Add chunk to faiss index and SQLite DB and measure time
                                val addStart = System.nanoTime()
                                addChunksAndPersist(pending)
                                val addEnd = System.nanoTime()
                                faissMetrics.addTimeNs.add(addEnd - addStart)
                                pending.clear()
                            }
                        }
                        val buildEnd = System.nanoTime()
                        faissMetrics.buildTimeMs = (buildEnd - buildStart) / 1_000_000L
                    }
                }

                else -> {
                    throw Exception("Unsupported index method: $indexMethod")
                }
            }

            // Set init time
            faissMetrics.initIndexTimeNs = initFaissEnd - initFaissStart


            faissIndex.resetStats()

            // -------------------------------
            // STREAM DOCUMENTS → INDEX
            // -------------------------------

            // Vectors for IVF and IVF-SQ8 are already added after training
            if (indexMethod != "ivf" && indexMethod != "ivfsq8") {
                // Update progress. Start building phase
                progress.startBuilding()


                // Build Index and measure time
                val buildStart = System.nanoTime()
                var counter = 0
                val batchSize = faissConfig.batchSize
                val pending = ArrayList<PendingChunk>(batchSize)
                documentStream { docId, text ->
                    counter++

                    // Update progress: Increment documents
                    progress.incrementDocuments()

                    // Chunk document and measure time
                    val chunkStart = System.nanoTime()
                    val chunks = runBlocking { textChunker.chunkText(text) }
                    val chunkEnd = System.nanoTime()
                    faissMetrics.chunkingTimeNs.add(chunkEnd - chunkStart)

                    chunks.forEachIndexed { chunkIndex, chunkText ->
                        // Generate embeddings for chunk and measure time
                        val embeddingStart = System.nanoTime()
                        val vec = runBlocking { embeddingGenerator.generate(chunkText) }
                        val embeddingEnd = System.nanoTime()
                        faissMetrics.embeddingTimeNs.add(embeddingEnd - embeddingStart)

                        pending.add(
                            PendingChunk(
                                docId = docId,
                                chunkId = chunkIndex,
                                chunkText = chunkText,
                                model = embeddingModel.modelPath,
                                vec = vec
                            )
                        )

                        // When batch full → flush to FAISS + DB
                        if (pending.size == batchSize) {
                            // Add chunk to faiss index and SQLite DB and measure time
                            val addStart = System.nanoTime()
                            addChunksAndPersist(pending)
                            val addEnd = System.nanoTime()
                            faissMetrics.addTimeNs.add(addEnd - addStart)
                            pending.clear()
                        }
                    }
                    // Update progress: Increment chunks
                    progress.incrementChunks(chunks.size)
                }
                // Flush remaining chunks after all documents are processed
                if (pending.isNotEmpty()) {
                    val addStart = System.nanoTime()
                    addChunksAndPersist(pending)
                    val addEnd = System.nanoTime()
                    faissMetrics.addTimeNs.add(addEnd - addStart)
                    pending.clear()
                }
                val buildEnd = System.nanoTime()
                faissMetrics.buildTimeMs = (buildEnd - buildStart) / 1_000_000L
            }
            val expectedCount = faissMetrics.embeddingTimeNs.count
            val indexCount = faissIndex.getTotal()
            val dbCount = db.countEmbeddings()
            check(expectedCount > 0 && indexCount == expectedCount && dbCount == expectedCount) {
                "Incomplete retrieval index: embeddings=$expectedCount, FAISS=$indexCount, database=$dbCount"
            }
            LiveLogger.info("Retrieval index built: embeddings=$expectedCount FAISS=$indexCount database=$dbCount")
        } finally {
            // Close
            textChunker.close()
            db.close()
        }

    }


    private suspend fun benchmarkTask(
        questions: JsonArray,
        embeddingGenerator: EmbeddingGenerator,
        queryPrefix: String,
        faissIndex: FaissIndex,
        task: DownstreamTask,
        llm: LocalLLM,
        noContext: Boolean = false,
        resume: Boolean = false
    ) {
        // Update progress: Start Evaluation
        progress.startEvaluation()

        val k = taskConfig.ragPipeline.faiss.topK
        val hash = getHash(task)
        val db = getDB(hash, context)


        val resultsFile = context.getExternalFilesDir(null)!!
            .resolve(Constants.TASK_RESULTS_DIR)
            .resolve(task.name)
            .resolve(Constants.MAIN_RESULTS_FILE)

        val completedCount = if (resume && resultsFile.exists()) {
            val lines = resultsFile.readLines().filter { it.isNotBlank() }
            if (lines.isNotEmpty()) {
                // Remove last line: will be re-processed to handle mid-write crashes
                resultsFile.writeText(lines.dropLast(1).joinToString("\n") + if (lines.size > 1) "\n" else "")
            }
            maxOf(0, lines.size - 1)
        } else {
            0
        }

        if (completedCount > 0) {
            LiveLogger.info("Resuming from question $completedCount / ${questions.size}")
        }

        val writer = JsonlWriter(file = resultsFile, append = resume)

        try {
            questions.forEachIndexed { index, question ->
                if (index < completedCount) {
                    progress.incrementQuestion()
                    return@forEachIndexed
                }


                processQuestion(
                    questionIndex = index,
                    question = question.jsonPrimitive.content,
                    embeddingGenerator = embeddingGenerator,
                    queryPrefix = queryPrefix,
                    faissIndex = faissIndex,
                    llm = llm,
                    db = db,
                    k = k,
                    noContext = noContext,
                    writer = writer
                )
                // Update progress: Increment question
                progress.incrementQuestion()
            }

            // Update progress: Complete Evaluation
            progress.completeEvaluation()
        } finally {
            db.close()
            writer.close()
        }
    }

    private suspend fun processQuestion(
        questionIndex: Int,
        question: String,
        embeddingGenerator: EmbeddingGenerator,
        queryPrefix: String,
        faissIndex: FaissIndex,
        llm: LocalLLM,
        k: Int,
        db: EmbeddingDb,
        noContext: Boolean = false,
        writer: JsonlWriter
    ) {
        // Prepare response
        var systemPrompt = ""
        var contextText = ""
        val response = StringBuilder()
        val llmConfig = taskConfig.ragPipeline.llm

        // Create metrics object
        val metrics = GenerationMetrics()
        metrics.requestStartMs = SystemClock.elapsedRealtime()

        try {
            // aug_method = "none": skip embedding + FAISS entirely and leave
            // contextText empty, so the LLM only ever sees the question.
            if (!noContext) {
                // Generate query embeddings and measure time
                val queryEmbeddingStart = System.nanoTime()
                val queryEmbedding = embeddingGenerator.generate(queryPrefix + question)
                val queryEmbeddingEnd = System.nanoTime()
                metrics.queryEmbeddingsMs = (queryEmbeddingEnd - queryEmbeddingStart) / 1_000_000L

                // Prepare buffer
                val dim = queryEmbedding.size
                val buffer = FloatArray(dim)
                System.arraycopy(queryEmbedding, 0, buffer, 0, dim)

                // Retrieve top K chunks and measure time
                val retrieveDocsStart = System.nanoTime()
                val topKChunksVec = faissIndex.query(buffer, 1, k)
                val retrieveDocsEnd = System.nanoTime()
                metrics.retrieveTopKDocsNs = retrieveDocsEnd - retrieveDocsStart

                // Get top K chunk IDs
                val labels = topKChunksVec.labels

                if (labels == null) {
                    throw Exception("Faiss returned no results!")
                }
                if (labels.size != k) {
                    throw Exception("Faiss returned ${labels.size} results, expected $k")
                }
                // Get topDocs text from DB
                val rows = labels.map { label ->
                    db.getByFaissId(label)
                        ?: throw Exception("No database row for FAISS label $label")
                }
                if (questionIndex < 5) {
                    LiveLogger.info("Retrieval question=$questionIndex labels=${labels.contentToString()} " +
                        "scores=${topKChunksVec.distances?.contentToString()} " +
                        "chunks=${rows.map { "${it.docId}:${it.chunkId}" }}")
                }

                // Prepare context
                contextText = rows
                    .mapIndexed { index, doc ->
                        "[${index + 1}] ${doc.chunkText ?: throw Exception("Missing text for FAISS label ${doc.faissId}")}"
                    }
                    .joinToString("\n\n")
            }

            systemPrompt = llmConfig.systemPrompt

            // Generate response
            suspendCancellableCoroutine { cont ->
                llm.generateStreaming(
                    inputText = question,
                    systemPrompt = systemPrompt,
                    contextText = contextText,
                    metrics = metrics,
                    generateUntil = llmConfig.generateUntil,
                    maxTokens = llmConfig.maxTokens,
                    maxPromptTokens = llmConfig.maxPromptTokens
                        ?: (llmConfig.kvWindow - llmConfig.maxTokens).coerceAtLeast(1),
                    ignoreEos = llmConfig.ignoreEos,
                    intent = PromptIntent.CHAT,
                    onToken = { token ->
                        response.append(token)
                    },
                    onComplete = { finalMetrics ->
                        val metricsResult = finalMetrics.toResult()

                        // Append response to output file
                        writer.append(
                            questionIndex = questionIndex,
                            question = question,
                            systemPrompt = systemPrompt,
                            contextText = contextText,
                            response = response.toString(),
                            error = null,
                            metrics = metricsResult
                        )

                        cont.resume(Unit) { cause, _, _ -> cont.cancel(cause) }
                    },
                    onError = { e ->
                        // Also write error to output file
                        writer.append(
                            questionIndex = questionIndex,
                            question = question,
                            systemPrompt = systemPrompt,
                            contextText = contextText,
                            response = null,
                            error = e.toString(),
                            metrics = null
                        )

                        cont.resume(Unit) { cause, _, _ -> cont.cancel(cause) }
                    }
                )

                cont.invokeOnCancellation {
                    llm.stop()
                }
            }
        } catch (e: CancellationException) {
            // stop() cancelled the job: let it propagate, so the remaining questions are
            // not written as errors and the run is not reported as completed.
            throw e
        } catch (e: Exception) {
            writer.append(
                questionIndex = questionIndex,
                question = question,
                systemPrompt = systemPrompt,
                contextText = contextText,
                response = null,
                error = e.message ?: "unknown error",
                metrics = null
            )
        }
    }
}
