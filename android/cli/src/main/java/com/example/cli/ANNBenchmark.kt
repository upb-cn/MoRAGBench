package com.example.cli

import ANNConfig
import ANNDataset
import android.content.Context
import com.example.cli.CacheManager.buildANNSignature
import com.example.cli.CacheManager.hashSignature
import com.example.cli.Progress.ANNProgress
import com.example.cli.Progress.ProgressPhase
import com.example.cli.Progress.State
import com.example.faiss.FaissIndex
import kotlinx.coroutines.*
import java.io.File
import kotlin.random.Random

// Default number of vectors copied into the native training buffer per step
private const val DEFAULT_TRAIN_BATCH_SIZE = 2000
class ANNBenchmark(private val context: Context) {

    private val benchmarkScope = CoroutineScope(
        SupervisorJob() + Dispatchers.Default
    )
    private var benchmarkJob: Job? = null

    private val annConfig: ANNConfig
        get() {
            val parser = Parser(context)
            return parser.readAnnConfig()
        }

    var progress: ANNProgress = ANNProgress()
    private var lastFaissMetrics: FaissMetrics? = null
    val overallMetrics: OverallMetrics = OverallMetrics()



    fun getHash(dataset: ANNDataset): String {
        val signature = buildANNSignature(annConfig, dataset)
        val hash = hashSignature(signature)

        return hash
    }

    fun stop() {
        benchmarkJob?.cancel()
        benchmarkJob = null
        benchmarkScope.cancel()
    }

    fun start() {
        val datasetName = annConfig.annDataset.name

        // Init Logger - use external files dir for results
        val logDir = context.getExternalFilesDir(null)
            ?.resolve(Constants.ANN_RESULTS_DIR)
            ?.resolve(datasetName)
            ?: context.cacheDir.resolve(Constants.ANN_RESULTS_DIR).resolve(datasetName)
        FileLogger.init(logDir)

        // Check if progress is initialized
        val progressSnapshot = progress.getSnapshot()
        if (progressSnapshot != null && progressSnapshot.overallState == State.RUNNING) return

        // Record start time
        val benchmarkTimeStart = System.nanoTime()

        // ****** Read ANN dataset ******
        // Datasets are pushed by the client into the app's external files dir (as on main)
        val vectorsDir = context.getExternalFilesDir(null)!!
            .resolve(Constants.ANN_DATASET_DIR)
            .resolve(datasetName)
        val store = VectorStore(vectorsDir)

        benchmarkJob = benchmarkScope.launch {
            try {
                // Init progress
                val annDataset = annConfig.annDataset
                progress.init(annDataset)

                // Start metrics engine
                val hardwareMetricsEngine = HardwareMetricsEngine(
                    context = context,
                    scope = benchmarkScope,
                    intervalMs = 20L
                )
                hardwareMetricsEngine.start()

                runBenchmark(annDataset, store)

                // Stop metrics engine
                // ANN runs have no resume and are only saved when they finish: completed = true
                val metricsResult = hardwareMetricsEngine.stop().copy(completed = true)

                // Update progress: Complete
                progress.complete()

                // Update overall metrics
                val benchmarkTimeEnd = System.nanoTime()
                overallMetrics.benchmarkTimeMs = (benchmarkTimeEnd - benchmarkTimeStart) / 1_000_000L
                overallMetrics.indexSource = progress.getIndexSource()
                overallMetrics.completed = true

                // Write overall metrics to file
                val metricsFile = (context.getExternalFilesDir(null)
                    ?.resolve(Constants.ANN_RESULTS_DIR)
                    ?.resolve(datasetName)
                    ?.resolve(Constants.OVERALL_METRICS_FILE))
                    ?: context.cacheDir.resolve(Constants.ANN_RESULTS_DIR)
                        .resolve(datasetName).resolve(Constants.OVERALL_METRICS_FILE)
                writeMetricsToFile(overallMetrics, metricsFile)

                // Save hardware metrics JSON
                val hardwareMetricsFile = (context.getExternalFilesDir(null)
                    ?.resolve(Constants.ANN_RESULTS_DIR)
                    ?.resolve(datasetName)
                    ?.resolve(Constants.HARDWARE_METRICS_FILE))
                    ?: context.cacheDir.resolve(Constants.ANN_RESULTS_DIR)
                        .resolve(datasetName).resolve(Constants.HARDWARE_METRICS_FILE)
                hardwareMetricsEngine.writeMetricsJson(metricsResult, hardwareMetricsFile)

            } catch (e: Exception) {
                // Update progress: Fail
                progress.fail(e.stackTraceToString())
            } finally {
                store.close()
            }
        }
    }

    private fun nativeHeapMB(): Double = android.os.Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)
    private fun notePeak(m: FaissMetrics) { m.nativeHeapPeakDuringBuildMB = maxOf(m.nativeHeapPeakDuringBuildMB, nativeHeapMB()) }

    /** Android priority group of this app, e.g. "/top-app" or "/foreground". */
    private fun readCpuset(): String? = try {
        java.io.File("/proc/self/cpuset").readText().trim()
    } catch (e: Exception) { null }

    private fun runBenchmark(dataset: ANNDataset, store: VectorStore) {
        // Update progress: Start dataset
        progress.startDataset()

        val (faissIndex, faissMetrics) = initFaissIndex(
            dataset = dataset,
            store = store
        )

        // Update progress: Change phase
        progress.setPhase(ProgressPhase.EVALUATING)
        faissIndex.resetStats()
        // ****** Benchmark Task ******
        benchmarkTask(
            store = store,
            faissIndex = faissIndex,
            dataset = dataset
        )

        // Add index stats based on type.
        // If reading the stats fails, log a warning and keep going.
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
                    // Will never reach this
                }
            }
        } catch (e: Exception) {
            android.util.Log.w("FAISS", "Could not read FAISS stats", e)
            LiveLogger.info("WARNING: FAISS stats could not be read: ${e.message}")
        }

        // Save faissMetrics to JSON file
        val faissMetricsFile = (context.getExternalFilesDir(null)
            ?.resolve(Constants.ANN_RESULTS_DIR)
            ?.resolve(dataset.name)
            ?.resolve(Constants.FAISS_SETUP_FILE))
            ?: context.cacheDir.resolve(Constants.ANN_RESULTS_DIR)
                .resolve(dataset.name).resolve(Constants.FAISS_SETUP_FILE)
        writeMetricsToFile(faissMetrics, faissMetricsFile)

        // Update progress: End dataset
        progress.completeDataset()

        // Clear faiss index
        faissIndex.clear()
    }

    private fun initFaissIndex(
        dataset: ANNDataset,
        store: VectorStore,
    ): Pair<FaissIndex, FaissMetrics> {
        // -------------------------------
        // READ/WRITE FAISS FROM/TO DISK
        // -------------------------------

        // Create metrics instance
        val faissMetrics = FaissMetrics()

        // Update progress: Start Initializing Index
        progress.initIndex()

        // Memory before any index exists
        faissMetrics.nativeHeapBeforeMB = nativeHeapMB()
        faissMetrics.nativeHeapPeakDuringBuildMB = faissMetrics.nativeHeapBeforeMB

        // Init faissIndex instance
        val faissIndex = FaissIndex()

        // Apply CPU thread limit (if configured) and record what is actually used
        val requestedThreads = annConfig.faiss.numThreads
        faissIndex.setNumThreads(requestedThreads ?: 0)
        faissMetrics.numThreadsRequested = requestedThreads
        faissMetrics.numThreadsUsed = faissIndex.getNumThreads()
        LiveLogger.info("FAISS threads: requested=${requestedThreads ?: "default"}, used=${faissMetrics.numThreadsUsed}")

        // Pin FAISS work to one core type (if configured) and record the outcome
        val freqs = FaissIndex.CpuTopology.coreMaxFreqsKHz()
        faissMetrics.coreMaxFreqsKHz = freqs.toList()
        val pin = annConfig.faiss.cpuPin
        faissMetrics.cpuPin = pin
        if (pin != null) {
            val cores = FaissIndex.CpuTopology.coresForPolicy(pin, freqs)
            if (cores.isEmpty()) {
                faissMetrics.pinError = "could not resolve '$pin' (core freqs: ${freqs.toList()})"
            } else {
                val err = faissIndex.setCpuAffinity(cores)
                if (err == 0) faissMetrics.pinnedCores = cores.toList()
                else faissMetrics.pinError = "sched_setaffinity errno=$err"
            }
            LiveLogger.info("CPU pin '$pin' -> cores ${faissMetrics.pinnedCores} ${faissMetrics.pinError ?: ""} (freqs kHz: ${freqs.toList()})")
        } else {
            faissIndex.setCpuAffinity(IntArray(0))
        }
        lastFaissMetrics = faissMetrics

        // Retrieve cache dir. Make sure it exists
        val cacheDir = context.getExternalFilesDir(null)!!.resolve(Constants.ANN_CACHE_DIR)
        if (!cacheDir.exists()) {
            cacheDir.mkdirs()
        }

        // Build signature and hash
        val hash = getHash(dataset)

        // Derive index path
        val indexPath = File(cacheDir, "faiss_$hash.index")

        if (annConfig.faiss.useCache && indexPath.exists()) {
            // If caching is on and the index exists, load it from disk

            // Update progress: Set source to cache
            progress.setIndexSourceToCache(store.trainCount)

            // Load from disk and measure time
            val loadStart = System.nanoTime()
            if (!faissIndex.loadFrom(indexPath.absolutePath)) {
                throw IllegalStateException("Failed to load cached index: ${indexPath.absolutePath}")
            }
            val loadEnd = System.nanoTime()
            faissMetrics.loadTimeNs = loadEnd - loadStart

            // The cache is shared across nprobe / ef_search values, so apply this run's values
            annConfig.faiss.config.nprobe?.let { faissIndex.setNprobe(it) }
            annConfig.faiss.config.efSearch?.let { faissIndex.setEfSearch(it) }
        } else {
            // Else (caching off, or no saved index), build index from scratch

            // Update progress: Set source to scratch
            progress.setIndexSourceToScratch(store.trainCount)

            val setupStart = System.nanoTime()
            buildFaissIndex(
                faissIndex = faissIndex,
                store = store,
                faissMetrics = faissMetrics
            )
            faissMetrics.totalSetupTimeMs = (System.nanoTime() - setupStart) / 1_000_000L

            // Saving is skipped entirely when use_cache is false
            if (annConfig.faiss.useCache) {
                // Update progress: Update status to saving
                progress.startSaving()

                // Save to cache and measure time
                val saveStart = System.nanoTime()
                faissIndex.saveTo(indexPath.absolutePath)
                val saveEnd = System.nanoTime()
                faissMetrics.saveTimeNs = saveEnd - saveStart
            }
        }

        // Memory with the index ready to search
        faissMetrics.nativeHeapIndexReadyMB = nativeHeapMB()
        notePeak(faissMetrics)
        faissMetrics.indexMemoryMB = faissMetrics.nativeHeapIndexReadyMB - faissMetrics.nativeHeapBeforeMB
        faissMetrics.buildPeakExtraMB = faissMetrics.nativeHeapPeakDuringBuildMB - faissMetrics.nativeHeapBeforeMB
        if (indexPath.exists()) faissMetrics.indexFileMB = indexPath.length() / (1024.0 * 1024.0)

        // Update progress: Complete Index Phase
        progress.completeIndex()

        // Trigger calculation of avg
        faissMetrics.calcAvg()

        return Pair(faissIndex, faissMetrics)
    }

    /**
     * Sample-and-train step for methods that train from one plain float array: ivfpq and
     * binaryivf (binary IVF needs the floats on the Java side to binarize them). Samples up
     * to `numTrainingVectorsRequested` unique training vectors (clamped to what's available),
     * flattens them, and trains the already-initialized faissIndex, recording the elapsed
     * time into faissMetrics.
     *
     * The whole sample sits in the Java heap and a FloatArray holds at most Int.MAX_VALUE
     * elements, so very large samples are rejected. IVF and IVF-SQ8 use
     * sampleAndTrainStreaming instead, which keeps the sample in native memory.
     */
    private fun sampleAndTrain(
        store: VectorStore,
        faissIndex: FaissIndex,
        faissMetrics: FaissMetrics,
        dim: Int,
        numTrainingVectorsRequested: Int
    ) {
        progress.startTraining()

        var numTrainingVectors = numTrainingVectorsRequested
        if (numTrainingVectors > store.trainCount) {
            numTrainingVectors = store.trainCount
            LiveLogger.info("WARNING: Number of training vectors adjusted to $numTrainingVectors")
        }

        // Compute the size as a Long: numTrainingVectors * dim overflows Int for big sets
        val totalFloats = numTrainingVectors.toLong() * dim
        require(totalFloats <= Int.MAX_VALUE) {
            "Training sample too large: $numTrainingVectors vectors * dim $dim = $totalFloats " +
                    "floats (limit ${Int.MAX_VALUE}). Lower num_training_vectors."
        }

        // RNG with fixed seed for reproducibility
        val rng = Random(annConfig.annDataset.seed)

        // Sample unique indices
        val sampledIndices = IntArray(numTrainingVectors)
        val used = HashSet<Int>(numTrainingVectors)

        var i = 0
        while (i < numTrainingVectors) {
            val idx = rng.nextInt(store.trainCount)
            if (used.add(idx)) {
                sampledIndices[i] = idx
                i++
            }
        }

        // Flatten sampled vectors
        val flat = FloatArray(totalFloats.toInt())

        sampledIndices.forEachIndexed { j, idx ->
            store.readTrainVectorInto(idx, flat, j * dim)
        }

        // Train index and measure time
        val trainStart = System.nanoTime()
        faissIndex.trainIvf(flat, numTrainingVectors)
        val trainEnd = System.nanoTime()
        faissMetrics.trainingTimeNs = trainEnd - trainStart
        notePeak(faissMetrics)
    }

    /**
     * Sample-and-train step for IVF and IVF-SQ8. Samples the training vectors the same way
     * as sampleAndTrain, but copies them into a native training buffer in batches of
     * `train_batch_size` and trains from that buffer, so the Java heap only ever holds one
     * batch instead of the whole sample (this is what lets large datasets such as GIST
     * train without running out of memory).
     */
    private fun sampleAndTrainStreaming(
        store: VectorStore,
        faissIndex: FaissIndex,
        faissMetrics: FaissMetrics,
        dim: Int,
        numTrainingVectorsRequested: Int
    ) {
        progress.startTraining()

        var numTrainingVectors = numTrainingVectorsRequested
        if (numTrainingVectors > store.trainCount) {
            numTrainingVectors = store.trainCount
            LiveLogger.info("WARNING: Number of training vectors adjusted to $numTrainingVectors")
        }

        // The native buffer is addressed with Int offsets, so reject sizes that would overflow
        val totalFloats = numTrainingVectors.toLong() * dim
        require(totalFloats <= Int.MAX_VALUE) {
            "Training sample too large: $numTrainingVectors vectors * dim $dim = $totalFloats " +
                    "floats (limit ${Int.MAX_VALUE}). Lower num_training_vectors."
        }

        val requestedBatch = annConfig.faiss.config.trainBatchSize ?: DEFAULT_TRAIN_BATCH_SIZE
        require(requestedBatch in 1..100_000) {
            "train_batch_size must be between 1 and 100000, got $requestedBatch"
        }
        val batchSize = minOf(requestedBatch, numTrainingVectors)

        // RNG with fixed seed for reproducibility
        val rng = Random(annConfig.annDataset.seed)

        // Sample unique indices
        val sampledIndices = IntArray(numTrainingVectors)
        val used = HashSet<Int>(numTrainingVectors)

        var i = 0
        while (i < numTrainingVectors) {
            val idx = rng.nextInt(store.trainCount)
            if (used.add(idx)) {
                sampledIndices[i] = idx
                i++
            }
        }

        if (!faissIndex.allocTrainBuffer(totalFloats.toInt())) {
            throw IllegalStateException(
                "Failed to allocate native training buffer for $numTrainingVectors vectors"
            )
        }

        // From here on the buffer exists: the finally block frees it on success AND on any
        // failure, so a throw can never leave it allocated (the next run would fail with
        // "buffer already allocated").
        val trainTimeNs: Long
        try {
            val batch = FloatArray(batchSize * dim)
            var batchFillVectors = 0
            var writtenVectors = 0

            fun flushBatch() {
                if (batchFillVectors == 0) return
                val writeOk = faissIndex.writeToBuffer(
                    batch,
                    writtenVectors * dim,
                    batchFillVectors * dim
                )
                if (!writeOk) {
                    throw IllegalStateException(
                        "Native buffer write failed at writtenVectors=$writtenVectors"
                    )
                }
                writtenVectors += batchFillVectors
                batchFillVectors = 0
            }

            sampledIndices.forEach { idx ->
                store.readTrainVectorInto(idx, batch, batchFillVectors * dim)
                batchFillVectors++
                if (batchFillVectors == batchSize) flushBatch()
            }
            flushBatch() // remaining partial batch

            val trainStart = System.nanoTime()
            faissIndex.trainIvfFromBuffer(numTrainingVectors)
            trainTimeNs = System.nanoTime() - trainStart
            notePeak(faissMetrics)
        } finally {
            faissIndex.freeTrainBuffer()
        }

        faissMetrics.trainingTimeNs = trainTimeNs
    }

    private fun buildFaissIndex(
        store: VectorStore,
        faissIndex: FaissIndex,
        faissMetrics: FaissMetrics
    ) {
        val faissConfig = annConfig.faiss
        val dim = store.dim
        val distanceMetric = FaissIndex.DistanceMetric.fromString(faissConfig.metric)
        val indexMethod = faissConfig.method

        // -------------------------------
        // INIT INDEX
        // -------------------------------

        // Start init time
        val initFaissStart = System.nanoTime()
        var initFaissEnd: Long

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

            "ivf" -> {
                val nprobe = faissConfig.config.nprobe
                val nlist = faissConfig.config.nlist
                val numTrainingVectors = faissConfig.config.numTrainingVectors!!

                faissIndex.initIvf(
                    dim,
                    FaissIndex.IvfConfig(
                        nlist = nlist!!,
                        nprobe = nprobe!!,
                        metric = distanceMetric
                    )
                )

                // Record end time
                initFaissEnd = System.nanoTime()

                // -------------------------------
                // START TRAINING
                // -------------------------------
                sampleAndTrainStreaming(store, faissIndex, faissMetrics, dim, numTrainingVectors)
            }

            "ivfsq8" -> {
                val nprobe = faissConfig.config.nprobe
                val nlist = faissConfig.config.nlist
                val numTrainingVectors = faissConfig.config.numTrainingVectors!!

                faissIndex.initIvfSq8(
                    dim,
                    FaissIndex.IvfSq8Config(
                        nlist = nlist!!,
                        nprobe = nprobe!!,
                        metric = distanceMetric
                    )
                )

                // Record end time
                initFaissEnd = System.nanoTime()

                // -------------------------------
                // START TRAINING
                // -------------------------------
                sampleAndTrainStreaming(store, faissIndex, faissMetrics, dim, numTrainingVectors)
            }

            "ivfpq" -> {
                val nprobe = faissConfig.config.nprobe
                val nlist = faissConfig.config.nlist
                val m = faissConfig.config.m
                val nbits = faissConfig.config.nbits ?: 8
                val numTrainingVectors = faissConfig.config.numTrainingVectors!!

                faissIndex.initIvfPq(
                    dim,
                    FaissIndex.IvfPqConfig(
                        nlist = nlist!!,
                        nprobe = nprobe!!,
                        m = m!!,
                        nbits = nbits,
                        metric = distanceMetric
                    )
                )

                // Record end time
                initFaissEnd = System.nanoTime()

                // -------------------------------
                // START TRAINING
                // -------------------------------
                sampleAndTrain(store, faissIndex, faissMetrics, dim, numTrainingVectors)
            }

            "binary", "binaryflat" -> {
                faissIndex.initBinaryFlat(dim)

                // Record end time
                initFaissEnd = System.nanoTime()

                // No training step: binary flat is exhaustive, nothing to learn.
            }

            "binaryivf" -> {
                val nprobe = faissConfig.config.nprobe
                val nlist = faissConfig.config.nlist
                val numTrainingVectors = faissConfig.config.numTrainingVectors!!

                faissIndex.initBinaryIvf(
                    dim,
                    FaissIndex.BinaryIvfConfig(
                        nlist = nlist!!,
                        nprobe = nprobe!!
                    )
                )

                // Record end time
                initFaissEnd = System.nanoTime()

                // -------------------------------
                // START TRAINING
                // -------------------------------
                sampleAndTrain(store, faissIndex, faissMetrics, dim, numTrainingVectors)
            }

            else -> {
                throw Exception("Unsupported index method: $indexMethod")
            }
        }

        // Set init time
        faissMetrics.initIndexTimeNs = initFaissEnd - initFaissStart


        faissIndex.resetStats()

        // -------------------------------
        // ADD TRAIN VECTORS → INDEX
        // -------------------------------

        // Update progress. Start building phase
        progress.startBuilding()

        // Build Index and measure time
        val buildStart = System.nanoTime()

        val batchSize = annConfig.faiss.batchSize
        val buildMHz = mutableListOf<Int>()
        val batchBuffer = FloatArray(batchSize * dim)
        val tmp = FloatArray(dim)
        var cursor = 0
        while (cursor < store.trainCount) {
            val currentBatch = minOf(batchSize, store.trainCount - cursor)

            // Update progress: Increment train vectors
            if (cursor % batchSize == 0) progress.incrementTrainVectors(currentBatch)

            // Fill one big contiguous buffer
            var offset = 0
            for (i in 0 until currentBatch) {
                // Read train vector from the memory-mapped file
                val readStart = System.nanoTime()
                store.readTrainVector(cursor + i, tmp)
                val readEnd = System.nanoTime()
                faissMetrics.readTimeNs.add(readEnd - readStart)

                System.arraycopy(tmp, 0, batchBuffer, offset, dim)
                offset += dim
            }

            // Add vector to faiss index and measure time
            val addStart = System.nanoTime()
            faissIndex.add(batchBuffer, currentBatch)
            val addEnd = System.nanoTime()
            faissMetrics.addTimeNs.add(addEnd - addStart)
            // Sample clock speed on every 10th batch only, to keep the build timer clean
            if ((cursor / batchSize) % 10 == 0) {
                buildMHz.add(FaissIndex.CpuTopology.coreCurMHz(faissIndex.getCurrentCpu()))
                notePeak(faissMetrics)
            }

            cursor += currentBatch
        }


        val buildEnd = System.nanoTime()
        faissMetrics.buildTimeMs = (buildEnd - buildStart) / 1_000_000L
        faissMetrics.buildBatchMHz = buildMHz
    }

    private fun benchmarkTask(
        store: VectorStore,
        faissIndex: FaissIndex,
        dataset: ANNDataset
    ) {
        // Update progress: Start Evaluation
        progress.startEvaluation()

        val k = annConfig.faiss.topK

        // Prepare writer - use external files dir for results
        val resultsFile = (context.getExternalFilesDir(null)
            ?.resolve(Constants.ANN_RESULTS_DIR)
            ?.resolve(dataset.name)
            ?.resolve(Constants.ANN_RESULTS_FILE))
            ?: context.cacheDir.resolve(Constants.ANN_RESULTS_DIR)
                .resolve(dataset.name).resolve(Constants.ANN_RESULTS_FILE)
        val jsonWriter = ResultJsonStreamWriter(
            file = resultsFile,
            prettyPrint = false,
            autoFlush = true
        )

        try {
            val testTimeStart = System.nanoTime()
            val dim = store.dim
            val batchSize = annConfig.faiss.batchSize
            val buffer = FloatArray(batchSize * dim)
            val tmp = FloatArray(dim)

            var cursor = 0
            lastFaissMetrics?.cpusetAtQueryStart = readCpuset()
            val observedCpus = mutableMapOf<Int, Int>()
            val batchCores = mutableListOf<Int>()
            val batchMHz = mutableListOf<Int>()
            // Loop over test queries + ground truth
            while (cursor < store.testCount) {
                val currentBatch = minOf(batchSize, store.testCount - cursor)

                // Update progress: Increment test vectors
                if (cursor % batchSize == 0) progress.incrementTestVector(currentBatch)

                // Fill contiguous query buffer
                var offset = 0
                for (i in 0 until currentBatch) {
                    store.readTestVector(cursor + i, tmp)
                    System.arraycopy(tmp, 0, buffer, offset, dim)
                    offset += dim
                }

                // Retrieve top K neighbors and measure time
                val queryStart = System.nanoTime()
                val results = faissIndex.query(buffer, currentBatch, k)
                val queryEnd = System.nanoTime()

                // Record which core this batch ran on and its clock speed (outside the timed region)
                val cpu = faissIndex.getCurrentCpu()
                observedCpus[cpu] = (observedCpus[cpu] ?: 0) + 1
                batchCores.add(cpu)
                batchMHz.add(FaissIndex.CpuTopology.coreCurMHz(cpu))

                val labels = results.labels
                val distances = results.distances

                // Time per query (so metrics stay meaningful)
                val timePerQuery = (queryEnd - queryStart) / currentBatch

                // Split back per query results
                for (i in 0 until currentBatch) {
                    val base = i * k

                    val neighbors = labels?.copyOfRange(base, base + k)
                    val dists = distances?.copyOfRange(base, base + k)

                    jsonWriter.write(
                        id = cursor + i,
                        processingTimeNs = timePerQuery,
                        neighbors = neighbors,
                        distances = dists
                    )
                }

                cursor += currentBatch
            }
            val testTimeEnd = System.nanoTime()
            overallMetrics.testTimeMs = (testTimeEnd - testTimeStart) / 1_000_000L
            lastFaissMetrics?.cpusObservedDuringQueries = observedCpus.toSortedMap()
            lastFaissMetrics?.queryBatchCores = batchCores
            lastFaissMetrics?.queryBatchMHz = batchMHz
            lastFaissMetrics?.cpusetAtQueryEnd = readCpuset()
            lastFaissMetrics?.nativeHeapAfterQueriesMB = nativeHeapMB()
            lastFaissMetrics?.appPssAfterQueriesMB = android.os.Debug.getPss() / 1024.0

            // Update progress: Complete Evaluation
            progress.completeEvaluation()
        } finally {
            jsonWriter.close()
        }
    }
}
