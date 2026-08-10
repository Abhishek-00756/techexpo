package com.dhwanidrishti.app.pipeline

import android.content.Context
import android.graphics.Bitmap
import com.dhwanidrishti.app.audio.SonificationEngine
import com.dhwanidrishti.app.calibration.CalibrationManager
import com.dhwanidrishti.app.ml.DepthEstimator
import com.dhwanidrishti.app.processing.ZoneDistances
import com.dhwanidrishti.app.processing.ZoneProcessor
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

/**
 * Producer-consumer split:
 *  - Camera thread overwrites [latestFrame] (STRATEGY_KEEP_ONLY_LATEST, so
 *    stale frames are never queued).
 *  - Inference thread takes the newest frame, runs depth -> zones -> audio.
 *  - Audio thread reads whatever the inference thread last wrote, lock-free.
 */
class DhwaniPipeline(
    context: Context,
    private val onStats: (PipelineStats) -> Unit = {},
) {

    private val depthEstimator = DepthEstimator(context)
    private val sonification = SonificationEngine()
    private val calibration = CalibrationManager(context)

    private val latestFrame = AtomicReference<Bitmap?>(null)
    private val inferenceExecutor = Executors.newSingleThreadExecutor()

    private var smoothed = ZoneDistances(0.5f, 0.5f, 0.5f)
    private val stats = PipelineStats()

    @Volatile private var running = true

    init {
        sonification.start()
        inferenceExecutor.execute { inferenceLoop() }
    }

    /** Camera thread. */
    fun submitFrame(bitmap: Bitmap) {
        latestFrame.set(bitmap)
    }

    private fun inferenceLoop() {
        while (running) {
            val frame = latestFrame.getAndSet(null) ?: continue

            val t0 = System.nanoTime()
            val rawDepth = depthEstimator.runInference(frame)
            val closeness = calibration.normalize(rawDepth)
            val zones = ZoneProcessor.processZones(closeness)
            // EMA across frames prevents audio jitter from frame-to-frame noise.
            smoothed = ZoneDistances(
                left = 0.6f * smoothed.left + 0.4f * zones.left,
                center = 0.6f * smoothed.center + 0.4f * zones.center,
                right = 0.6f * smoothed.right + 0.4f * zones.right,
            )
            sonification.updateFromZones(smoothed)

            stats.inferenceMs = (System.nanoTime() - t0) / 1_000_000f
            stats.frames++
            onStats(stats)
        }
    }

    fun stop() {
        running = false
        inferenceExecutor.shutdown()
        sonification.stop()
        depthEstimator.close()
    }
}

/** Rolling performance counters, read from the UI thread via [onStats]. */
class PipelineStats {
    @Volatile var inferenceMs: Float = 0f
    @Volatile var frames: Long = 0L
}
