package com.dhwanidrishti.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.View
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.dhwanidrishti.app.camera.CameraController
import com.dhwanidrishti.app.pipeline.DhwaniPipeline
import com.dhwanidrishti.app.pipeline.PipelineStats
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var hintView: TextView
    private lateinit var statsView: TextView

    private var cameraController: CameraController? = null
    private var pipeline: DhwaniPipeline? = null

    @Volatile private var pipelineStats: PipelineStats? = null

    private val uiHandler = Handler(Looper.getMainLooper())

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                startVisionPipeline()
            } else {
                showPermissionDeniedDialog()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        hintView = findViewById(R.id.hintView)
        statsView = findViewById(R.id.statsView)
        previewView.contentDescription = getString(R.string.preview_content_description)

        requestCameraPermission()
    }

    private fun requestCameraPermission() {
        when {
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED -> startVisionPipeline()

            shouldShowRequestPermissionRationale(Manifest.permission.CAMERA) ->
                showPermissionRationaleDialog()

            else -> permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun showPermissionRationaleDialog() {
        AlertDialog.Builder(this)
            .setTitle(R.string.permission_rationale_title)
            .setMessage(R.string.permission_rationale_message)
            .setPositiveButton(R.string.permission_rationale_continue) { _, _ ->
                permissionLauncher.launch(Manifest.permission.CAMERA)
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    private fun showPermissionDeniedDialog() {
        AlertDialog.Builder(this)
            .setTitle(R.string.permission_denied_title)
            .setMessage(R.string.permission_denied_message)
            .setPositiveButton(R.string.permission_retry) { _, _ ->
                permissionLauncher.launch(Manifest.permission.CAMERA)
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    private fun startVisionPipeline() {
        if (pipeline != null) return

        val p = DhwaniPipeline(applicationContext) { pipelineStats = it }
        pipeline = p

        cameraController = CameraController(this, this, previewView, p::submitFrame).also {
            it.start()
        }

        hintView.visibility = View.GONE
        uiHandler.post(uiStatsRunnable)
    }

    private var lastFrames = 0L
    private var lastUpdateNs = System.nanoTime()

    private val uiStatsRunnable = object : Runnable {
        override fun run() {
            val now = System.nanoTime()
            val dtSeconds = (now - lastUpdateNs) / 1_000_000_000.0
            val stats = pipelineStats
            if (dtSeconds > 0 && stats != null) {
                val fps = (stats.frames - lastFrames) / dtSeconds
                statsView.text = getString(
                    R.string.stats_format,
                    String.format(Locale.US, "%.1f", fps),
                    String.format(Locale.US, "%.1f", stats.inferenceMs),
                )
                lastFrames = stats.frames
            }
            lastUpdateNs = now
            uiHandler.postDelayed(this, 500)
        }
    }

    override fun onDestroy() {
        uiHandler.removeCallbacks(uiStatsRunnable)
        cameraController?.stop()
        pipeline?.stop()
        cameraController = null
        pipeline = null
        super.onDestroy()
    }
}
