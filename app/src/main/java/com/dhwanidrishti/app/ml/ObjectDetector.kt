package com.dhwanidrishti.app.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.Log
import com.dhwanidrishti.app.processing.RawDetection
import org.tensorflow.lite.Delegate
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.support.common.FileUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * LiteRT wrapper for the Mode B detection model: ultralytics YOLOv8n exported
 * to .tflite with fp16 quantization and NMS baked into the graph (see
 * `tools/convert_yolo.py`). NMS-in-graph output is a single tensor of shape
 * [1, 6, maxDet] (or [1, maxDet, 6] on some ultralytics versions), where each
 * detection column is [x1, y1, x2, y2, confidence, classId] in input-image
 * pixels. The parser detects the layout from the output shape, so either
 * export works.
 *
 * Preprocessing: RGB float [0,1], letterboxed to the model input size, then
 * boxes are inverse-letterboxed back to normalized (0..1) coords relative to
 * the original frame.
 */
class ObjectDetector(context: Context) {

    private val interpreter: Interpreter
    private val gpuDelegate: Delegate?

    private val inputWidth: Int
    private val inputHeight: Int
    private val maxDetections: Int
    private val channelsFirst: Boolean

    private val inputBuffer: ByteBuffer
    private val outputBuffer: Array<Array<FloatArray>>

    private val resizedBitmap: Bitmap
    private val resizeCanvas: Canvas
    private val resizePaint = Paint(Paint.FILTER_BITMAP_FLAG)

    private var srcWidth = 1
    private var srcHeight = 1
    private var letterboxScale = 1f
    private var letterboxPadX = 0
    private var letterboxPadY = 0

    init {
        gpuDelegate = buildGpuDelegate()
        val options = Interpreter.Options().apply {
            if (gpuDelegate != null) addDelegate(gpuDelegate)
            setNumThreads(4)
        }
        val model = FileUtil.loadMappedFile(context, "yolov8n_fp16.tflite")
        interpreter = Interpreter(model, options)

        val inputShape = interpreter.getInputTensor(0).shape() // [1, H, W, 3]
        inputHeight = inputShape[1]
        inputWidth = inputShape[2]

        val outputShape = interpreter.getOutputTensor(0).shape() // [1, 6, N] or [1, N, 6]
        channelsFirst = outputShape[1] == 6
        maxDetections = if (channelsFirst) outputShape[2] else outputShape[1]

        inputBuffer = ByteBuffer
            .allocateDirect(inputHeight * inputWidth * 3 * 4)
            .apply { order(ByteOrder.nativeOrder()) }
        outputBuffer = if (channelsFirst) {
            Array(1) { Array(6) { FloatArray(maxDetections) } }
        } else {
            Array(1) { Array(maxDetections) { FloatArray(6) } }
        }

        resizedBitmap = Bitmap.createBitmap(inputWidth, inputHeight, Bitmap.Config.ARGB_8888)
        resizeCanvas = Canvas(resizedBitmap)

        Log.i(
            TAG,
            if (gpuDelegate != null) "Detection GPU delegate attached (${inputWidth}x$inputHeight, max $maxDetections)"
            else "Detection GPU delegate unavailable, running on CPU"
        )
    }

    /** Runs one inference and returns detections with normalized 0..1 boxes. */
    fun detect(source: Bitmap): List<RawDetection> {
        letterbox(source)
        fillInputBuffer()
        interpreter.run(inputBuffer, outputBuffer)
        return parseOutput()
    }

    /** Scale + pad preserving aspect ratio (ultralytics letterbox). */
    private fun letterbox(source: Bitmap) {
        srcWidth = source.width
        srcHeight = source.height
        val scale = minOf(inputWidth.toFloat() / srcWidth, inputHeight.toFloat() / srcHeight)
        val newW = (srcWidth * scale).toInt()
        val newH = (srcHeight * scale).toInt()
        letterboxScale = scale
        letterboxPadX = (inputWidth - newW) / 2
        letterboxPadY = (inputHeight - newH) / 2
        resizeCanvas.drawBitmap(
            source,
            null,
            Rect(letterboxPadX, letterboxPadY, letterboxPadX + newW, letterboxPadY + newH),
            resizePaint,
        )
    }

    private fun fillInputBuffer() {
        val pixels = IntArray(inputWidth * inputHeight)
        resizedBitmap.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)
        inputBuffer.rewind()
        for (p in pixels) {
            inputBuffer.putFloat(((p shr 16) and 0xFF) / 255f) // R
            inputBuffer.putFloat(((p shr 8) and 0xFF) / 255f)  // G
            inputBuffer.putFloat((p and 0xFF) / 255f)          // B
        }
    }

    private fun parseOutput(): List<RawDetection> {
        val detections = ArrayList<RawDetection>()
        for (i in 0 until maxDetections) {
            val confidence = value(i, CHANNEL_CONFIDENCE)
            if (confidence < CONFIDENCE_THRESHOLD) continue

            val classId = value(i, CHANNEL_CLASS).toInt()
            if (classId < 0 || classId >= COCO_LABELS.size) continue

            val left = ((value(i, CHANNEL_X1) - letterboxPadX) / letterboxScale / srcWidth).coerceIn(0f, 1f)
            val top = ((value(i, CHANNEL_Y1) - letterboxPadY) / letterboxScale / srcHeight).coerceIn(0f, 1f)
            val right = ((value(i, CHANNEL_X2) - letterboxPadX) / letterboxScale / srcWidth).coerceIn(0f, 1f)
            val bottom = ((value(i, CHANNEL_Y2) - letterboxPadY) / letterboxScale / srcHeight).coerceIn(0f, 1f)

            if (right - left <= 0f || bottom - top <= 0f) continue

            detections.add(
                RawDetection(
                    label = COCO_LABELS[classId],
                    boundingBox = RectF(left, top, right, bottom),
                    confidence = confidence,
                )
            )
        }
        return detections
    }

    private fun value(index: Int, channel: Int): Float =
        if (channelsFirst) outputBuffer[0][channel][index]
        else outputBuffer[0][index][channel]

    private fun buildGpuDelegate(): Delegate? {
        return try {
            val compatList = CompatibilityList()
            if (compatList.isDelegateSupportedOnThisDevice) GpuDelegate() else null
        } catch (t: Throwable) {
            null
        }
    }

    fun close() {
        gpuDelegate?.close()
        interpreter.close()
    }

    private companion object {
        const val TAG = "DhwaniDrishti.Detect"
        const val CONFIDENCE_THRESHOLD = 0.25f

        const val CHANNEL_X1 = 0
        const val CHANNEL_Y1 = 1
        const val CHANNEL_X2 = 2
        const val CHANNEL_Y2 = 3
        const val CHANNEL_CONFIDENCE = 4
        const val CHANNEL_CLASS = 5

        /** Ultralytics COCO 80 class names, index-aligned with the model. */
        val COCO_LABELS = arrayOf(
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
            "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
            "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
            "toothbrush",
        )
    }
}
