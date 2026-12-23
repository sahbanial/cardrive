package com.example.roadhazard

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.AudioManager
import android.media.MediaMetadataRetriever
import android.media.ToneGenerator
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private lateinit var preview: PreviewView
    private lateinit var videoFrame: ImageView
    private lateinit var hazardView: OverlayView
    private lateinit var button: Button

    // The detector and rules are used only on this thread.
    private val worker = Executors.newSingleThreadExecutor()
    private var detector: Detector? = null
    private var potholes: Detector? = null // only when assets/pothole.onnx exists
    private var frameCount = 0
    private val rules = HazardRules()
    private var lastBeep = 0L

    @Volatile private var videoMode = false
    @Volatile private var closing = false
    private val tone by lazy { runCatching { ToneGenerator(AudioManager.STREAM_MUSIC, 100) }.getOrNull() }

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera() else hazardView.message("Camera not allowed. You can still test a video.")
    }
    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) playVideo(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        preview = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
        videoFrame = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            visibility = View.GONE
        }
        hazardView = OverlayView(this)
        button = Button(this).apply {
            text = "Test a video"
            setOnClickListener { if (videoMode) stopVideo() else pickVideo.launch("video/*") }
        }
        val wrap = FrameLayout.LayoutParams.WRAP_CONTENT
        setContentView(FrameLayout(this).apply {
            addView(preview); addView(videoFrame); addView(hazardView)
            addView(button, FrameLayout.LayoutParams(wrap, wrap, Gravity.BOTTOM or Gravity.END))
        })

        hazardView.message("Loading model...")
        worker.execute {
            try {
                if ("pothole.onnx" in assets.list("").orEmpty()) {
                    potholes = Detector(this, "pothole.onnx", ModelIo.POTHOLE_CLASSES)
                }
                detector = Detector(this, "model.onnx", ModelIo.ROAD_CLASSES)
                val ready = if (potholes != null) "Ready, potholes on" else "Ready"
                runOnUiThread { hazardView.message(ready) }
            } catch (e: Exception) {
                Log.e(TAG, "Model failed to load", e)
                runOnUiThread { hazardView.message("Model failed to load. Is assets/model.onnx there?") }
            }
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            askCamera.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (videoMode || closing) return@addListener
            try {
                val provider = future.get()
                val wide = ResolutionSelector.Builder().setAspectRatioStrategy(
                    AspectRatioStrategy(AspectRatio.RATIO_16_9, AspectRatioStrategy.FALLBACK_RULE_AUTO)
                ).build()
                val view = Preview.Builder().setResolutionSelector(wide).build()
                view.setSurfaceProvider(preview.surfaceProvider)
                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(wide)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST) // drop frames when busy
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(worker, ::onCameraFrame)
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, view, analysis)
            } catch (e: Exception) {
                Log.e(TAG, "Camera failed", e)
                hazardView.message("Could not start the camera")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun onCameraFrame(image: ImageProxy) {
        try {
            if (videoMode || closing || detector == null) return
            val raw = image.toBitmap()
            val degrees = image.imageInfo.rotationDegrees
            val upright = if (degrees == 0) raw else Bitmap.createBitmap(
                raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(degrees.toFloat()) }, true
            )
            process(upright, SystemClock.elapsedRealtime(), "Live", fromVideo = false)
        } catch (e: Exception) {
            Log.e(TAG, "Frame failed", e)
        } finally {
            image.close()
        }
    }

    private fun playVideo(uri: Uri) {
        videoMode = true
        ProcessCameraProvider.getInstance(this).let { f -> f.addListener({ f.get().unbindAll() }, ContextCompat.getMainExecutor(this)) }
        videoFrame.visibility = View.VISIBLE
        button.text = "Back to camera"
        worker.execute {
            rules.reset()
            val reader = MediaMetadataRetriever()
            try {
                checkNotNull(detector) { "Model not loaded" }
                reader.setDataSource(this, uri)
                val length = reader.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L
                var t = 0L
                while (t < length && videoMode && !closing) {
                    val frame = reader.getFrameAtTime(t * 1000, MediaMetadataRetriever.OPTION_CLOSEST)
                    if (frame != null) {
                        val bitmap = if (frame.config == Bitmap.Config.ARGB_8888) frame
                            else frame.copy(Bitmap.Config.ARGB_8888, false)
                        process(bitmap, t, "Video %.1f s".format(t / 1000.0), fromVideo = true)
                    }
                    t += VIDEO_STEP_MS
                }
            } catch (e: Exception) {
                Log.e(TAG, "Video failed", e)
                runOnUiThread { hazardView.message("Could not test this video") }
            } finally {
                reader.release()
                rules.reset()
            }
        }
    }

    private fun stopVideo() {
        videoMode = false
        videoFrame.visibility = View.GONE
        videoFrame.setImageDrawable(null)
        button.text = "Test a video"
        hazardView.message("Ready")
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        }
    }

    /** Runs on the worker thread. */
    private fun process(bitmap: Bitmap, timeMs: Long, source: String, fromVideo: Boolean) {
        val start = SystemClock.elapsedRealtime()
        // Potholes on every second frame, so the traffic model stays fast.
        if (frameCount++ % 2 == 0) potholes?.let { rules.updateSurface(it.detect(bitmap)) }
        val result = rules.update(detector!!.detect(bitmap), timeMs)
        val end = SystemClock.elapsedRealtime()
        if (result.alert && end - lastBeep > 1500) {
            lastBeep = end
            tone?.startTone(ToneGenerator.TONE_CDMA_ALERT_CALL_GUARD, 400)
        }
        runOnUiThread {
            if (videoMode != fromVideo || closing) return@runOnUiThread
            if (fromVideo) videoFrame.setImageBitmap(bitmap)
            hazardView.show(result, bitmap.width, bitmap.height, "$source  |  ${end - start} ms per frame")
        }
    }

    override fun onDestroy() {
        closing = true
        worker.execute { detector?.close(); detector = null; potholes?.close(); potholes = null; tone?.release() }
        worker.shutdown()
        super.onDestroy()
    }

    private companion object {
        const val TAG = "RoadHazard"
        const val VIDEO_STEP_MS = 200L
    }
}
