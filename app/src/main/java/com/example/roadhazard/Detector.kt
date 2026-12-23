package com.example.roadhazard

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Runs one model from the assets folder. Use from one background thread only. */
class Detector(
    context: Context, private val asset: String, private val classes: Map<Int, String>,
) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val input = ByteBuffer.allocateDirect(3 * ModelIo.SIZE * ModelIo.SIZE * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private var pixels = IntArray(0)

    init {
        val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
        session = env.createSession(copyModel(context).absolutePath, options)
    }

    fun detect(bitmap: Bitmap, threshold: Float = 0.4f): List<Detection> {
        val w = bitmap.width; val h = bitmap.height
        if (pixels.size != w * h) pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        ModelIo.preprocess(pixels, w, h, input)
        input.rewind()
        val shape = longArrayOf(1, 3, ModelIo.SIZE.toLong(), ModelIo.SIZE.toLong())
        return OnnxTensor.createTensor(env, input, shape).use { tensor ->
            session.run(mapOf("input" to tensor)).use { result ->
                val boxes = (result.get("dets").get() as OnnxTensor).floatBuffer
                val logits = (result.get("labels").get() as OnnxTensor).floatBuffer
                ModelIo.decode(boxes, logits, threshold, classes)
            }
        }
    }

    override fun close() = session.close()

    /** ONNX Runtime loads from a file path, which avoids holding the whole model in app memory. */
    private fun copyModel(context: Context): File {
        val stamp = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        val target = File(context.filesDir, "$asset-$stamp")
        if (!target.exists()) {
            context.filesDir.listFiles { f -> f.name.startsWith("$asset-") }?.forEach { it.delete() }
            val temp = File(context.filesDir, "copy.tmp")
            context.assets.open(asset).use { from -> temp.outputStream().use { from.copyTo(it) } }
            check(temp.renameTo(target)) { "Could not save the model" }
        }
        return target
    }
}
