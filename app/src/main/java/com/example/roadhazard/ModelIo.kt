package com.example.roadhazard

import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.floor

/** Box edges are fractions of the frame, 0..1. */
data class Detection(
    val label: String, val score: Float,
    val left: Float, val top: Float, val right: Float, val bottom: Float,
) {
    val width get() = right - left
}

/** RF-DETR input and output format. No Android classes, so it can be unit tested. */
object ModelIo {
    const val SIZE = 384
    private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    /** Output column to name. */
    val ROAD_CLASSES = mapOf(
        1 to "person", 2 to "bicycle", 3 to "car", 4 to "motorcycle", 6 to "bus",
        8 to "truck", 10 to "traffic light", 13 to "stop sign", 18 to "dog",
    )
    val POTHOLE_CLASSES = mapOf(0 to "pothole", 1 to "speed bump")

    /** ARGB pixels to normalized RGB planes, using a plain bilinear stretch to SIZE x SIZE. */
    fun preprocess(pixels: IntArray, w: Int, h: Int, out: FloatBuffer) {
        val x0 = IntArray(SIZE); val x1 = IntArray(SIZE); val fx = FloatArray(SIZE)
        for (i in 0 until SIZE) {
            val s = ((i + 0.5f) * w / SIZE - 0.5f).coerceIn(0f, (w - 1).toFloat())
            x0[i] = floor(s).toInt(); x1[i] = minOf(x0[i] + 1, w - 1); fx[i] = s - x0[i]
        }
        val plane = SIZE * SIZE
        for (j in 0 until SIZE) {
            val s = ((j + 0.5f) * h / SIZE - 0.5f).coerceIn(0f, (h - 1).toFloat())
            val y0 = floor(s).toInt(); val y1 = minOf(y0 + 1, h - 1); val fy = s - y0
            for (i in 0 until SIZE) {
                val a = pixels[y0 * w + x0[i]]; val b = pixels[y0 * w + x1[i]]
                val c = pixels[y1 * w + x0[i]]; val d = pixels[y1 * w + x1[i]]
                for (ch in 0 until 3) {
                    val shift = 16 - 8 * ch
                    val top = ((a shr shift) and 255) * (1 - fx[i]) + ((b shr shift) and 255) * fx[i]
                    val bottom = ((c shr shift) and 255) * (1 - fx[i]) + ((d shr shift) and 255) * fx[i]
                    val v = (top * (1 - fy) + bottom * fy) / 255f
                    out.put(ch * plane + j * SIZE + i, (v - MEAN[ch]) / STD[ch])
                }
            }
        }
    }

    fun decode(
        boxes: FloatBuffer, logits: FloatBuffer, threshold: Float, classes: Map<Int, String>,
    ): List<Detection> {
        val found = ArrayList<Detection>()
        val boxCount = boxes.capacity() / 4
        val columns = logits.capacity() / boxCount
        for (q in 0 until boxCount) {
            for ((id, label) in classes) {
                val score = 1f / (1f + exp(-logits.get(q * columns + id)))
                if (score <= threshold) continue
                val cx = boxes.get(q * 4); val cy = boxes.get(q * 4 + 1)
                val w = boxes.get(q * 4 + 2); val h = boxes.get(q * 4 + 3)
                found += Detection(
                    label, score,
                    (cx - w / 2).coerceIn(0f, 1f), (cy - h / 2).coerceIn(0f, 1f),
                    (cx + w / 2).coerceIn(0f, 1f), (cy + h / 2).coerceIn(0f, 1f),
                )
            }
        }
        return found.sortedByDescending { it.score }
    }
}
