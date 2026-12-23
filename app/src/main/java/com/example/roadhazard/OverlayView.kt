package com.example.roadhazard

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.view.View

/** Draws the zone, boxes and warning banner over a picture shown with "fit center". */
class OverlayView(context: Context) : View(context) {
    private var result: HazardResult? = null
    private var imageW = 16
    private var imageH = 9
    private var status = ""
    private val dp = resources.displayMetrics.density
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 2.5f * dp }
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = 15 * dp; isFakeBoldText = true }
    private val fill = Paint()

    fun show(result: HazardResult, imageW: Int, imageH: Int, status: String) {
        this.result = result; this.imageW = imageW; this.imageH = imageH; this.status = status
        invalidate()
    }

    fun message(text: String) { result = null; status = text; invalidate() }

    override fun onDraw(canvas: Canvas) {
        val scale = minOf(width.toFloat() / imageW, height.toFloat() / imageH)
        val w = imageW * scale; val h = imageH * scale
        val ox = (width - w) / 2; val oy = (height - h) / 2

        val zone = Path()
        HazardRules.PATH.forEachIndexed { i, (x, y) ->
            if (i == 0) zone.moveTo(ox + x * w, oy + y * h) else zone.lineTo(ox + x * w, oy + y * h)
        }
        zone.close()
        line.color = Color.YELLOW
        canvas.drawPath(zone, line)

        val r = result
        if (r != null) {
            for (d in r.detections) {
                val reason = r.hazards.firstOrNull { it.detection == d }?.reason
                val color = if (reason != null) Color.RED else Color.GREEN
                line.color = color; text.color = color
                canvas.drawRect(ox + d.left * w, oy + d.top * h, ox + d.right * w, oy + d.bottom * h, line)
                canvas.drawText(reason ?: d.label, ox + d.left * w, maxOf(16 * dp, oy + d.top * h - 4 * dp), text)
            }
            if (r.alert) {
                fill.color = Color.RED
                canvas.drawRect(0f, 0f, width.toFloat(), 44 * dp, fill)
                text.color = Color.WHITE
                val reasons = r.hazards.map { it.reason }.distinct().joinToString(", ")
                canvas.drawText("DANGER: $reasons", 16 * dp, 29 * dp, text)
            }
        }
        text.color = Color.WHITE
        canvas.drawText(status, 16 * dp, height - 14 * dp, text)
    }
}
