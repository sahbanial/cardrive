package com.example.roadhazard

import kotlin.math.pow

data class Hazard(val detection: Detection, val reason: String)
data class HazardResult(val detections: List<Detection>, val hazards: List<Hazard>, val alert: Boolean)

/** Danger rules. Change the constants below to fit your camera. */
class HazardRules {
    companion object {
        /** Driving path: x, y corners as fractions of the frame, clockwise from top left. */
        val PATH = listOf(0.42f to 0.55f, 0.58f to 0.55f, 0.90f to 1.0f, 0.10f to 1.0f)
        const val TOO_CLOSE_WIDTH = 0.30f    // vehicle wider than 30% of the frame
        const val GROWTH_PER_SECOND = 1.3    // vehicle ahead gets 30% wider in a second
        const val MIN_GROWTH_WIDTH = 0.08f   // ignore growth of tiny, distant boxes
        const val CONFIRM_FRAMES = 2         // frames in a row before alerting
        private val VULNERABLE = setOf("person", "bicycle", "motorcycle", "dog")
        private val VEHICLES = setOf("car", "bus", "truck")
    }

    private data class Sample(val timeMs: Long, val width: Float)
    private val history = ArrayDeque<Sample>()
    private var streak = 0
    private var surfaceStreak = 0
    private var surface = emptyList<Detection>()
    private var surfaceHazards = emptyList<Hazard>()

    fun reset() {
        history.clear(); streak = 0
        surfaceStreak = 0; surface = emptyList(); surfaceHazards = emptyList()
    }

    /** Potholes and speed bumps. Kept until the next call, because that model runs less often. */
    fun updateSurface(found: List<Detection>) {
        surface = found
        surfaceHazards = found.filter(::isInPath).map { Hazard(it, "${it.label} ahead") }
        surfaceStreak = if (surfaceHazards.isEmpty()) 0 else surfaceStreak + 1
    }

    fun update(all: List<Detection>, timeMs: Long): HazardResult {
        val kept = all.filterNot(::isOwnHood)
        val inPath = kept.filter(::isInPath)
        val hazards = ArrayList<Hazard>()
        inPath.filter { it.label in VULNERABLE }.forEach { hazards += Hazard(it, "${it.label} in path") }
        val vehicles = inPath.filter { it.label in VEHICLES }
        vehicles.filter { it.width > TOO_CLOSE_WIDTH }.forEach { hazards += Hazard(it, "${it.label} too close") }

        val ahead = vehicles.maxByOrNull { it.width }
        if (ahead == null) {
            history.clear()
        } else {
            while (history.isNotEmpty() && timeMs - history.first().timeMs > 2500) history.removeFirst()
            val old = history.lastOrNull { timeMs - it.timeMs >= 750 }
            if (old != null && ahead.width > MIN_GROWTH_WIDTH && ahead.width <= TOO_CLOSE_WIDTH) {
                val seconds = (timeMs - old.timeMs) / 1000.0
                if (ahead.width / old.width > GROWTH_PER_SECOND.pow(seconds)) {
                    hazards += Hazard(ahead, "closing fast on ${ahead.label}")
                }
            }
            history.addLast(Sample(timeMs, ahead.width))
        }
        streak = if (hazards.isEmpty()) 0 else streak + 1
        return HazardResult(
            kept + surface, hazards + surfaceHazards,
            streak >= CONFIRM_FRAMES || surfaceStreak >= CONFIRM_FRAMES,
        )
    }

    /** The camera car's own hood is often detected as a car. */
    private fun isOwnHood(d: Detection) = d.label in VEHICLES && d.width > 0.8f && d.bottom > 0.97f

    private fun isInPath(d: Detection): Boolean {
        val x = (d.left + d.right) / 2
        val y = minOf(d.bottom, 0.999f)
        for (i in PATH.indices) {
            val (ax, ay) = PATH[i]
            val (bx, by) = PATH[(i + 1) % PATH.size]
            if ((bx - ax) * (y - ay) - (by - ay) * (x - ax) < 0) return false
        }
        return true
    }
}
