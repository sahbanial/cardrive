package com.example.roadhazard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HazardRulesTest {
    private fun box(label: String, cx: Float, cy: Float, w: Float, h: Float) =
        Detection(label, 0.9f, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    @Test fun ownHoodIsIgnored() {
        val r = HazardRules().update(listOf(Detection("car", 0.5f, 0f, 0.79f, 1f, 1f)), 0)
        assertTrue(r.detections.isEmpty() && r.hazards.isEmpty())
    }

    @Test fun personInPathAlertsOnSecondFrame() {
        val rules = HazardRules()
        val person = listOf(box("person", 0.5f, 0.8f, 0.06f, 0.2f))
        assertFalse(rules.update(person, 0).alert)
        assertTrue(rules.update(person, 200).alert)
    }

    @Test fun personOnSidewalkIsNotAHazard() {
        assertTrue(HazardRules().update(listOf(box("person", 0.05f, 0.8f, 0.06f, 0.2f)), 0).hazards.isEmpty())
    }

    @Test fun wideCarIsTooClose() {
        val r = HazardRules().update(listOf(box("car", 0.5f, 0.75f, 0.4f, 0.3f)), 0)
        assertEquals("car too close", r.hazards.single().reason)
    }

    @Test fun growingCarIsClosingFast() {
        val rules = HazardRules()
        rules.update(listOf(box("car", 0.5f, 0.65f, 0.10f, 0.1f)), 0)
        val r = rules.update(listOf(box("car", 0.5f, 0.65f, 0.16f, 0.1f)), 1000)
        assertEquals("closing fast on car", r.hazards.single().reason)
    }

    @Test fun potholeAlertsAfterTwoPotholeFrames() {
        val rules = HazardRules()
        val hole = listOf(box("pothole", 0.5f, 0.8f, 0.1f, 0.05f))
        rules.updateSurface(hole)
        assertFalse(rules.update(emptyList(), 0).alert)
        assertFalse(rules.update(emptyList(), 100).alert) // same pothole result, reused
        rules.updateSurface(hole)
        val r = rules.update(emptyList(), 200)
        assertTrue(r.alert)
        assertEquals("pothole ahead", r.hazards.single().reason)
        rules.updateSurface(emptyList())
        assertFalse(rules.update(emptyList(), 300).alert)
    }
}
