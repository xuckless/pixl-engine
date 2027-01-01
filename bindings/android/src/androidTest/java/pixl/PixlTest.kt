package pixl

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class PixlTest {
    private fun solid(rgb: List<Double>): PixlObject {
        val node = "1".padStart(32, '0')
        val graph = JSONObject(
            """{"nodes": [{"uid": "$node", "name": "solid", "curves": [], "inputs": [],
                "kind": {"Solid": {"rect": {"x": 0, "y": 0, "width": 4, "height": 2}, "rgb": ${JSONArray(rgb)},
                    "alpha": 1, "colour": {"headroom_nits": null, "referred": "Display", "unbounded": false}}}}],
                "outputs": [{"name": "picture", "from": "$node"}]}""",
        )
        return Pixl.call("graph", JSONObject().put("graph", graph)).objects.getValue("graph")
    }

    private fun render(placement: String) = JSONObject(
        """{"outputs": ["picture"], "keep": [], "at": {"ticks": 0, "timescale": 1}, "span": "Instant",
            "roi": null, "scale": {"num": 1, "den": 1}, "placement": $placement,
            "threads": {"Scoped": 2}, "limits": null}""",
    )

    private fun drawsItsColour(placement: String, gpu: Map<String, PixlObject>) {
        val graph = solid(listOf(0.25, 0.5, 0.75))
        Pixl.call("render", render(placement), gpu + ("graph" to graph)).use { made ->
            val pixel = FloatArray(3)
            made.objects.getValue("outputs/picture/rgb").read(pixel)
            assertArrayEquals(floatArrayOf(0.25f, 0.5f, 0.75f), pixel, 0f)
        }
    }

    @Test
    fun aRenderComesBackAsFloats() = drawsItsColour("\"Cpu\"", emptyMap())

    @Test
    fun aRenderRunsOnVulkan() {
        val spec = JSONObject("""{"spec": {"backend": "Vulkan", "adapter": "HighPerformance"}}""")
        Pixl.call("gpu", spec).use { drawsItsColour("""{"Gpu": {"fast": [], "device_outputs": []}}""", it.objects) }
    }

    @Test
    fun aRefusalNamesItsField() {
        val refused = assertThrows(PixlException::class.java) {
            Pixl.call("render", render("""{"Gpu": {"fast": [], "device_outputs": []}}"""), mapOf("graph" to solid(listOf(0.0, 0.0, 0.0))))
        }
        assertEquals("gpu", refused.field)
    }

    /** A closed object is refused, and one closed twice is freed once. */
    @Test
    fun aClosedObjectIsNotUsed() {
        val sound = PixlObject(floatArrayOf(0f, 1f))
        assertEquals(2L, sound.floatCount)
        assertEquals(null, sound.byteCount)
        assertThrows(IllegalArgumentException::class.java) { sound.read(FloatArray(2), from = 1) }
        sound.close()
        sound.close()
        assertThrows(IllegalStateException::class.java) { sound.floatCount }
    }

    /** A value the packed event cannot hold is not turned into another. */
    @Test
    fun anEventOutOfRangeIsRefused() {
        for ((at, channel, key) in listOf(Triple(-1, 0, 60), Triple(0, 256, 60), Triple(0, -1, 60), Triple(0, 0, 316))) {
            val events = PixlEvents(1)
            assertThrows(IllegalArgumentException::class.java) { events.noteOn(at, channel, key, 1f) }
            assertEquals(0, events.count)
        }
    }

    /** The bytes the C side reads a note from. */
    @Test
    fun anEventIsPackedAsCReadsIt() {
        val events = PixlEvents(2)
        events.allOff(at = 0, channel = 0)
        events.noteOn(at = 7, channel = 1, key = 200, velocity = 0.5f)
        val b = events.packed
        assertEquals(listOf(7, 0), listOf(b.getInt(16), b.getInt(20)))
        assertEquals(0.5f, b.getFloat(24), 0f)
        assertEquals(listOf(1.toByte(), 200.toByte()), listOf(b.get(28), b.get(29)))
    }
}
