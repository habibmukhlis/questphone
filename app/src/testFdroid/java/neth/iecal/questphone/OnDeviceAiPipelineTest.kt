package neth.iecal.questphone

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.platform.Fp16Conversions
import neth.iecal.questphone.core.utils.evaluateZeroShotFeatures
import neth.iecal.questphone.core.utils.extractLogitsFromBuffers
import neth.iecal.questphone.core.utils.sanitizeZeroShotQueries
import neth.iecal.questphone.core.utils.sigmoidProbability
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.DoubleBuffer
import java.nio.FloatBuffer

class OnDeviceAiPipelineTest {

    @Test
    fun sanitizeZeroShotQueries_filtersBlanksAndFallsBackToTaskDescription() {
        assertEquals(
            listOf("a clean desk", "a laptop"),
            sanitizeZeroShotQueries(listOf("  a clean desk ", "", "   ", "a laptop"), "Organize desk")
        )
        assertEquals(
            listOf("Organize desk"),
            sanitizeZeroShotQueries(listOf("", "   "), "  Organize desk  ")
        )
        assertTrue(sanitizeZeroShotQueries(emptyList(), "   ").isEmpty())
    }

    @Test
    fun sigmoidProbability_computesExpectedValues() {
        assertEquals(0.5f, sigmoidProbability(0f), 1e-5f)
        assertTrue(sigmoidProbability(5f) > 0.99f)
        assertTrue(sigmoidProbability(-5f) < 0.01f)
        assertEquals(0f, sigmoidProbability(-100f), 1e-6f)
        assertEquals(1f, sigmoidProbability(100f), 1e-6f)
    }

    @Test
    fun evaluateZeroShotFeatures_explicitFeaturesAllAboveThreshold_returnsCleanDetectedListAndDetailedReason() {
        val queries = listOf("a clean desk", "a laptop")
        val logits = floatArrayOf(0.0f, 1.2f)

        val (detected, result) = evaluateZeroShotFeatures(
            queries = queries,
            hasExplicitFeatures = true,
            taskDescription = "Organize workspace",
            logitsArray = logits
        )

        assertEquals(listOf("a clean desk", "a laptop"), detected)
        assertTrue(result.isValid)
        assertTrue(result.reason.contains("[OK] a clean desk (Confidence: 50.0%)"))
        assertTrue(result.reason.contains("[OK] a laptop"))
    }

    @Test
    fun evaluateZeroShotFeatures_explicitFeaturesOneBelowThreshold_returnsInvalidWithScores() {
        val queries = listOf("a clean desk", "a green plant")
        val logits = floatArrayOf(0.5f, -5.0f)

        val (detected, result) = evaluateZeroShotFeatures(
            queries = queries,
            hasExplicitFeatures = true,
            taskDescription = "Organize workspace with plant",
            logitsArray = logits
        )

        assertEquals(listOf("a clean desk"), detected)
        assertFalse(result.isValid)
        assertTrue(result.reason.contains("Could not confidently verify all required features"))
        assertTrue(result.reason.contains("a green plant: 0.7%"))
    }

    @Test
    fun evaluateZeroShotFeatures_emptyLogitsOrQueries_handlesSafelyWithoutCrash() {
        val (detected1, result1) = evaluateZeroShotFeatures(
            queries = listOf("a clean desk"),
            hasExplicitFeatures = false,
            taskDescription = "a clean desk",
            logitsArray = floatArrayOf()
        )
        assertTrue(detected1.isEmpty())
        assertFalse(result1.isValid)

        val (detected2, result2) = evaluateZeroShotFeatures(
            queries = emptyList(),
            hasExplicitFeatures = true,
            taskDescription = "a clean desk",
            logitsArray = floatArrayOf(1.0f)
        )
        assertTrue(detected2.isEmpty())
        assertFalse(result2.isValid)
    }

    @Test
    fun extractLogitsFromBuffers_handlesFloatDirectBufferAndFp16AndBf16AndDouble() {
        val expected = floatArrayOf(-2.5f, 0.0f, 1.25f)

        val directFloatBuf = ByteBuffer.allocateDirect(expected.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        directFloatBuf.put(expected)
        directFloatBuf.flip()
        val fromFloat = extractLogitsFromBuffers(
            type = OnnxJavaType.FLOAT,
            floatBuffer = directFloatBuf,
            shortBuffer = null
        )
        assertArrayEquals(expected, fromFloat, 1e-5f)

        val fp16ShortBuf = Fp16Conversions.convertFloatBufferToFp16Buffer(FloatBuffer.wrap(expected))
        val fromFp16 = extractLogitsFromBuffers(
            type = OnnxJavaType.FLOAT16,
            floatBuffer = null,
            shortBuffer = fp16ShortBuf
        )
        assertArrayEquals(expected, fromFp16, 1e-3f)

        val bf16ShortBuf = Fp16Conversions.convertFloatBufferToBf16Buffer(FloatBuffer.wrap(expected))
        val fromBf16 = extractLogitsFromBuffers(
            type = OnnxJavaType.BFLOAT16,
            floatBuffer = null,
            shortBuffer = bf16ShortBuf
        )
        assertArrayEquals(expected, fromBf16, 1e-2f)

        val doubleBuf = DoubleBuffer.wrap(doubleArrayOf(-2.5, 0.0, 1.25))
        val fromDouble = extractLogitsFromBuffers(
            type = OnnxJavaType.DOUBLE,
            floatBuffer = null,
            shortBuffer = null,
            doubleBuffer = doubleBuf
        )
        assertArrayEquals(expected, fromDouble, 1e-5f)

        assertThrows(IllegalStateException::class.java) {
            extractLogitsFromBuffers(
                type = OnnxJavaType.FLOAT16,
                floatBuffer = null,
                shortBuffer = null
            )
        }
    }
}
