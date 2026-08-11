package com.dhwanidrishti.app.audio

import com.dhwanidrishti.app.processing.ObjectTracker
import com.dhwanidrishti.app.processing.Zone

import android.content.Context
import android.media.AudioAttributes
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale

/**
 * Mode B (Narrated) announcement manager.
 *
 * The rules that keep it usable:
 *  - One phrase at a time, never queued: a backlog of overlapping
 *    announcements is worse than silence. [isSpeaking] drops new candidates
 *    while one is still being spoken, and is reset by an utterance listener
 *    (QUEUE_FLUSH alone would leave it stuck true forever).
 *  - Per-object cooldown ([COOLDOWN_MS]) so a stationary chair is mentioned
 *    once, not every few seconds.
 *  - Closest/most urgent wins: if several objects qualify in the same frame,
 *    only the nearest is spoken; the others wait their turn or age out.
 *  - Approaching is prioritized over static distance, because a slow-moving
 *    obstacle matters more than a static near one the user has already
 *    adjusted to.
 */
class AnnouncementManager(context: Context) {

    private val lastAnnounced = mutableMapOf<Int, Long>()

    /**
     * True while TTS is speaking. Public so the pipeline can duck the soundscape
     * tone in hybrid mode. Set on the inference thread, reset on the TTS thread,
     * so it must be volatile.
     */
    @Volatile var isSpeaking: Boolean = false
        private set

    private val tts = TextToSpeech(context) { status ->
        if (status == TextToSpeech.SUCCESS) {
            // Both audio streams must share USAGE_ASSISTANCE_ACCESSIBILITY so
            // the OS doesn't fight them over audio focus.
            tts.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            // Prefer a higher-quality on-device voice if installed; falls back
            // to the default engine voice.
            val voices = tts.voices
                ?.filter { it.locale == Locale.getDefault() && !it.isNetworkConnectionRequired }
            voices?.maxByOrNull { it.quality }?.let { tts.voice = it }
            tts.setSpeechRate(1.05f)
            tts.setPitch(1.0f)
            tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) = Unit
                override fun onDone(utteranceId: String?) {
                    isSpeaking = false
                }

                override fun onError(utteranceId: String?) {
                    isSpeaking = false
                }
            })
        }
    }

    fun evaluate(tracked: List<ObjectTracker.TrackedObject>, tracker: ObjectTracker) {
        val now = System.currentTimeMillis()

        val candidates = tracked.filter { obj ->
            val cooldownOk = (now - (lastAnnounced[obj.id] ?: 0L)) > COOLDOWN_MS
            val isUrgent = obj.lastDistance < NEAR_THRESHOLD || tracker.isApproaching(obj)
            cooldownOk && isUrgent
        }.sortedBy { it.lastDistance } // closest / most urgent first

        val toSpeak = candidates.firstOrNull() ?: return
        if (isSpeaking) return

        val phrase = buildPhrase(toSpeak, tracker.isApproaching(toSpeak))
        speak(phrase)
        lastAnnounced[toSpeak.id] = now
    }

    private fun buildPhrase(obj: ObjectTracker.TrackedObject, approaching: Boolean): String {
        val zone = Zone.fromNormalizedX(obj.lastCentroid.x)
        val distanceDesc = when {
            obj.lastDistance < 0.2f -> "very close"
            obj.lastDistance < 0.5f -> "${(obj.lastDistance * 5).toInt()} meters"
            else -> "ahead"
        }
        return when {
            approaching ->
                if (obj.label == "person") "A person is coming from your ${zone.spoken}"
                else "${obj.label} approaching from your ${zone.spoken}"

            zone == Zone.CENTER -> "${obj.label}, $distanceDesc"
            else -> "${obj.label} to your ${zone.spoken}, $distanceDesc"
        }
    }

    private fun speak(phrase: String) {
        isSpeaking = true
        tts.speak(phrase, TextToSpeech.QUEUE_FLUSH, null, "obj_${System.nanoTime()}")
    }

    fun shutdown() {
        tts.stop()
        tts.shutdown()
    }

    companion object {
        const val NEAR_THRESHOLD = 0.3f
        const val COOLDOWN_MS = 6000L
    }
}
