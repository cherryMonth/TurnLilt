"""Recognize an explicitly selected local test WAV. No device access."""

import argparse
import asyncio
import wave

from turnlilt import LocalVoice


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", help="mono PCM16 WAV at 16000 Hz, up to 26 seconds")
    parser.add_argument("--consent", action="store_true", required=True,
                        help="confirm permission to process this file and print the result")
    parser.add_argument("--review", choices=["off", "auto", "always"], default="off")
    args = parser.parse_args()
    with wave.open(args.wav, "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            parser.error("Expected mono, 16-bit, 16000 Hz WAV")
        if not 0 < wav.getnframes() <= 16000 * 26:
            parser.error("Expected a non-empty utterance of at most 26 seconds")
        pcm = wav.readframes(wav.getnframes())

    async with LocalVoice() as voice:
        result = await voice.transcribe(pcm, consent=args.consent, review=args.review)
        print(result.draft)
        if result.review_state != "skipped":
            print("Review:", result.review or "(unavailable)")


if __name__ == "__main__":
    asyncio.run(main())
