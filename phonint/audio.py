"""Audio loading: float32 mono at the file's own sample rate."""

import subprocess

import numpy as np

SR = 16000


def _ffmpeg(path, pcm16):
    sr = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    fmt, codec, dt = (
        ("s16le", "pcm_s16le", "<i2")
        if pcm16
        else ("f32le", "pcm_f32le", "<f4")
    )
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            fmt,
            "-acodec",
            codec,
            "-ac",
            "1",
            "-ar",
            sr,
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    y = np.frombuffer(raw, dtype=dt).astype(np.float32)
    return (y / 32768.0 if pcm16 else y).copy(), int(sr)


def load(path, pcm16=False):
    """Loads audio.

    Args:
      path: A wav/flac file (read with soundfile) or compressed audio (ffmpeg).
      pcm16: Decode compressed audio to 16-bit PCM rather than float.

    Returns:
      ``(wav, sr)``.
    """
    p = str(path)
    if p.lower().endswith((".wav", ".flac")):
        import soundfile as sf

        y, sr = sf.read(p, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        return np.ascontiguousarray(y, dtype=np.float32), int(sr)
    return _ffmpeg(p, pcm16)


def load_ffmpeg(path, sr=SR):
    """Decodes any audio with ffmpeg to mono 16-bit PCM at ``sr``.

    Returns:
      ``(wav, sr)``, float32.
    """
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return y, sr


def resample(wav, sr, target=SR):
    """Resamples with librosa; a no-op when the rate already matches."""
    wav = np.asarray(wav, dtype=np.float32)
    if sr == target:
        return wav
    import librosa

    return librosa.resample(wav, orig_sr=sr, target_sr=target)


def write_wav(path, wav, sr):
    """Writes 16-bit PCM wav."""
    import soundfile as sf

    sf.write(str(path), wav, sr, subtype="PCM_16")
