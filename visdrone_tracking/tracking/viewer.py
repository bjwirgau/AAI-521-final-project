"""Prepare the annotated export for playback in Jupyter."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def annotated_playback_path(run_dir):
    """Create or reuse an H.264 copy of the run's full annotated video."""
    source = Path(run_dir) / "annotated.mp4"
    source_mtime = source.stat().st_mtime_ns
    playback = source.with_name("annotated-playback.mp4")
    if playback.is_file() and playback.stat().st_mtime_ns >= source_mtime:
        return playback

    from imageio_ffmpeg import get_ffmpeg_exe

    with TemporaryDirectory(dir=playback.parent) as tmp:
        candidate = Path(tmp) / playback.name
        try:
            subprocess.run(
                [
                    get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-xerror",
                    "-i", str(source), "-map", "0:v:0",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                    "-movflags", "+faststart", str(candidate),
                ],
                check=True, capture_output=True, text=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"Could not prepare {source} for playback. {error.stderr.strip()}"
            ) from error
        candidate.replace(playback)
    return playback
