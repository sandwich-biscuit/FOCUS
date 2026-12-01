"""Build one 1 FPS, 1920x1080 MP4 named after each patient's image folder."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from PIL import Image, ImageOps


WIDTH, HEIGHT, FPS = 1920, 1080, 1
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sort_key(path, mode="natural"):
    if mode == "name":
        return path.name
    # Numeric chunks sort numerically; the original name breaks ties deterministically.
    chunks = tuple((1, int(part)) if part.isdigit() else (0, part.casefold())
                   for part in re.split(r"([0-9]+)", path.name))
    return chunks, path.name


def image_paths(patient_dir, mode):
    return sorted((p for p in patient_dir.iterdir()
                   if p.is_file() and not p.name.startswith(".")
                   and p.suffix.lower() in EXTENSIONS),
                  key=lambda p: sort_key(p, mode))


def prepare_frame(path):
    """Decode just one image, respect EXIF orientation, resize and letterbox."""
    with Image.open(path) as source:
        if getattr(source, "n_frames", 1) != 1:
            raise ValueError(f"Multi-frame image is not supported: {path}")
        oriented = ImageOps.exif_transpose(source)
        rgba = oriented.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "black")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        scale = min(WIDTH / rgb.width, HEIGHT / rgb.height)
        size = (max(1, min(WIDTH, round(rgb.width * scale))),
                max(1, min(HEIGHT, round(rgb.height * scale))))
        resized = rgb.resize(size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (WIDTH, HEIGHT), "black")
        canvas.paste(resized, ((WIDTH - size[0]) // 2, (HEIGHT - size[1]) // 2))
        return canvas


def check_video(path, ffprobe, expected_count):
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
         "-of", "json", str(path)], capture_output=True, text=True, check=True)
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError("No video stream found in encoded output")
    stream = streams[0]
    if (int(stream["nb_read_frames"]) != expected_count
            or stream["width"] != WIDTH or stream["height"] != HEIGHT
            or Fraction(stream["avg_frame_rate"]) != FPS):
        raise RuntimeError(f"Encoded frame count, dimensions or FPS mismatch: {stream}")


def encode_patient(patient_dir, output_dir, sort_mode, ffmpeg, ffprobe):
    paths = image_paths(patient_dir, sort_mode)
    if not paths:
        raise ValueError("No supported images found directly inside this patient folder")
    video_path = output_dir / f"{patient_dir.name}.mp4"
    if video_path.exists():
        raise FileExistsError(f"Video already exists: {video_path}")

    # Only publish outputs after successful encoding and decoded-frame-count verification.
    with tempfile.TemporaryDirectory(prefix=".encoding-", dir=output_dir) as temporary:
        temp_dir = Path(temporary)
        temp_video = temp_dir / "video.mp4"
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                   "-f", "rawvideo", "-pixel_format", "rgb24",
                   "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
                   "-i", "pipe:0", "-an", "-vf", "setsar=1",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp_video)]
        with (temp_dir / "ffmpeg.log").open("w+b") as error_log:
            process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                       stdout=subprocess.DEVNULL, stderr=error_log)
            try:
                for index, path in enumerate(paths):
                    try:
                        frame = prepare_frame(path)
                    except Exception as error:
                        raise ValueError(f"Cannot read image {path}: {error}") from error
                    process.stdin.write(frame.tobytes())
                    if (index + 1) % 100 == 0 or index + 1 == len(paths):
                        print(f"  {patient_dir.name}: {index + 1}/{len(paths)}", flush=True)
                process.stdin.close()
                returncode = process.wait()
                if returncode:
                    raise RuntimeError(f"FFmpeg exited with code {returncode}")
            except BaseException as error:
                if process.poll() is None:
                    process.kill()
                process.wait()
                if not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                error_log.seek(0)
                details = error_log.read().decode("utf-8", errors="replace").strip()
                if isinstance(error, Exception) and details:
                    raise RuntimeError(f"{error}\nFFmpeg: {details[-4000:]}") from error
                raise

        check_video(temp_video, ffprobe, len(paths))
        temp_video.replace(video_path)
    return video_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input_root", type=Path,
                        help="Batch mode: parent folder containing one subfolder per patient")
    source.add_argument("--input_dir", type=Path,
                        help="Single patient: folder directly containing photos; its name becomes the video name")
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--sort", choices=["natural", "name"], default="natural",
                        help="natural: 2.jpg before 10.jpg; name: lexical filename order")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    input_path = (args.input_dir or args.input_root).expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_path.is_dir():
        parser.error(f"Input folder does not exist: {input_path}")
    if output_dir == input_path or input_path in output_dir.parents:
        parser.error("Output directory must be outside the input folder")
    for executable in (args.ffmpeg, args.ffprobe):
        if not shutil.which(executable):
            parser.error(f"Executable not found: {executable}. Install FFmpeg (including ffprobe).")
    if args.input_dir is not None:
        patients = [input_path]
    else:
        patients = sorted((p for p in input_path.iterdir()
                           if p.is_dir() and not p.name.startswith(".")),
                          key=lambda p: sort_key(p, args.sort))
    if not patients:
        parser.error("No patient subfolders found")
    output_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for number, patient in enumerate(patients, 1):
        print(f"[{number}/{len(patients)}] {patient.name}", flush=True)
        try:
            video_path = encode_patient(patient, output_dir, args.sort,
                                        args.ffmpeg, args.ffprobe)
            print(f"  Saved: {video_path}", flush=True)
        except Exception as error:
            print(f"  FAILED: {error}", flush=True)
            failed += 1
    print(f"Done: {len(patients) - failed} succeeded, {failed} failed.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
