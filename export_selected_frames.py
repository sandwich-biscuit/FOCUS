"""Export images from the original select_keyframe.py output; no model or GPU needed."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def load_selections(dataset_path, dataset_name, frames_json):
    """The outer JSON list follows the original label file order, not worker order."""
    dataset_path = Path(dataset_path).expanduser().resolve()
    label_name = "lvb_val.json" if dataset_name == "longvideobench" else "videomme.json"
    labels = json.loads((dataset_path / label_name).read_text(encoding="utf-8"))
    selections = json.loads(Path(frames_json).expanduser().read_text(encoding="utf-8"))
    if not isinstance(labels, list) or not isinstance(selections, list):
        raise ValueError("The label file and selected_frames.json must both contain JSON lists")
    if len(labels) != len(selections):
        raise ValueError("Label/result counts differ. Use the same label file used for selection.")
    return labels, selections


def resolve_video_path(dataset_path, dataset_name, row):
    dataset_path = Path(dataset_path).expanduser().resolve()
    if not isinstance(row, dict):
        raise ValueError("Each label entry must be an object")
    key = "video_path" if dataset_name == "longvideobench" else "videoID"
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Label entry must have a nonempty {key}")
    if dataset_name == "longvideobench":
        video_path = dataset_path / "videos" / value
    else:
        video_path = dataset_path / "data" / (value + ".mp4")
    # Match the original selector: absolute paths work; '~' in labels is not expanded.
    return video_path.resolve()


def selection_from_rows(dataset_path, dataset_name, labels, selections, sample_index):
    if not 0 <= sample_index < len(labels):
        raise ValueError(f"sample_index must be between 0 and {len(labels) - 1}")
    row = labels[sample_index]
    video_path = resolve_video_path(dataset_path, dataset_name, row)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    indices = selections[sample_index]
    if not isinstance(indices, list) or not indices:
        raise ValueError("This sample has no selected frames; check the selection run first")
    if any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("Frame indices must be nonnegative integers")
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate frame indices found in selection results")
    return video_path, row.get("question", ""), sorted(indices)


def read_selection(dataset_path, dataset_name, frames_json, sample_index):
    labels, selections = load_selections(dataset_path, dataset_name, frames_json)
    return selection_from_rows(dataset_path, dataset_name, labels, selections, sample_index)


def batch_folder_names(dataset_path, dataset_name, labels):
    """Keep video names, but separate repeated videos/questions and basename collisions."""
    stems = []
    for index, row in enumerate(labels):
        try:
            stem = resolve_video_path(dataset_path, dataset_name, row).stem
        except (ValueError, TypeError, OSError):
            stem = ""
        stems.append(stem if stem not in ("", ".", "..") else f"sample_{index:05d}")
    counts = Counter(stem.casefold() for stem in stems)
    used = set()
    names = []
    for index, stem in enumerate(stems):
        name = stem if counts[stem.casefold()] == 1 else f"{stem}__sample_{index:05d}"
        while name.casefold() in used:
            name += f"__sample_{index:05d}"
        used.add(name.casefold())
        names.append(name)
    return names


def export_images(video, indices, output_dir, image_format="png"):
    from PIL import Image

    if not indices or any(index < 0 or index >= len(video) for index in indices):
        raise ValueError("Selected indices are outside this video; verify it is the original video")
    output_dir = Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Output directory must be new or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for rank, index in enumerate(indices, 1):
        frame = video[index]
        if hasattr(frame, "asnumpy"):
            pixels = frame.asnumpy()
        elif hasattr(frame, "detach"):
            pixels = frame.detach().cpu().numpy()
        else:
            pixels = frame
        image = Image.fromarray(pixels).convert("RGB")
        timestamp = float(video.get_frame_timestamp(index)[0])
        if not math.isfinite(timestamp):
            raise ValueError(f"Invalid timestamp at frame {index}")
        filename = f"{rank:04d}_frame_{index:08d}_t{timestamp:.3f}s.{image_format}"
        options = {"quality": 95, "subsampling": 0} if image_format == "jpg" else {}
        image.save(output_dir / filename, **options)
        records.append({"rank": rank, "frame_index": index, "timestamp_sec": timestamp,
                        "image": filename, "width": image.width, "height": image.height})
        print(f"[{rank}/{len(indices)}] {filename}", flush=True)
    return records


def export_sample(video_path, query, indices, sample_index, frames_json,
                  output_dir, image_format="png", save_metadata=True):
    from decord import VideoReader, cpu

    video = VideoReader(str(video_path), ctx=cpu(0))
    try:
        records = export_images(video, indices, output_dir, image_format)
        if save_metadata:
            metadata = {
                "video_path": str(video_path), "question": query,
                "sample_index": sample_index, "frame_index_base": 0,
                "selection_file": str(Path(frames_json).expanduser().resolve()),
                "total_video_frames": len(video), "exported_count": len(records),
                "timestamp_source": "decord.get_frame_timestamp (frame start)", "frames": records,
            }
            (output_dir / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8")
        print(f"Export complete: {len(records)} images saved to {output_dir}", flush=True)
        return len(records)
    finally:
        del video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_name", choices=["longvideobench", "videomme"],
                        default="longvideobench")
    parser.add_argument("--dataset_path", type=Path, default=Path("./datasets/longvideobench"))
    parser.add_argument("--frames_json", type=Path, required=True)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--sample_index", type=int, default=0,
                        help="Zero-based entry in the original label/result lists")
    scope.add_argument("--all", action="store_true",
                       help="Export all label/result entries into separate video-named folders")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--image_format", choices=["png", "jpg"], default="png")
    parser.add_argument("--no_metadata", action="store_true",
                        help="Save only images, without metadata.json")
    args = parser.parse_args()
    labels, selections = load_selections(args.dataset_path, args.dataset_name, args.frames_json)
    output_dir = args.output_dir.expanduser().resolve()
    if not args.all:
        video_path, query, indices = selection_from_rows(
            args.dataset_path, args.dataset_name, labels, selections, args.sample_index)
        export_sample(video_path, query, indices, args.sample_index, args.frames_json,
                      output_dir, args.image_format, not args.no_metadata)
        return 0

    if not labels:
        parser.error("No label entries to export")
    # Fail once for a missing dependency instead of reporting the same error for every video.
    from decord import VideoReader, cpu  # noqa: F401

    folder_names = batch_folder_names(args.dataset_path, args.dataset_name, labels)
    succeeded = skipped = failed = total_images = 0
    for sample_index, folder_name in enumerate(folder_names):
        print(f"\n[{sample_index + 1}/{len(labels)}] sample_index={sample_index}: {folder_name}",
              flush=True)
        if selections[sample_index] == []:
            print("SKIPPED: empty selection; check the FOCUS result for this entry", flush=True)
            skipped += 1
            continue
        try:
            video_path, query, indices = selection_from_rows(
                args.dataset_path, args.dataset_name, labels, selections, sample_index)
            total_images += export_sample(
                video_path, query, indices, sample_index, args.frames_json,
                output_dir / folder_name, args.image_format, not args.no_metadata)
            succeeded += 1
        except Exception as error:
            print(f"FAILED: sample_index={sample_index}: {error}", flush=True)
            failed += 1
    print(f"Batch complete: {succeeded} succeeded, {skipped} empty selections skipped, "
          f"{failed} failed; {total_images} images exported to {output_dir}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
