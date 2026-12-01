## 按患者批量将图片合成视频

`batch_images_to_video.py` 将输入目录的每个直接子文件夹视为一个患者，读取其中的 JPG/JPEG/PNG/BMP/TIF/TIFF/WebP 图片。默认按文件名自然排序（`2.jpg` 在 `10.jpg` 前），以 **1 FPS、1920×1080** 合成 H.264 MP4。图片先按 EXIF 方向校正，再等比例缩放、居中补黑边，不裁剪；小图会放大。使用 Pillow 逐张处理，不需要 GPU 或模型，也不修改原图。

也可以直接传入一个包含患者照片的文件夹，用文件夹名称命名视频：

```bash
python batch_images_to_video.py \
  --input_dir /data5/weijiaxin01/patient_images/patient001 \
  --output_dir /data5/weijiaxin01/FOCUS/patient_videos
```

上述命令读取 `patient001` 内的照片，直接生成 `patient_videos/patient001.mp4`。`--input_dir`（单患者）与 `--input_root`（批量）二选一。两种模式均使用照片所在文件夹的名称命名视频，只输出 MP4，不生成映射或批次报告 JSON。

需要 Pillow，以及包含 `libx264` 编码器的 FFmpeg 和 ffprobe：

```bash
conda activate SeViLA
conda install -c conda-forge ffmpeg pillow

python batch_images_to_video.py \
  --input_root /data5/weijiaxin01/patient_images \
  --output_dir /data5/weijiaxin01/FOCUS/patient_videos
```

目录示例：

```text
patient_images/                 patient_videos/
  patient001/                    patient001.mp4
    1.jpg                        patient002.mp4
    2.png
    10.jpg
  patient002/
    000001.jpg
    000002.jpg
```

- 图片必须属于同一次检查且文件名能够反映时间顺序。脚本不会按修改时间排序；需要严格字符串顺序时添加 `--sort name`。不递归读取患者文件夹下的更深层目录，忽略隐藏文件和非支持扩展名文件。
- 每张图片对应一个视频帧，不添加过渡、不重复帧。编码完成后用 ffprobe 实际解码计数，并核对帧数、分辨率和帧率后才发布视频。
- 视频按人为设置的 1 FPS 播放，不代表原检查时间。输出是高质量有损视频，保留原始照片便于后续使用。
- 损坏图片、动画/多页图片、空患者文件夹或编码失败会使该患者失败，不会静默跳过图片；其他患者继续执行。进度和错误直接显示在终端，有失败时进程最终返回非零退出码。
- 输出目录必须位于输入文件夹之外。已有同名视频不会被覆盖，该患者会报告失败。不要同时向同一输出目录运行多个实例。

合成视频不会自动创建 FOCUS label。运行原版 LongVideoBench 入口时，需让每条 label 的 `video_path` 指向对应视频（可使用绝对路径），并设置该患者要使用的 `question` 文本。

## 导出现有选帧结果

`export_selected_frames.py` 读取原版 `select_keyframe.py` 输出的帧索引，从原视频导出图片，不重新运行 FOCUS/BLIP，不需要 GPU、Ray 或 LAVIS；使用现有环境中的 Decord 和 Pillow。

在项目根目录运行：

批量导出全部记录，每个视频一个文件夹，仅保存图片：

```bash
python export_selected_frames.py \
  --dataset_name longvideobench \
  --dataset_path ./datasets/longvideobench \
  --frames_json ./selected_frames/longvideobench/focus_blip/selected_frames.json \
  --all \
  --output_dir ./selected_frames/longvideobench/focus_blip/keyframe_images \
  --no_metadata
```

例如视频 `patient001.mp4` 的图片保存到 `keyframe_images/patient001/`。同一个视频有多条问题记录，或多个视频同名时，文件夹添加 `__sample_00000` 等记录编号后缀，确保每条选帧结果独立保存。批量模式逐个读取视频，label 与结果 JSON 只读取一次。

仍可单独导出一条记录：

```bash
python export_selected_frames.py --dataset_path ./datasets/longvideobench --frames_json ./selected_frames/longvideobench/focus_blip/selected_frames.json --sample_index 0 --output_dir ./selected_frames/longvideobench/focus_blip/images_sample0
```

- `--sample_index 0` 表示 label 数组中的第一条记录（与结果 JSON 外层列表对应）；`--all` 与 `--sample_index` 二选一。均不指定时仍导出第 0 条。
- 默认从 `lvb_val.json` 获取视频路径；使用 `--dataset_name videomme` 时读取 `videomme.json`，同时需要传入相应数据集目录和选帧结果。
- label 必须保持选帧时的记录顺序，视频必须使用选帧时的原文件，不要换成重新剪辑或转码的文件。
- 输出是按帧编号排序的视频分辨率 PNG 图片；文件名含序号、从 0 开始的帧编号和时间戳。添加 `--image_format jpg` 可导出质量 95 的 JPEG。若视频由照片缩放补边合成，导出图片也包含这些处理，不能恢复原照片分辨率或压缩前细节。
- 默认保存 `metadata.json`，记录每张图片的帧编号、实际解码时间戳、尺寸及源视频。添加 `--no_metadata` 只输出图片，不生成 JSON。导出过程中不额外缩放或裁剪。
- 单条导出目录、或批量中每个视频的子目录必须不存在或为空，不覆盖已有图片。批量根目录可以存在。
- label 与结果记录数不匹配时直接停止。批量中的空列表会提示并跳过；视频缺失、损坏、重复索引、越界索引或已有输出等错误会报告该条失败，并继续其他记录；有失败时返回非零退出码。单条模式仍拒绝空结果。
- 若导出途中出错，目录可能保留部分图片，需检查错误后换一个新输出目录重试。批量结束时终端显示成功、空结果跳过、失败和图片总数，不写批次 JSON。

可运行 `python export_selected_frames.py --help` 查看参数。