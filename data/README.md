# Local Datasets

当前五类系统直接读取已训练的模型。训练时使用的主数据表是 `v8_faces.parquet`，筛选清单位于 `v8_pout_screen.csv`。如有人工复核，优先参考 `v8_pout_review.csv`。详见[最终版说明](../README.md)和[实验资料索引](../outputs/history/实验资料索引.md)。

以下保留最初的数据来源及预处理步骤。当前五类训练可直接使用现有缓存，不需要逐条重跑。

Raw images and extracted feature files are excluded from Git. Obtain public datasets through authorized channels:

- `ck_raw.parquet` contains 981 local CK+ peak frames. Excluding 54 contempt frames gives 927 frames across 106 subjects and six expressions, without neutral.
- `raf_db_train.parquet` / `raf_db_test.parquet`: Official RAF-DB train/test splits (100x100 RGB real-world multi-pose faces; all seven original labels; v2 feature tables use four).
- `ck_hrffa_v2.parquet` / `ck_mediapipe_v2.parquet`: Extracted v2 canonical roll-aligned iBUG-68 + 37D geometric features + visibility on CK+.
- `raf_hrffa_v2.parquet` / `raf_mediapipe_v2.parquet`: Extracted v2 canonical roll-aligned iBUG-68 + 37D geometric features + visibility (+ 51D blendshapes for MediaPipe) on RAF-DB, deduplicated via 64-bit dHash to prevent train-test leakage.

Run `python -m training.extract_datasets --dataset all --backend all` to regenerate extracted feature tables.

The v2 extracted tables currently contain 717 CK+ examples (101 subject IDs) and four RAF-DB classes. `extraction_summary.json` from older runs can include five classes; use actual Parquet counts / `outputs/history/deploy_v3_summary.json`. RAF `subject_id` values are image-hash IDs, not verified person identities.

The v4 seven-class feature tables `raf_hrffa_v4.parquet` and `raf_mediapipe_v4.parquet` are separate outputs of `extract_seven_classes.py` (15,326 and 14,899 valid images respectively). `extraction_seven_summary.json` records per-class counts and original-label mapping. Existing v2 tables remain unchanged.

## Additional data for v5

- `python -m training.prepare_ck_v5` writes `ck_{backend}_v5.parquet`. Each source frame has an original and a 48×40 padded variant. Training groups by subject and excludes every variant from evaluation except the original. The split has 63 fit subjects, 23 validation subjects and 20 test subjects.
- `python -m training.prepare_v_expression` downloads [V_Expression v1](https://doi.org/10.17632/9gr9cn3bbn.1) by Hoang-Anh Nguyen The, Ha Nguyen Dang and Chau Ma Thi (2025), Mendeley Data. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived copies have been reduced in resolution, re-encoded and converted to landmarks and expression features. The published summary describes 168 subjects. The accessible catalog contained 127 complete subjects, 889 different SHA-256 values, and 7 photographs per subject. Only these 889 photographs were used. Original checksums and filenames are included in `vexpr_{backend}_v5.parquet`. The script caches the catalog and scaled images under `%LOCALAPPDATA%/SSPU-Expression/v_expression_v1`.
- V_Expression codes E01 through E07 map to neutral, smile, sad, fear, anger, surprise and disgust. Before detection, sorted subject IDs were shuffled with Python random seed 2026. The first 76 subjects are for fitting, the next 19 for validation and the last 32 for testing. Do not mix the label order in the original filenames with the display order of the model.
- The historical training entry for v5 is `python -m training.train_v5`. Use the same scikit-learn version as the bundled weights. Training has no dependency on personal webcam calibration.
