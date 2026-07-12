# RGB-D Port Comparison Contract (STDC-Seg standalone)

## 固定参照: source/target 絶対パス
- source repo: `/workspace/Project/tomato_stem_mmsegmentation`
- target repo: `/home/kasm-user/Desktop/STDC-Seg`
- D-01 source/target dataset (同一の外部実体をread-only参照): `/home/kasm-user/Desktop/data/stdc2_rgbd_drive-736x512_Jul7_2026_training_data_refined_20260702` (train/valid counts: 5455/607)

## 比較対象と入力仕様
| 項目 | source | target | メモ |
| :--- | :--- | :--- | :--- |
| データサフィックス | `img_suffix="_rgb.jpg"`, `depth_map_suffix="_depth.png"`, `seg_map_suffix="_ann.png"` (source dataset実装) | 同一suffixを実装契約とする | source実装に基づく |
| 色/深度前処理 | `bgr_to_rgb=False`, mean/std: `[103.53, 116.28, 123.675, 0.0]` / `[57.375, 57.12, 58.395, 1.0]`、`LoadDepthImageFromFile.depth_scale=0.001` | BGR入力、depth scale `0.001` を固定 | 深度scaleはsource実装で確定 (`0.001`) |
| 入力解像度（元） | source D-01: 800x600（実測） | targetはD-01の800x600を読む | source/targetの共通仕様 |
| リサイズ出力 | `IMG_SCALE = (736, 512)` in source pipeline and `ResizeRGBD` / `ResizeToMultipleRGBD` usage | `736x512` を固定 | width=736, height=512 を固定比較対象 |
| class map | `0`/`1`/`2`（3-class） | `0`/`1`/`2`（3-class）を固定 | source dataset metainfo: background/stem/stem_background |
| seed | `TBD` | 未確認。seed固定値はsource/target定義時点で明記 |
| iteration budget | `TBD`（sourceで使用する構成により最終値を別途確認） | `TBD` | 未指定なら訓練比較不能 |
| metric | `mDice`（`val_evaluator`/`test_evaluator`） | `mDice`（同一採用） | 併記: sourceは`IoUMetric` + `iou_metrics=["mDice"]` |
| GPU | `TBD` | `TBD` | source/target環境名・型番を明記 |
| 比較対象 | source M-01 の結果/指標との照合（直接loadはしない） | target scratch学習結果（raw/EMA含む） | M-01は比較metadataのみ |
| 実行上限 | `TBD` | `TBD` | 反復数・seed・batch/epochは未確定 |

## 方針（制約）
- **M-01**: source best checkpointをtargetへ直接loadしない。
  - source path is known: `/home/kasm-user/Downloads/stdc2_rgbd_drive-736x512_Jul7_2026_best.pth` (source ledger)
  - allowed in docs only as comparison reference.
- **M-02**: source recipe checkpoint欠損を補完しない。
  - source ledgerで欠損扱い。
- sourceのBGR-only photometric/Depth処理の仕様はsourceコードの該当行参照で固定。
- 数値閾値（例: mDice到達率）で合否未承認の値がある場合は `inconclusive` として扱う。

## Open Questions
- source/targetのseed値と反復数の正式値はsource実行定義/target運用定義後に `TBD` から更新。
- target D-01の絶対パスは上記の実体 `/home/kasm-user/Desktop/data/stdc2_rgbd_drive-736x512_Jul7_2026_training_data_refined_20260702` で確定済み。実装側の `data.root` 反映とmanifest hashは後続手順で確認する。
- 比較GPU型番（例: `cuda`/`GPU`詳細）が未確定。
- 反復予算と評価間隔の比較同一条件化（target仕様が確定後に反映）。

## Source evidence references
- `mmcv_custom_config/mmseg/_base_/datasets/drive_rgbd.py:22`: `IMG_SCALE = (736, 512)`。
- `mmcv_custom_config/mmseg/_base_/datasets/drive_rgbd.py:66-80`: RGB/depth/mask loading、`ResizeRGBD`、`Albu`、`RandomDepthOffset` の順序。
- `mmcv_custom_config/mmseg/custom_mmseg/datasets/transforms/rgbd.py:34-40,78`: depth scale `0.001` とfloat変換。
- `mmcv_custom_config/mmseg/custom_mmseg/datasets/transforms/rgbd.py:215-250,282-290`: depth/segのnearestを含むresize。
- `mmcv_custom_config/mmseg/custom_mmseg/datasets/transforms/rgbd_augmentation.py:64-68,151-160`: geometryとdepth/maskのnearest契約。
- `mmcv_custom_config/mmseg/custom_mmseg/datasets/transforms/rgbd_augmentation.py:322-345`: 有効depthへのoffsetと0 clipping。
- `mmsegmentation/mmseg/datasets/transforms/transforms.py:2356-2359,2419-2425`: Albuのphotometric keyとBGR/RGB変換。depthは色変換対象外。
- `tools/stdc2_stem3cat_rgbd_dataset.py:33-41`: 3-class metainfoとsuffix。

## 補足
- 数値・経路の未確定項目は全て `TBD` とする。
- 監査JSONの作成はcoordinatorが実施。
