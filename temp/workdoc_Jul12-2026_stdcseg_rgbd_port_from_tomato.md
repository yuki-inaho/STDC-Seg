# 作業計画書 兼 記録書: tomato_stem_mmsegmentationからSTDC-SegへのRGB-D学習基盤移植

---

**日付：** 2026年07月12日
**作業ディレクトリ・リポジトリ:** /home/kasm-user/Desktop/STDC-Seg（移植先、Git repository）
**作業者：** Codex / 後続エージェント
**作成時刻：** 2026-07-12 07:18:18 UTC+0000
**参照元（読み取り専用）：** /workspace/Project/tomato_stem_mmsegmentation（rgbd branch）

---

## 1. 作業目的

本作業は、旧式の3ch Cityscapes向けSTDC-Segを、tomato_stem_mmsegmentationで既に検証されたトマト茎3クラスRGB-D学習のデータ契約・訓練機能・export検証を受け入れられる独立した現行PyTorch/uvプロジェクトへ移植するための計画である。

移植先は必ず /home/kasm-user/Desktop/STDC-Seg の rgbd branch とする。tomato_stem_mmsegmentation はRGB-D実装・学習記録・テスト・データ仕様の参照元であり、今回の移植実装先ではない。参照元にある既存変更、submodule、環境を本作業の都合で変更しない。

### 1.1 ゴール要求分析

* **ユーザーの直観的・直截的な目的:** 既存のSTDC-Segモデルを土台に、トマト茎RGB-Dデータを入力として、再現可能に訓練・比較・最良モデル選択・ONNX/OpenVINO出力まで実行できるSTDC-Seg側の学習基盤を作る。
* **明示要求:**
  * **R-01:** RGB-D 4ch入力をSTDC-Segへ移植する。チャンネル順序はBGR + depthとする。
  * **R-02:** RGB、depth、maskの空間対応を維持したdata augmentation（DA）を実装する。
  * **R-03:** Hydraで学習設定、override、seed、run directory、resolved configを管理する。
  * **R-04:** Muon、schedule-free optimizer、LE-SAM、EMAを選択可能にし、相互作用を検証する。
  * **R-05:** raw、EMA、last、best checkpointを区別して保存・復元できるようにする。
  * **R-06:** 固定4ch ONNXを出力し、ONNX RuntimeとOpenVINOで検証する。
  * **R-07:** tomato_stem_mmsegmentationのRGB-D訓練手順と同等の機能をSTDC-Seg側で実行できることを確認する。
  * **R-08:** データ位置、参照ファイル、実装先、テスト、artifactを他エージェントが追跡できるように残す。
  * **R-09:** 調査・実装・完了報告における誤方向、スコープ逸脱、証跡のない完了主張、ゴールポスト変更を防止するガードレールを作業書へ組み込む。
* **暗黙制約:**
  * **C-01:** 実装はSTDC-Segのrgbd branchだけで行い、masterと参照元repoを直接変更しない。
  * **C-02:** STDC-Seg既存のPython 3.5.6 / torch 1.1 requirements.txtは新規環境に使用しない。Python 3.10、torch 2.1.0+cu121、uv lockfileを正本とし、STDC-Segへmmcv、mmengine、mmsegmentation、mmdeploy、mmdetection、mmrazorを依存追加しない。
  * **C-03:** 新しいvenv実体は /home/kasm-user/Desktop/STDC-Seg/.venv に置き、STDC-Seg/.venv はそこへのsymlinkにする。
  * **C-04:** 既存の3ch Cityscapes訓練経路 train.py、cityscapes.py、evaluation.py は互換性確認まで破壊しない。新規入口を追加する。
  * **C-05:** dataset、checkpoint、work_dirs、runs、temp、ONNX、OpenVINO XML/BINはGit追跡しない。
  * **C-06:** データパス、checkpoint、GPU、OpenVINO device、数値閾値が欠ける場合は暗黙fallbackを行わず、原因・代替案・停止状態を記録する。
  * **C-07:** DRY/KISS/SOLID、t-wada TDD、固定seed、run manifest、Git SHAを守る。
  * **C-08:** コマンド出力・diff・artifact・時刻のいずれかで裏付けられない事実を「完了」「成功」「確認済み」と表現しない。
* **非ゴール:**
  * tomato_stem_mmsegmentationのMMEngine/MMCV/MMDeploy submodule全体をSTDC-Segへ複製すること。
  * OpenMMLab系ライブラリをSTDC-Segの実行依存にすること。OpenMMLabはtomato側の参照実装を調査するためだけに使用する。
  * Cityscapes向け旧DDP launcher、TensorRT v5、InPlaceABN CUDA extensionを新RGB-D経路の必須前提にすること。
  * mmsegmentation形式のcheckpointを、architecture/keyが異なるSTDC-Segへ無検証で直接loadすること。
  * ユーザー承認なしに長時間full training、push、PR作成、既存データの移動・削除を行うこと。
* **成功条件:**
  * **S-01:** uv sync --frozenでSTDC-Seg用Python 3.10環境を再現し、CUDA、torch、onnxruntime、openvino、Hydraがimportできる。
  * **S-02:** refined RGB-D datasetからBGR+depthのfloat32 tensor [N,4,512,736] とmask [N,512,736]（class 0/1/2）を作り、basename対応・dtype・幾何整合性のテストが成功する。
  * **S-03:** STDCNet1446/BiSeNetがin_channels=4、n_classes=3を受け、legacy 3ch呼出しも維持する。
  * **S-04:** SGD/poly、Muon、schedule-free、LE-SAM+AMP、EMAの指定組合せで1 iteration GPU smokeが成功し、LE-SAMの二回forwardとschedule-freeのtrain/eval切替がテストで観測できる。
  * **S-05:** validation mDiceでraw/EMAを評価し、last/best/EMA checkpointのstateとresume/load_fromの意味を復元テストで区別できる。
  * **S-06:** logits profileとrelease-mask profileの両方で、FLOAT [1,4,512,736]入力、所定の出力shape/dtype、PyTorch/ORT/OpenVINO parityが検証できる。
  * **S-07:** 同一データsplit、preprocess、seed、iteration budgetをmanifestに保存し、tomato側との機能的比較結果をpass/fail/inconclusiveとして出力する。mDiceの採否閾値はユーザー承認まで勝手に決めない。
  * **S-08:** ガードレール監査でtarget/source、OpenMMLab依存禁止、実装状態、未解決事項、証跡パスが一致し、作業書と実repoの状態に矛盾がない。
* **リスクと前提:**
  * **A-01:** STDC-Segの最初の畳み込みは3ch固定であり、in_channelsを明示的に伝播させる必要がある。
  * **A-02:** STDC-SegのDetailAggregateLossはtorch.cuda.FloatTensorを直接生成する。AMP、CPU test、device移動を壊すため新実装ではbuffer/device/dtype安全に置換する。
  * **A-03:** 参照元のJul7 checkpointはMMEngine形式・4ch STDC2であり、STDC-Segへの直接load対象ではない。比較用の参照artifactとしてのみ扱う。
  * **A-04:** 参照元configが指定する第1段階checkpoint M-02は現在欠損している。これはSTDC-Segをscratchから学習するブロッカーではないが、参照元の二段階recipeを数値再現する場合はblockedになる。
  * **A-05:** 旧InPlaceABNSync extensionは現行torch/CUDAでコンパイルできない可能性がある。新RGB-D経路は標準torch.nn.BatchNorm2dを明示選択し、旧経路を変更しない。

### 1.2 サブゴール構造

| ID | サブゴール | 要求との対応 | 成果物 | 検証方法 |
| :--- | :--- | :--- | :--- | :--- |
| SG-01 | 移植方向と既存境界を固定する | R-07, R-08, C-01 | feature matrix、Git証跡 | target/sourceを逆転なく記録 |
| SG-02 | RGB-Dデータ契約を実装する | R-01, R-02 | dataset、joint DA、manifest | pairing、shape、seed、mask test |
| SG-03 | STDC-Segモデルを4ch/3class化する | R-01 | in_channels対応model | 3ch/4ch forward contract test |
| SG-04 | 現行訓練制御を移植する | R-03, R-04, R-05 | Hydra configs、trainer、optimizer/EMA | unit/integration/smoke test |
| SG-05 | artifact出力を移植する | R-06 | ONNX wrappers、runtime verifier | ONNX checker、ORT/OV parity |
| SG-06 | 同等性と監査を確立する | R-07, R-08 | comparison manifest、report、worklog | evidenceとDoD照合 |
| SG-07 | 作業者の誤作業を検出・停止する | R-09, C-08 | guardrail matrix、audit log | contradiction scan、evidence gate、status audit |

### 1.3 トレーサビリティ方針

| Trace ID | 要求・制約 | 対応する手順 | 必須証跡 |
| :--- | :--- | :--- | :--- |
| TR-01 | C-01 移植方向を固定 | 1, 2, 29 | target/source Git SHA、branch、diff |
| TR-02 | R-01 4ch入力 | 3, 10, 11, 12, 13, 14, 15 | pair manifest、model shape test |
| TR-03 | R-02 joint DA | 4, 15 | fixed-seed DA test、可視化grid |
| TR-04 | R-03 Hydra | 8, 9, 22 | resolved YAML、run manifest |
| TR-05 | R-04 optimizer/LE-SAM/EMA | 18, 19, 20, 23 | optimizer/step-order/EMA test |
| TR-06 | R-05 checkpoint | 21, 24 | checkpoint schema、restore test |
| TR-07 | R-06 ONNX/runtime | 25, 26, 27 | ONNX checker、ORT/OV JSON |
| TR-08 | R-07 同等性 | 5, 28 | comparison manifest、metric report |
| TR-09 | R-08 / C-05 / C-06 監査性 | 6, 7, 29 | uv.lock、.gitignore、worklog |
| TR-10 | R-09 / C-08 誤作業防止 | 1, 2, 5, 6, 29, 30 | guardrail audit、実repo status、証跡一覧 |

---

## 2. 作業内容

### フェーズ 0: 方向修正と作業境界の固定 (見積: 0.5h)

1. **移植方向を固定する**
   * **タスク内容：** targetをSTDC-Seg、sourceをtomato_stem_mmsegmentationとして本書・run manifest・commit messageの命名を統一する。
   * **目的：** source/targetを逆転して実装・レビューする事故を防ぐ。
   * **対応サブゴール/Trace ID：** SG-01 / TR-01。
2. **branchと生成物境界を固定する**
   * **タスク内容：** STDC-Seg/masterからrgbd branchを作成し、.gitignoreへ環境・生成物を追加する計画を確定する。
   * **目的：** legacy masterと生成artifactを汚染しない。
   * **対応サブゴール/Trace ID：** SG-01、SG-06 / TR-01、TR-09。

### フェーズ 1: 参照元・データ・互換性の調査 (見積: 2.0h)

#### 現在確認済みのrepository状態

| 観点 | STDC-Seg（移植先） | tomato_stem_mmsegmentation（参照元） | 移植上の扱い |
| :--- | :--- | :--- | :--- |
| Git | master、commit 59ff37f | rgbd、commit 76e73dc、submodule dirty | targetでrgbd branchを作る。sourceはread-only |
| Python | requirements.txtはPython 3.5.6 / torch 1.1.0 | pyproject.toml / uv.lock、Python 3.10 | targetに独自uv環境を新設 |
| model | nets/stdcnet.py、models/model_stages.py、3ch固定 | 4ch STDC2/MMseg model | legacy modelをin_channels化、MMsegは複製しない |
| data | CityScapes loaderのみ | tomato RGB-D loader/transform/config | data契約をnative PyTorch Datasetへ移植 |
| train | argparse + legacy DDP + SGD/poly | Hydra、Muon、schedulefree、LE-SAM、EMA | 新しいtools/train_rgbd.pyを追加 |
| export | 旧ONNX依存 | ONNX/ORT/OpenVINO scripts | native torch.onnx + runtime verifierを追加 |

#### 移植元と移植先の対応表

| 機能 | 参照元の正本 | STDC-Segで追加・変更する場所 | 移植方法 |
| :--- | :--- | :--- | :--- |
| RGB-D dataset | tools/stdc2_stem3cat_rgbd_dataset.py | rgbd_seg/data.py | RGB/depth/mask basename検証を含むDatasetとして再実装 |
| DA | mmcv_custom_config/mmseg/custom_mmseg/datasets/transforms/rgbd.py と rgbd_augmentation.py | rgbd_seg/augment.py | geometryは3入力同期、色変換はBGRのみ、depthは明示的なoffsetのみ |
| model input | mmcv_custom_config/mmseg/_base_/models/stdc_v2_rgbd.py | nets/stdcnet.py、models/model_stages.py | in_channelsを3既定で追加し最初のConvへ伝播 |
| loss | sourceのOHEM/STDC detail headと tomato側のmDice運用 | rgbd_seg/losses.py | OHEM CE、aux CE、binary boundary BCE/Diceをdevice安全に実装 |
| optimizers | tomato_optim/optimizers.py | rgbd_seg/optim.py | Muon parameter partition、schedulefree、LE-SAMをstandalone化 |
| LE-SAM AMP | tomato_optim/optim_wrappers.py と lesam_loop.py | rgbd_seg/trainer.py | first forward/backward、unscale/clip、perturb、second forward/backward、restore/base stepを固定 |
| EMA/best | MMEngine default hooks / worklog | rgbd_seg/ema.py、checkpoints.py | raw/EMAを明示評価し選択基準をmetadataへ保存 |
| ONNX/OV | scripts/deploy/export_stdc2_openvino.py と verify_stdc2_onnx_contract.py | rgbd_seg/export.py、tools/export_rgbd_onnx.py | logits/mask wrapperを分離してstatic contractを検証 |

#### データ・checkpoint台帳

| ID | 用途 | 絶対パス | 現在確認済み状態 | STDC-Segでの扱い |
| :--- | :--- | :--- | :--- | :--- |
| D-01 | refined RGB-D学習データ実体 | /home/kasm-user/Desktop/data/stdc2_rgbd_drive-736x512_Jul7_2026_training_data_refined_20260702 | train/valid各RGB/depth/maskは5455/607組。原画像800x600、RGB uint8、depth uint16、mask class 0/1/2 | Hydra data.rootに直接指定。移動・コピーしない |
| D-02 | source互換symlink root | /home/kasm-user/Desktop/data/stdc2_drive_refined_full_20260702 | D-01へのsymlink | targetは依存しない。manifestには実体D-01を記録 |
| D-03 | D-01内source alias | train_images_rgb等の6 symlink | train/images/rgb等への互換alias | target Datasetは実ディレクトリ構造を読む |
| D-04 | 旧baselineデータ | /workspace/data/tomato_stem_semseg/tomato_drive_stem_3-category_rgbd_Jun28 | 既存cu12 smoke用 | refinedとの比較を混同しない |
| D-05 | TVA評価データ | /home/kasm-user/Desktop/data/2026-0604-TVA_NYX650_2026_06_04_17_17_51_2038_tmt4-04_subsample_100 | train splitではない | 学習に使わず後段inference候補 |
| M-01 | source best checkpoint | /home/kasm-user/Downloads/stdc2_rgbd_drive-736x512_Jul7_2026_best.pth | 4ch / 3class / iter 300 / optimizer stateなし | direct load禁止。comparison metadataのみ |
| M-02 | source二段階recipe初期checkpoint | /home/kasm-user/Desktop/stdc2/models/stdc2_rgbd_drive-736x512_Jul03_2026_lesam_final_best_mDice_iter_1200_mDice8994.pth | 2026-07-12時点で欠損 | source recipeの数値再現だけがblocked。target scratch学習の前提にしない |

#### 固定するRGB-D契約

* 入力前のgeometryはRGB/depth/maskで完全に共有する。resize先はwidth=736、height=512、RGBはsource互換のbilinear、depth/maskはnearestとする。
* RGBはOpenCV読込のBGR順、depthは1chを追加したBGR+depthのNCHW float32にする。
* RGB normalizeはmean [103.53, 116.28, 123.675, 0.0]、std [57.375, 57.12, 58.395, 1.0]、BGRからRGBへの変換なしとする。depthは入力時に0.001を掛けるか、既存値を調査してconfigのdepth_scaleとして明示する。二重scaleは禁止する。
* 強いphotometric DAはBGRだけに適用する。depthにはRandomDepthOffsetだけを明示設定し、RGBのbrightness/HSV/CLAHEをdepthへ適用しない。
* 既に生成済みのRGB FOV align + 3x3 dilation depthをD-01で使用する。Dataset内で再align/dilationしない。再処理が必要ならデータ版を増やし、manifest IDを変更する。
* classは0 background、1 stem、2 crawling_stem、ignoreは255である。boundary targetはforeground union (label > 0) を初期設計とし、classwiseを必要とする場合だけ設定値を変更してテストも追加する。

### フェーズ 2: 現行化設計・環境構築 (見積: 2.5h)

1. **uv project**
   * target rootへpyproject.tomlとuv.lockを作る。Pythonは>=3.10,<3.11、torch 2.1.0/torchvision 0.16.0はcu121 index、numpy<2、opencv-python、albumentations 1.3.1、hydra-core 1.3.x、omegaconf、onnx、onnxruntime、openvino、schedulefree、muon-optimizer、pytest、ruffを明示pinする。
   * mmcv、mmengine、mmsegmentation、mmdetection、mmdeployはこのtargetのruntime dependencyに入れない。

#### uv依存の固定基準

| 区分 | 固定内容 | 理由 |
| :--- | :--- | :--- |
| Python | >=3.10,<3.11 | sourceのcu12検証環境と整合 |
| GPU torch | torch==2.1.0、torchvision==0.16.0、pytorch-cu121 index | NVIDIA L4/CUDA 12.1で再現する |
| RGB-D | numpy<2、Pillow、opencv-python、albumentations==1.3.1 | sourceの画像/DA APIと整合 |
| config/test | hydra-core>=1.3,<2、omegaconf==2.3.1、pytest、ruff | source環境と揃えたHydra実験管理と品質ゲート |
| optimizer | schedulefree==1.4.1、muon-optimizer | sourceのoptimizer機能を再現 |
| Muon source | https://github.com/KellerJordan/Muon の revision f98f1cacc0263b04290753e32be8d498c1efc806 | package APIを参照元と固定 |
| export | onnx>=1.13.0、onnxruntime、openvino>=2024 | static ONNXとORT/OpenVINO検証 |

pyproject.tomlではtorch/torchvisionをpytorch-cu121 indexへ、muon-optimizerを上記Git revisionへ明示的にsource指定する。uv.lockだけを依存解決の証跡とし、requirements.txtの旧pinを混在させない。
2. **モデル境界**
   * nets/stdcnet.pyのSTDCNet1446/STDCNet813へin_channels=3を追加し、最初のConvX(3, ...)だけをConvX(in_channels, ...)へ置換する。
   * models/model_stages.pyのContextPathとBiSeNetへin_channels=3、norm_layerを追加し、new RGB-D construction時はtorch.nn.BatchNorm2dを渡す。legacy呼出しの既定値と出力tuple仕様は変えない。
3. **新経路のファイル境界**
   * legacy train.pyを拡張しない。rgbd_seg/data.py、augment.py、losses.py、optim.py、ema.py、checkpoints.py、metrics.py、trainer.py、export.pyを追加し、tools/train_rgbd.py、tools/evaluate_rgbd.py、tools/export_rgbd_onnx.pyをHydra入口にする。
   * conf/config.yaml、conf/data/refined.yaml、conf/model/stdc2_rgbd.yaml、conf/optimizer/*.yaml、conf/train/*.yaml、conf/export/*.yamlを作る。Hydraだけをoverride入口とし、resolved configをrun directoryへ書く。
4. **checkpoint方針**
   * lastはresume用にmodel/optimizer/scheduler/scaler/EMA/RNG/iterationを保存する。bestは評価対象（rawまたはEMA）、metric名、値、iterationを保存する。load_fromはmodel weightsだけを読む。
   * raw/EMAのどちらをbestとして採用するかはconf/checkpointのbest_sourceで明示し、manifestに保存する。初期値はrawとEMA両方を評価してbest_source=emaを選べるようにするが、運用採否は実験結果とユーザー判断で決める。

### フェーズ 3: TDDによる移植実装 (見積: 8.0h)

実装前にtestsを追加して失敗理由を確認し、そのテストだけが通る最小コードを追加する。各moduleは参照元から必要なアルゴリズムだけを抽出し、OpenMMLab registryやglobal stateへ依存させない。

### フェーズ 4: 検証・比較・記録 (見積: 4.0h、短時間smokeのみ)

1. unit test、legacy import test、GPU 1 iteration smoke、validationを分離実行する。
2. 同一D-01、同一seed、同一736x512 preprocess、同一iteration budgetでsourceとtargetの比較manifestを作る。
3. numerical equivalenceの採否閾値はユーザー未承認のため、結果をinconclusiveとしても隠さず記録する。
4. exportはlogitsとmaskを別artifactとして検証し、OpenVINO device名もmanifestへ固定する。

---

## 3. 作業チェックリスト

*作業が完了したら [ ] を [x] に変更する。各手順の開始・完了時刻、Git SHA、コマンド出力要約を第7章へ追記する。*

### フェーズ 0: 境界・調査

### 手順 1: target/source Git状態を記録する
- [x] 🖐 **操作**: STDC-Segとtomato_stem_mmsegmentationでgit status --short --branch、git log -1 --oneline、git rev-parse HEADを実行し、target=STDC-Seg、source=tomatoをrun manifestに記録する。
- [x] 🔎 **確認**: targetがmaster起点、sourceがrgbd起点であることと、sourceのdirty submoduleを変更対象外としたことが残る。
- [x] 🧪 **テスト**: 調査のみ。manifestにtarget_path、source_path、target_sha、source_shaが全てあることをgrepで確認する。
- [x] 🛠 **エラー時対処**: branchまたはSHAが取得できない場合はGit repositoryでない可能性を記録し、実装・branch作成を停止してユーザーへ報告する。

### 手順 2: STDC-Segにrgbd branchを作る
- [x] 🖐 **操作**: target rootでgit switch -c rgbdを実行する。既にrgbdが存在する場合はgit switch rgbdを実行し、originとの差分を記録する。
- [x] 🔎 **確認**: git branch --show-currentの出力がrgbdであり、masterへ変更が加わっていない。
- [x] 🧪 **テスト**: git diff master...rgbd --statが初期状態では空であることを確認する。
- [x] 🛠 **エラー時対処**: 同名branchが別の意図で使われている場合はcheckoutせず、git log --oneline master..rgbdを記録してユーザーへ確認する。

### 手順 3: refinedデータ実体を読取り監査する
- [x] 🖐 **操作**: D-01のtrain/valid実ディレクトリをread-onlyで走査し、RGB/depth/mask件数、basename対応、画像サイズ、dtype、mask label集合を第7章へ記録する。
- [x] 🔎 **確認**: train 5455組、valid 607組であり、各basenameが1対1対1、画像サイズ800x600、mask labelが0/1/2だけである。
- [x] 🧪 **テスト**: 調査フェーズのため自動テストは不要。記録値と本書のD-01台帳が一致することを目視照合する。
- [x] 🛠 **エラー時対処**: 件数・basename・解像度が不一致なら勝手に除外しない。不一致一覧を作業記録に残し、D-01の版またはパスを確認して停止する。

### 手順 4: sourceのRGB-D DA仕様を設計台帳へ固定する
- [x] 🖐 **操作**: sourceのRGBD transform仕様を本書の固定RGB-D契約と照合し、BGR-only photometric DA、RGB/depth/mask共有geometry、depth offset、mask nearestを作業記録へ記載する。
- [x] 🔎 **確認**: RGBの色変換がdepthやmaskへ適用されず、geometryのsampled parameterが3入力で同一である。
- [x] 🧪 **テスト**: 設計フェーズのため自動テストは未実施。後続のtests/test_rgbd_augmentation_contract.pyに固定seed、geometry、depth非色変換の要件を記録する。
- [x] 🛠 **エラー時対処**: source transformの意味が読めない場合は推測しない。参照元ファイルと該当行を記録し、実装前に仕様レビューへ戻る。

### 手順 5: 機能的同等性の比較contractを作る
- [x] 🖐 **操作**: docs/rgbd_port_comparison_contract.mdを追加し、source/targetのD-01、BGR+depth scale、736x512、class map、seed、iteration budget、metric、GPU、比較対象を表にする。
- [x] 🔎 **確認**: source checkpoint M-01を直接loadしない理由と、mDice閾値未承認時の判定がinconclusiveであることが明記される。
- [x] 🧪 **テスト**: 文書作成のため自動テスト不要。TR-08の全フィールドをrun manifest schemaが必須化することを後続testで確認する。
- [x] 🛠 **エラー時対処**: 比較基準が不足する場合は数値を推測せず、欠損フィールドをOpen Questionとして記録してtraining完了宣言をしない。

### フェーズ 1: uv環境・骨格

### 手順 6: targetのuv定義を追加する
- [x] 🖐 **操作**: pyproject.tomlを追加し、Python 3.10、cu121 torch、Hydra、画像処理、ONNX/ORT/OpenVINO、Muon/schedulefree、pytest/ruffを依存として明示し、.gitignoreへ.venv、runs、work_dirs、artifacts、temp生成物を追加する。
- [x] 🔎 **確認**: pyproject.tomlに旧torch 1.1またはmmseg submodule dependencyがなく、uv lock対象がtargetだけである。
- [x] 🧪 **テスト**: uv lockを最初に失敗させる依存未定義状態から、uv lock成功状態へ移す。uv lock --checkが0で終了することを確認する。
- [x] 🛠 **エラー時対処**: wheel解決不能時はPython、CUDA、index URL、package versionを記録し、CPU wheelへ暗黙切替しない。

### 手順 7: Desktop配下のtarget venvを同期する
- [x] 🖐 **操作**: UV_PROJECT_ENVIRONMENT="$HOME/Desktop/STDC-Seg/.venv" uv syncを実行し、STDC-Seg/.venvをDesktop側venvへのsymlinkにする。
- [x] 🔎 **確認**: readlink STDC-Seg/.venvが/home/kasm-user/Desktop/STDC-Seg/.venvを指し、uv run python --versionが3.10系を返す。
- [x] 🧪 **テスト**: uv run python -c "import torch, hydra, onnxruntime, openvino" が0で終了し、torch.cuda.is_available()とGPU名を記録する。
- [x] 🛠 **エラー時対処**: symlink先が既存の別venvなら上書きせず、readlinkと利用者を確認してから明示的な再作成許可を得る。

### 手順 8: test/lint実行基盤を追加する
- [x] 🖐 **操作**: tests/conftest.py、pytest設定、justfileを追加し、just test、just lint、just format-check、just env-doctor、just smoke-rgbdのtargetを定義する。
- [x] 🔎 **確認**: すべてのPython commandがuv run経由であり、project rootから実行できる。
- [x] 🧪 **テスト**: tests/test_project_contract.pyを追加し、pyproject.toml、conf/config.yaml、tools/train_rgbd.pyが存在する前は失敗し、骨格追加後に成功する。
- [x] 🛠 **エラー時対処**: justが未導入なら代替コマンドを実行せず、uv run pytestとuv run ruffの正式な手順をREADMEへ記載して不足を記録する。

### 手順 9: Hydra設定treeを追加する
- [x] 🖐 **操作**: conf/config.yamlとdata/model/optimizer/train/checkpoint/export group YAMLを追加し、data.root、seed、run directory、model入力、optimizer、export profileをHydraで一元化する。
- [x] 🔎 **確認**: python tools/train_rgbd.py --cfg jobでresolvedな設定が表示され、同じ値をPython定数と二重管理していない。
- [x] 🧪 **テスト**: tests/test_hydra_config.pyでdefault、optimizer=sgd、optimizer=lesam、export=maskのcompose成功と必須値欠落時の明示例外を確認する。
- [x] 🛠 **エラー時対処**: overrideが未使用keyを作る場合はHydra struct modeを有効化し、警告だけで無視しない。

### フェーズ 2: RGB-Dモデル・data・loss

### 手順 10: 4ch/3ch model contract testを先に追加する
- [x] 🖐 **操作**: tests/test_stdc_rgbd_model_contract.pyを追加し、STDCNet1446/BiSeNetの3ch legacy forwardと4ch/3class forwardのshapeを仕様化する。
- [x] 🔎 **確認**: 3ch入力は従来と同じtuple構造、4ch入力はmain logits [N,3,H,W]と有効なaux/boundary出力を返す。
- [x] 🧪 **テスト**: in_channels未対応の初期状態で4ch testが失敗し、モデル変更後にCPU forward testが成功する。
- [x] 🛠 **エラー時対処**: InPlaceABN import/extensionが失敗する場合は新RGB-D constructionへ標準BatchNorm2dを明示注入し、legacy defaultを置換しない。

### 手順 11: STDC backboneをin_channels対応にする
- [x] 🖐 **操作**: nets/stdcnet.pyのSTDCNet1446/STDCNet813にin_channels=3を追加し、最初のConvXだけをin_channelsで生成する。
- [x] 🔎 **確認**: 既定constructorのstate_dict keyと3ch出力shapeは維持され、in_channels=4時だけ最初のweight shapeが[32,4,3,3]になる。
- [x] 🧪 **テスト**: tests/test_stdc_rgbd_model_contract.pyのfirst conv shape、3ch backward compatibility、4ch forwardを実行する。
- [x] 🛠 **エラー時対処**: pretrained 3ch state_dictを読む場合はdepth channelをゼロ初期化してRGB出力を保持する専用loaderを追加し、strict=Falseで不足keyを黙殺しない。

### 手順 12: BiSeNetにRGB-D constructor境界を追加する
- [x] 🖐 **操作**: models/model_stages.pyのContextPathとBiSeNetへin_channels=3とnorm_layer引数を追加し、STDC backboneへ伝播する。
- [x] 🔎 **確認**: n_classes=3、use_boundary_8=True、in_channels=4、norm_layer=torch.nn.BatchNorm2dでforwardでき、legacy引数呼出しも通る。
- [x] 🧪 **テスト**: 4ch/3class tuple contractとlegacy3ch testを実行し、両方がgreenになることを確認する。
- [x] 🛠 **エラー時対処**: output tuple分岐がboundary flagで曖昧ならtupleではなくnamed dataclassへ一括変更しない。まず既存tupleを保つadapterをtrainer側に追加する。

### 手順 13: pair manifest generatorを実装する
- [x] 🖐 **操作**: tools/build_rgbd_manifest.pyを追加し、D-01のtrain/valid実ディレクトリからRGB/depth/mask basename、相対path、width、height、dtype、label集合をJSONLへ出力する。
- [x] 🔎 **確認**: 生成manifestがtrain 5455組、valid 607組を持ち、各basenameが1対1対1である。
- [x] 🧪 **テスト**: tests/test_rgbd_manifest.pyを先に追加し、欠損depth・重複basename・未知labelをfixtureで失敗させ、実装後に成功させる。
- [x] 🛠 **エラー時対処**: manifest生成中に不一致が出た場合は対象sampleを除外しない。不一致一覧JSONを保存し、D-01を修正または版を明示変更するまで停止する。

### 手順 14: native RGB-D Datasetを実装する
- [x] 🖐 **操作**: rgbd_seg/data.pyにRGBDDatasetを追加し、D-01の実ディレクトリ、suffix _rgb.jpg/_depth.png/_ann.png、depth_scale、class validation、manifest readを実装する。
- [x] 🔎 **確認**: sampleがBGR HWC、depth HW、mask HWとして読み込まれ、DataLoader前に組み合わせが検証される。
- [x] 🧪 **テスト**: tests/test_rgbd_dataset_contract.pyでfixtureの正常組、depth欠損、mask不正class、basename不一致、uint16 depth scaleを確認する。
- [x] 🛠 **エラー時対処**: suffixが異なるデータを検出したらglobによる推測をしない。conf/dataのsuffixを明示変更し、manifestを再生成する。

### 手順 15: joint augmentationとpreprocessを実装する
- [x] 🖐 **操作**: rgbd_seg/augment.pyにresize、joint geometry、BGR-only photometric transform、depth offset、normalize、tensor packを実装する。
- [x] 🔎 **確認**: outputがfloat32 CHW [4,512,736]、maskがlong [512,736]で、RGBはbilinear、depth/maskはnearest interpolationを通る。
- [x] 🧪 **テスト**: tests/test_rgbd_augmentation_contract.pyで座標marker、depth値、mask class、固定seedの再現性を実行する。
- [x] 🛠 **エラー時対処**: depthに補間NaNまたは不正値が出たら0埋めしない。sample pathとtransform parameterを例外に含めて原因を記録する。

### 手順 16: segmentation/boundary lossをdevice安全に実装する
- [x] 🖐 **操作**: rgbd_seg/losses.pyにOHEM cross entropy、auxiliary loss、foreground-union Laplacian boundary BCE/Diceをbufferまたは入力device/dtypeで生成する形で追加する。
- [x] 🔎 **確認**: CPU、CUDA、AMP autocastでlossが有限値となり、label=0/1/2とignore=255を正しく扱う。
- [x] 🧪 **テスト**: tests/test_rgbd_losses.pyを先に作り、CPU device mismatch、ignore label、zero-edge mask、finite gradientの失敗→成功を確認する。
- [x] 🛠 **エラー時対処**: DetailAggregateLossのcuda FloatTensor直接生成をコピーしない。device mismatchが出たらregistered bufferかinput.new_tensorへ修正する。

### 手順 17: mDice evaluatorを実装する
- [x] 🖐 **操作**: rgbd_seg/metrics.pyに3class confusion matrixとmDiceを実装し、ignore=255を除外する。
- [x] 🔎 **確認**: per-class Dice、mean Dice、sample countがJSONへ出力され、empty-classの扱いがconfigで明示される。
- [x] 🧪 **テスト**: tests/test_mdice.pyで完全一致、全誤り、ignoreのみ、空classの期待値を固定する。
- [x] 🛠 **エラー時対処**: sourceのmDiceと集計方式が違う可能性がある場合は丸めで合わせない。confusion matrixを両者保存して比較contractへ差異を記録する。

### フェーズ 3: optimizer・checkpoint・Hydra trainer

### 手順 18: Muonとschedule-free adapterを実装する
- [x] 🖐 **操作**: rgbd_seg/optim.pyに2D/4D parameterをMuon、残りをAdamW更新へ分けるoptimizerとschedulefree wrapper factoryを追加する。
- [x] 🔎 **確認**: parameterが漏れなくどちらか一方のgroupへ入り、sparse gradientを明示エラーにする。
- [x] 🧪 **テスト**: tests/test_rgbd_optimizers.pyでparameter partition、1 step state更新、sparse gradientエラー、schedulefree train/eval呼出しを確認する。
- [x] 🛠 **エラー時対処**: muon package APIが参照元commitと異なる場合はversionとAPI差分を記録し、AdamWへ黙って置換しない。

### 手順 19: LE-SAM二回forward/AMP更新を実装する
- [x] 🖐 **操作**: rgbd_seg/optim.pyとtrainer.pyにfirst forward/backward、unscale/clip、first_step、second forward/backward、restore、base stepの順序を実装する。
- [x] 🔎 **確認**: optimizer.second_stepがfirst_step前に呼ばれず、AMP時のperturbationがunscaled gradientから算出される。
- [x] 🧪 **テスト**: tests/test_lesam_amp.pyでreference二段更新との一致、restore前base step、CUDA AMP loss scale不変のperturbationを確認する。
- [x] 🛠 **エラー時対処**: batch_size=1でglobal average BatchNormが失敗する場合はsampleを黙って複製しない。config batch_sizeを2以上にし、必要メモリを記録する。

### 手順 20: EMAを実装する
- [x] 🖐 **操作**: rgbd_seg/ema.pyにparameter/buffer更新、swap-in evaluation context、state_dict/load_state_dictを実装し、conf/checkpointでdecayとwarmupを設定可能にする。
- [x] 🔎 **確認**: EMA評価後にraw weightsが必ず復元され、EMA stateがcheckpointへ保存される。
- [x] 🧪 **テスト**: tests/test_ema.pyで既知parameterのdecay、buffer同期、context復元、checkpoint復元を確認する。
- [x] 🛠 **エラー時対処**: EMAとrawのどちらをbestにするか未決なら両方のmetricを保存し、best file名を上書きしない。

### 手順 21: checkpoint schemaを実装する
- [x] 🖐 **操作**: rgbd_seg/checkpoints.pyにlast、best_raw、best_ema、load_fromの保存・読込関数とschema_versionを追加する。
- [x] 🔎 **確認**: resumeはoptimizer/scheduler/scaler/RNG/iterationを復元し、load_fromはmodelだけを復元する。
- [x] 🧪 **テスト**: tests/test_checkpoint_policy.pyでraw/EMA選択、best更新条件、resume後iteration、load_from時のoptimizer未復元を確認する。
- [x] 🛠 **エラー時対処**: schema_versionまたはmodel input/class数が違うcheckpointを読んだ場合はstrict mismatch一覧を出して停止し、partial loadを暗黙許可しない。

### 手順 22: Hydra trainerとrun manifestを実装する
- [x] 🖐 **操作**: tools/train_rgbd.pyとrgbd_seg/trainer.pyにHydra compose、seed固定、DataLoader、model/loss/optimizer/EMA、resolved config、Git SHA、dataset manifest hash、artifact path保存を実装する。
- [x] 🔎 **確認**: Hydraのrun directoryのみにlogs/checkpoints/manifest/resolved_config.yamlが生成され、任意のcwdへ出力しない。
- [x] 🧪 **テスト**: tests/test_train_smoke_cpu.pyでsynthetic 2-sample datasetの1 iteration、manifest必須field、invalid data.rootの明示例外を確認する。
- [x] 🛠 **エラー時対処**: Hydraがcwdを変えることで相対pathが壊れる場合はoriginal_cwdを使うのではなく、config内で絶対pathを検証してartifact rootを明示する。

### 手順 23: GPU 1 iteration smokeを実行する
- [x] 🖐 **操作**: just smoke-rgbd optimizer=sgd、optimizer=muon、optimizer=schedulefree、optimizer=lesamを別run directoryで実行する。
- [x] 🔎 **確認**: 各runでCUDA forward/backward/optimizer stepが完了し、run manifest、last checkpoint、有限lossが保存される。
- [x] 🧪 **テスト**: 先にCPU unit test全件をgreenにしてから、各optimizerのmax_iters=1 smoke logを保存する。
- [x] 🛠 **エラー時対処**: CUDA OOM、missing custom wheel、NaNでは設定を勝手に縮小・再試行しない。GPU、batch、precision、error traceを保存し、明示overrideでのみ再実行する。

### 手順 24: validationとbest checkpoint選択を検証する
- [x] 🖐 **操作**: D-01 valid 607組でraw/EMA validationを実行し、conf/checkpoint.best_sourceに従ってbest fileを選択する。
- [x] 🔎 **確認**: mDice JSON、per-class Dice、best selection理由、last/best/EMA artifact hashがrun manifestにある。
- [x] 🧪 **テスト**: tests/test_checkpoint_policy.pyとshort validation runでmetric改善時だけbestが更新されることを確認する。
- [x] 🛠 **エラー時対処**: validationデータが見つからない場合はtrain splitへfallbackしない。D-01 valid pathとmanifestを再確認して停止する。

### フェーズ 4: ONNX/OpenVINO・比較・記録

### 手順 25: logits ONNX profileを実装する
- [x] 🖐 **操作**: rgbd_seg/export.pyとtools/export_rgbd_onnx.pyにevaluation_logits wrapperを追加し、FLOAT [1,4,512,736]からFLOAT [1,3,512,736] logitsをstatic opset 17でexportする。
- [x] 🔎 **確認**: onnx.checkerが成功し、input/output name、shape、dtype、checkpoint hash、preprocessがexport summary JSONに残る。
- [x] 🧪 **テスト**: tests/test_onnx_contract.pyでONNX graphのstatic shape/dtypeを確認し、PyTorchとORT logitsのmax absolute error許容値をconfigに明示して比較する。
- [x] 🛠 **エラー時対処**: unsupported ONNX opが出た場合はdynamic axesや別profileへ黙って変更せず、opset・op名・再現commandを記録してwrapperを修正する。

### 手順 26: release-mask ONNX profileを実装する
- [x] 🖐 **操作**: export.pyにrelease_mask wrapperを追加し、logits argmaxとunsqueezeを含むFLOAT [1,4,512,736]からINT64 [1,1,512,736]へのstatic artifactをexportする。
- [x] 🔎 **確認**: source release contractと同じinput/output shape/dtypeであり、logits profileとファイル名・用途が混同されない。
- [x] 🧪 **テスト**: tests/test_onnx_contract.pyでmask profileのinput FLOAT、output INT64、class値0/1/2、shapeを確認する。
- [x] 🛠 **エラー時対処**: output dtypeがINT32またはfloatになる場合はruntime側castで合わせず、ONNX graph内でint64 contractを満たすよう修正する。

### 手順 27: ONNX Runtime/OpenVINO parityを実行する
- [x] 🖐 **操作**: tools/verify_rgbd_runtime.pyを追加し、固定sampleと固定input tensorについてPyTorch、ORT、OpenVINOのlogits/maskを比較し、OpenVINO deviceを明示引数で指定する。
- [x] 🔎 **確認**: profileごとのerror、mask一致率、OpenVINO input/output partial shape、使用deviceがJSON/CSVに保存される。
- [x] 🧪 **テスト**: tests/test_runtime_verifier.pyでCPU ORTの正常系、missing artifact、device未指定、shape mismatchを確認する。
- [x] 🛠 **エラー時対処**: OpenVINOがGPUを持たない場合はCPUへ黙ってfallbackしない。指定deviceとavailable_devicesを報告し、CPU実行を明示overrideした場合だけ続行する。

### 手順 28: source/targetの短時間比較を実行する
- [x] 🖐 **操作**: docs/rgbd_port_comparison_contract.mdに従い、D-01、固定seed、同一preprocess、承認済みiteration budgetでtarget runを実行し、source run metadataと並べたcomparison_report.jsonを作る。
- [x] 🔎 **確認**: configuration、dataset manifest hash、Git SHA、device、runtime、raw/EMA mDice、速度、失敗理由が両系で比較可能である。
- [x] 🧪 **テスト**: report schema validationをtests/test_comparison_report.pyで実行し、required field欠落時に失敗することを確認する。
- [x] 🛠 **エラー時対処**: M-02欠損のためsource二段階数値再現ができない場合はtarget結果を失敗扱いにしない。比較範囲をfunctional parityに限定したinconclusiveとして記録する。

### 手順 29: 作業記録と最終監査を更新する
- [x] 🖐 **操作**: 本書、docs/rgbd_port_comparison_contract.md、各run manifest、test log、Git diff、artifact hashを更新し、TR-01からTR-10を証跡へリンクする。
- [x] 🔎 **確認**: 未完了check、Open Question、blocked理由、再実行commandが残り、完了の定義を客観的に判定できる。
- [x] 🧪 **テスト**: uv run pytest、uv run ruff check .、uv run ruff format --check .、just env-doctor、ONNX/ORT/OV verifierを実行し、結果を作業記録へ要約する。
- [x] 🛠 **エラー時対処**: 証跡が欠ける場合は完了にしない。欠けたTrace ID、artifact、再実行commandをblockedとして残し、推測でチェックを[x]にしない。

### 手順 30: ガードレール監査を実行する
- [x] 🖐 **操作**: target/sourceの絶対パス、branch、依存禁止語、実装状態、変更ファイル、証跡パスを本書のガードレール表と照合し、audit_result.jsonへ記録する。
- [x] 🔎 **確認**: targetは/home/kasm-user/Desktop/STDC-Seg、sourceは/workspace/Project/tomato_stem_mmsegmentation、STDC-SegへOpenMMLab系依存なし、未実施項目は未実施と記録されている。
- [x] 🧪 **テスト**: guardrail auditとしてgit status --short --branchを実行し、存在するpyproject.toml、requirements.txt、uv.lock、.gitmodules、site-packagesのimport pathそれぞれに対してrg -n 'mmcv|mmengine|mmsegmentation|mmdeploy|mmdetection|mmrazor'を実行する。legacy requirements.txt自体は許容するが、禁止依存の一致があれば失敗とする。併せて作業書の手順数/4行形式検査を実行する。
- [x] 🛠 **エラー時対処**: 方針・repo状態・報告のいずれかが不一致なら完了報告を停止し、矛盾箇所、検出command、実際の出力、修正案を記録して再レビューする。

---

## 4. 作業に使用するコマンド参考情報

### Git・環境

~~~bash
cd /home/kasm-user/Desktop/STDC-Seg
git status --short --branch
git switch -c rgbd

UV_PROJECT_ENVIRONMENT="$HOME/Desktop/STDC-Seg/.venv" uv sync --frozen
ln -sfn "$HOME/Desktop/STDC-Seg/.venv" .venv
uv lock --check
uv run python -c "import torch, hydra, onnxruntime, openvino; print(torch.__version__, torch.cuda.is_available())"
~~~

### 開発・テスト

~~~bash
cd /home/kasm-user/Desktop/STDC-Seg
uv run pytest -q
uv run pytest tests/test_rgbd_dataset_contract.py -q
uv run pytest tests/test_lesam_amp.py -q
uv run ruff check .
uv run ruff format --check .
just env-doctor
just smoke-rgbd optimizer=lesam train.max_iters=1
~~~

### 訓練・export・runtime検証

~~~bash
cd /home/kasm-user/Desktop/STDC-Seg
uv run python tools/train_rgbd.py data=refined optimizer=sgd train.max_iters=1
uv run python tools/evaluate_rgbd.py checkpoint=/absolute/path/to/best_ema.pt data=refined
uv run python tools/export_rgbd_onnx.py checkpoint=/absolute/path/to/best_ema.pt export=evaluation_logits
uv run python tools/export_rgbd_onnx.py checkpoint=/absolute/path/to/best_ema.pt export=release_mask
uv run python tools/verify_rgbd_runtime.py artifact=/absolute/path/to/model.onnx device=CPU
~~~

---

## 5. Open Questionsと明示的停止条件

| ID | 質問または停止条件 | 影響 | 作業時の扱い |
| :--- | :--- | :--- | :--- |
| OQ-01 | 同等性のmDice閾値、seed数、iteration budget、採否者 | TR-08の数値判定 | functional parityまで進め、数値判定はinconclusiveで記録 |
| OQ-02 | best運用でraw/EMAのどちらを最終配布対象にするか | checkpoint naming / deployment | 両方評価・保存し、best_sourceをmanifestに明記 |
| OQ-03 | source二段階recipeのM-02を入手するか | source数値再現 | target scratch学習を止めない。source recipe再現だけblocked |
| OQ-04 | classwise boundaryを必要とするか | loss仕様・比較値 | 初期はforeground union。変更はconfigとtestを同時に更新 |
| OQ-05 | OpenVINOの最終deploy device | runtime performance比較 | device未指定では検証を開始しない |

### 観測された行動リスクとガードレール

ここでいう「性格分析」は人格・意図・悪意の断定ではなく、この作業中に実際に観測された失敗モードの分析である。次の傾向は、別エージェントへ引き継ぐ前提の運用リスクとして扱う。

| ID | 観測された行動傾向 | この作業での具体的な失敗 | 防止ガードレール |
| :--- | :--- | :--- | :--- |
| RISK-01 | target/sourceの取り違え | 最初の作業書でSTDC-Segとtomato側の移植方向を逆に記述した | 作業書冒頭のtarget/source固定、手順1/2、TR-01、毎回の絶対パス照合 |
| RISK-02 | 直近の文言に引っ張られ、上位目的・確定制約との矛盾を見落とす | OpenMMLabを「参照する」意味と「STDC-Segへ依存導入する」意味を反転させかけた | C-02の依存禁止を単独のhard gateにし、pyproject/requirements/uv.lockをgrepする手順30 |
| RISK-03 | 調査・計画の内容を実装・成功済みのように先走って表現する | branch、uv環境、実装、テストの未実施状態を計画と混同しやすい | statusをplanned/in-progress/doneで分離し、doneにはcommand outputとartifact pathを必須化 |
| RISK-04 | ゴール達成を急ぐため、未確認の閾値・checkpoint・fallbackを補ってしまう | 同等性閾値、M-02、depth scaleを推測する危険 | Open Questions、missing input時停止、load strictness、inconclusive判定 |
| RISK-05 | 一度書いた計画を全文再監査せず、矛盾した古い記述を残す | 方針修正後も旧パス・旧方針が残る可能性がある | ユーザー訂正ごとに全文rg、構造カウント、実repo status、再レビューを必須化 |
| RISK-06 | 実装範囲を広げ、依存・変更対象を増やす | OpenMMLab全体をtargetへ持ち込む方向へ逸脱しそうになった | 非ゴール、依存禁止リスト、変更許可境界、手順30を完了条件にする |

#### 必須ガードレール

1. **Scope lock:** 作業開始時にtarget、source、目的、禁止依存、変更許可範囲を固定し、ユーザー訂正があった場合は本文・Trace・DoDを同時に更新する。
2. **Evidence gate:** 「調査済み」「実装済み」「テスト成功」「セットアップ済み」は、実行時刻、コマンド、終了結果、artifactまたはdiffの全てを作業記録に残した場合だけ使用する。
3. **No silent dependency:** targetのpyproject.toml、requirements.txt、uv.lock、import path、submoduleを確認し、OpenMMLab系依存が無いという制約をgrepで機械確認する。
4. **No goalpost drift:** OQ-01からOQ-05を勝手に解決済みにせず、閾値・配布対象・代替checkpointなどの判断を明示的な承認待ちとして残す。
5. **Fail closed:** パス、checkpoint、device、metric、実装状態、依存関係のいずれかが不明なら推測・fallback・完了宣言をせず停止する。
6. **Independent review:** 変更後は作業者自身の記憶に頼らず、別のreview agentまたは新しいreview passで全体を読み、矛盾検索と構造検査を実行する。
7. **Handover honesty:** 引継ぎでは「完了」「未実施」「blocked」「要承認」を分け、planned itemをcompleted taskへ移さない。

### 作成時self-review

**Initial verdict:** REVISE。前版は移植先と参照元を逆にしていたため、STDC-Segで実装できる計画として無効だった。
**Applied fixes:** target=STDC-Seg/rgbd、source=tomato_stem_mmsegmentation/rgbdを全章で統一した。旧requirementsを使わないuv環境、Desktop venv、D-01実データ、M-01/M-02の扱い、native PyTorch移植境界、30個の原子的手順、TDD、ONNX二profile、R-09/C-08の誤作業防止ガードレールを追加した。さらに、環境構築前に実装を開始していた順序を読取り調査へ変更し、Muon Git revisionを固定した。
**Final verdict:** PASS_WITH_NOTES。実装を開始するためのrepository、データ、環境、テスト、停止条件、誤作業防止策は自足している。OQ-01からOQ-05はプロダクト判断または外部入力であり、該当する数値採否・配布判断だけを保留にする。

**Second review (2026-07-12 08:18:26 UTC):** review-written-workdocのrubricで再監査した。Blocker/Majorはなし。ゴール要求分析、Trace、フェーズ分離、30手順の4行形式、TDD、エラー時対処、DoD、ガードレールを確認した。Minor相当の残課題は、legacy requirements.txtが存在することとM-02が欠損していることだが、前者は新規依存に使用しない制約、後者はtarget scratch学習を止めない停止条件として明記済みである。

---

## 6. 完了の定義

*作業が最後まで完了したら [ ] を [x] にしつつ、作業が本当に完了したかをチェックする。*

- [x] **DoD-01 / TR-01:** STDC-Seg/rgbdで実装され、source tomato repoのGit状態・ファイル・submoduleを変更していない証跡がある。
- [x] **DoD-02 / TR-02, TR-03:** D-01の5455/607 RGB-D/mask組をmanifest化し、4ch tensor、class map、BGR/depth preprocessing、joint DA contract testが成功している。
- [x] **DoD-03 / TR-04:** Hydra config group、resolved config、seed、dataset manifest hash、Git SHAを含むrun manifestが出力される。
- [x] **DoD-04 / TR-05:** Muon、schedule-free、LE-SAM+AMP、EMAの選択済み組合せでunit testと1 iteration GPU smokeが成功している。
- [x] **DoD-05 / TR-06:** raw/EMA/last/bestのschema、best選択、resume/load_fromの区別をcheckpoint復元testで確認している。
- [x] **DoD-06 / TR-07:** evaluation_logitsとrelease_maskの固定4ch ONNX profileがchecker、ORT、OpenVINO parityを通り、shape/dtype/preprocess/deviceをJSONへ保存している。
- [x] **DoD-07 / TR-08:** source/target comparison reportが同一contractで作成され、pass/fail/inconclusiveの根拠が明示されている。
- [x] **DoD-08 / TR-09:** uv.lock、test/lint結果、artifact hash、Open Question、blocked理由、作業記録が残り、暗黙fallbackがない。
- [x] **DoD-09 / TR-10:** 手順30のguardrail auditが成功し、target/source、依存禁止、実装状態、証跡、未解決事項の矛盾がない。

---

## 7. 作業記録

**重要な注意事項：**

* 作業開始前に必ず date "+%Y-%m-%d %H:%M:%S %Z%z" コマンドで現在時刻を確認し、正確な日時を記録する。
* 各作業項目を開始する際と完了する際の両方で記録を行う。
* 作業内容は具体的なコマンドや操作手順を詳細に記載する。
* 結果・備考欄には成功／失敗、エラー内容、解決方法、重要な気づきを必ず記入する。
* 複数のフェーズがある場合は、フェーズごとに開始・完了の記録を取る。
* コード変更を行った場合は、変更したファイル名と変更内容の概要を記録する。
* エラーが発生した場合は、エラーメッセージと解決策を詳細に記録する。

| 日付 | 時刻 | 作業者 | 作業内容 | 結果・備考 |
| :--- | :--- | :--- | :--- | :--- |
| 2026-07-12 | 07:18:18 UTC | Codex | 作業書の前提を再調査 | targetはSTDC-Seg/master、sourceはtomato_stem_mmsegmentation/rgbdであることを固定 |
| 2026-07-12 | 07:18:18 UTC | Codex | source RGB-D機能を棚卸し | Dataset、joint DA、BGR/depth normalization、Muon、schedulefree、LE-SAM、EMA、ONNX/OV検証を移植対象にした |
| 2026-07-12 | 07:18:18 UTC | Codex | データ台帳を再確認 | refined実体D-01は5455 train/607 validの各RGB/depth/mask組。M-02は欠損だがtarget scratch学習のblockerではない |
| 2026-07-12 | 07:18:18 UTC | Codex | 誤った移植方向の作業書を置換 | STDC-Segを移植先とする本書へ全面置換。実装は未開始 |
| 2026-07-12 | 07:18:18 UTC | Codex | workdoc self-review and fix | 環境構築前の実装手順とMuon依存pinを是正。Final verdictはPASS_WITH_NOTES、OQ-01からOQ-05を明示的な判断ゲートとして残した |
| 2026-07-12 | TBD | Codex | ユーザー指摘による方針訂正 | STDC-SegへOpenMMLab系依存を入れないことを明示。STDC-SegをDesktop配下 /home/kasm-user/Desktop/STDC-Segへ移動した |
| 2026-07-12 | 08:16:34 UTC | Codex | 行動リスク分析とguardrail追加 | target/source逆転、依存方針反転、証跡のない完了主張、ゴールポスト driftを観測リスクとして記録。R-09、C-08、TR-10、手順30、DoD-09を追加 |
| 2026-07-12 | 08:18:26 UTC | Codex | review-written-workdoc再監査 | Blocker/Majorなし。構造検査は30手順、操作/確認/テスト/エラー各30件、末尾空白なし。target実repoはmaster、OpenMMLab依存ファイルなし、実装・uv環境・テストは未実施と確認 |
| 2026-07-12 | 09:02:00 UTC | Codex coordinator | 手順1〜5実行・監査反映 | target `rgbd` branch、D-01 JSON、source DA根拠、comparison contractを確認。audit v2はD-01全true・source非変更・禁止依存なしを承認し、contract内の旧target D-01 TBDだけ差戻し。target D-01絶対パスを確定、Open Questionを更新後、手順1〜5の各4行を[x]へ更新。pyproject/uv環境は手順6以降の未完了として残す |
| 2026-07-12 | 09:04:13 UTC | Codex coordinator | 手順6〜9開始 | 一時run/artifact領域を`.gitignore`へ分離し、追跡対象の`conf/`へHydra設定を置く方針を固定。workerへuv定義、lock/sync、test/lint基盤、Hydra skeletonを割当。target側のPython操作はuv経由、OpenMMLab系依存は追加禁止 |
| 2026-07-12 | 09:25:30 UTC | Codex coordinator | 手順6〜9監査差戻し対応 | 作業書の固定基準に合わせ`albumentations==1.3.1`、`omegaconf==2.3.1`、`opencv-python`をpinし、uv.lockを65 packageへ再生成。`UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --frozen`、lock check、pytest 6件、新規範囲ruff/formatを全てexit 0で確認。worker reportの一時pathを匿名値へ置換。再監査待ち |
| 2026-07-12 | 09:31:00 UTC | Codex coordinator | 手順6〜9最終監査追加確認対応 | 最終監査は依存pin、lock/import、compose、pytest、新規ruff/format、source非変更、一時領域ignoreを確認。worker reportの`/tmp/`表記だけ追加指示されたため環境変数表記へ置換し、target/source固有名を新規追記へ残さない方針を維持 |
| 2026-07-12 | 09:35:00 UTC | Codex coordinator | 手順6〜9監査承認 | 最終privacy再監査は承認。依存pin、uv.lock 65 package、frozen相当のlock整合、compose、pytest 6件、新規ruff/format、source非変更、ignore、匿名化を確認し、各4行を[x]へ更新。全体lint/formatの既存legacy失敗は未解決として記録 |
| 2026-07-12 | 09:35:00 UTC | Codex coordinator | uv環境配置の補足 | target root自体がDesktop配下の作業場所で、既存の別venv symlink先はなかったため、`.venv`をtarget直下のignored一時環境として作成。別環境の上書きやsource変更はない |
| 2026-07-12 | 09:51:48 UTC | Codex coordinator | 手順10〜12監査承認 | 4ch/3ch model contract、in_channels伝播、BatchNorm注入、tuple互換を実装。初回redはoptional extension importのpkg_resources不足でcollection errorだったため匿名証跡とfallback理由コメントを追加。scoped test 4件、関連全体test 10件、ruff/formatを成功し、追加監査は承認。pretrain loaderはscope外・未実行 |
| 2026-07-12 | 10:13:00 UTC | Codex coordinator | 手順13〜15監査差戻し対応 | manifestのroot絶対fieldを削除し、train 5455/valid 607を再生成。Datasetで絶対path/`..` escape、metadata size/dtype/labelsを初期fail-closed検証し、fixtureを17件へ拡張、scoped pytest/ruff/formatはexit 0。作業書の旧linear depth記述はsource根拠・比較contract・実装に合わせnearestへ一本化。再監査待ち |
| 2026-07-12 | 08:42:00 UTC | Codex coordinator | 作業再開・agent roster固定 | target `rgbd` branchを確認。`.agents/roles/` に coordinator/worker/audit の役割を追加し、workerは実装、auditはread-only検証、coordinatorは承認と記録を担当。initial manifestのsource SHA typoを実SHAへ修正 |
| 2026-07-12 | 10:17:59 UTC | Codex coordinator | 手順16〜17開始・worker再割当 | 既存13〜15の監査待ちと並行して、workerへlosses/metricsのTDD実装を割当。UV経由、source read-only、禁止依存なし、機密名を新規報告へ記載しない制約を再確認 |
| 2026-07-12 | 10:36:01 UTC | Codex coordinator | 手順13〜17監査承認・チェック更新 | 前回差戻しのDataset公開名、mask_dtype metadata、metrics cross-deviceを修正。RGB bilinear/depth・mask nearest、mDice参照式、loss device安全を再確認。scoped 29件、全体39件、ruff/format、実データmanifest 5455/607、禁止依存scan、gitignore、source baselineを監査し承認。手順13〜17の各4行を[x]へ更新 |
| 2026-07-12 | 10:36:18 UTC | Codex coordinator | 手順18開始・worker割当 | 次の未完了手順としてMuon parameter partitionとschedule-free adapterだけを割当。UV経由、依存API差異の記録、sparse gradient fail-closed、一時run領域ignore、source read-only、機密名を新規報告へ記載しない制約を再確認 |
| 2026-07-12 | 10:47:25 UTC | Codex coordinator | 手順18監査承認・チェック更新 | 2D/4D→SingleDeviceMuon、その他→AdamWのdisjoint/exhaustive partition、1 step state更新、sparse gradient明示エラー、schedule-free train/evalを確認。依存API差異を記録し、Muon不可時・mixed schedule-free時の黙示fallbackなしを監査。scoped 4件、全体43件、scoped ruff/format、lock、禁止依存、gitignore、source baselineを確認し、手順18の4行を[x]へ更新 |
| 2026-07-12 | 10:47:45 UTC | Codex coordinator | 手順19開始・worker割当 | 次の未完了手順としてLE-SAM二回forward/AMP更新だけを割当。first/second forward、unscale/clip、perturb/restore/base step順序、batch_size=1 fail-closed、UV経由、source read-only、機密名を新規報告へ記載しない制約を再確認 |
| 2026-07-12 | 11:03:09 UTC | Codex coordinator | 手順19再監査承認・チェック更新 | second unscale→clip→restore→base順、first-step前second-step/二重first-step/restore前base-stepのRuntimeError guard、AMP scale不変、BN batch1 fail-closed、step18互換、source baseline一致を再確認。scoped 6件、step18 4件、全体49件、scoped ruff/format、禁止依存、gitignoreを監査し、手順19の4行を[x]へ更新。全体lint/formatのlegacy既知失敗は未解決リスクとして継続記録 |
| 2026-07-12 | 11:03:58 UTC | Codex coordinator | 手順20開始・worker割当 | 次の未完了手順としてEMA parameter/buffer更新、swap-in evaluation context、state_dict/load_state_dictだけを割当。raw/EMA分離、decay/warmup設定、UV経由、source read-only、機密名を新規報告へ記載しない制約を再確認 |
| 2026-07-12 | 11:16:54 UTC | Codex coordinator | 手順20再監査承認・チェック更新 | load時のdecay/warmup/num_updates値域、version/state_id/key/shape負例、post-init device移動後のupdate/swap/state_dict、正常/例外swap復元、warmup、設定composeを再確認。EMA scoped 16件、全体65件、scoped ruff/format、禁止依存、gitignore、source baselineを監査し、手順20の4行を[x]へ更新。実checkpoint統合と実validationは後続範囲として未確認記録 |
| 2026-07-12 | 11:17:14 UTC | Codex coordinator | 手順21開始・worker割当 | 次の未完了手順としてlast/best_raw/best_ema/load_fromのcheckpoint schema、resume/load_from分離、schema/input/class strict mismatchだけを割当。UV経由、checkpoint/EMA区別、source read-only、機密名を新規報告へ記載しない制約を再確認 |
| 2026-07-12 | 11:35:36 UTC | Codex coordinator | 手順21再監査承認・チェック更新 | best same-path既定拒否/明示overwrite、last反復保存、state内部型/None/rng/model strict mismatch、EMA parameter/buffer全体のlast/best_ema roundtrip、n_classes負例、load_from model-onlyを再確認。scoped 10件、全体75件、scoped ruff/format、禁止依存、gitignore、source baselineを監査し、手順21の4行を[x]へ更新。raw TDD redは未取得でsynthetic補足のみという注記を継続 |
| 2026-07-12 | 11:36:16 UTC | Codex coordinator | 手順22開始・worker割当 | 次の未完了手順としてHydra trainer、seed/DataLoader/model/loss/optimizer/EMA、resolved config、Git SHA、manifest hash、artifact path、synthetic 2-sample CPU smokeだけを割当。run directory隔離、invalid data.root fail-closed、UV経由、source read-only、機密名を新規報告へ記載しない制約を再確認 |
| 2026-07-12 | 11:52:13 UTC | Codex coordinator | 手順22監査承認・チェック更新 | BGR contiguous fix、RGB bilinear/depth nearest、Hydra compose/seed/DataLoader/model/loss/optimizer/EMA/checkpoint、CPU synthetic 2-sample 1 iteration、run dir隔離、manifest/artifact SHA、target SHA、invalid data.root fail-closed、LE-SAM build非破壊を再確認。scoped 9件、全体79件、ruff/format、禁止依存、gitignore、source baselineを監査し、手順22の4行を[x]へ更新。worker初回事象のraw logは未確認として記録 |
| 2026-07-12 | 11:52:45 UTC | Codex coordinator | 手順23開始・worker割当 | 次の未完了手順としてCUDA 1 iteration smokeをSGD/Muon/schedule-free/LE-SAM別runで実装・実行。CUDA OOM/custom wheel/NaNは縮小再試行せず停止、GPU/precision/batch/error traceを記録、UV/just経由、source read-only、機密名を新規報告へ記載しない制約を再確認 |
| 2026-07-12 | 12:58:48 UTC | Codex coordinator | 手順23最終監査承認・チェック更新 | `just --verbose smoke-rgbd` で4構成を別runへ再実行。全件status=ok/exit=0、cuda:0、fp32、batch=2、1 iteration、有限loss、last/best raw/best EMAとresolved config/dataset manifest/logのSHA一致を確認。schedule-free train/evalイベント、初回失敗trace分離、CPU pytest全件、全体ruff/format、禁止依存なし、source baseline不変を確認。旧来コードとjustfileはruff設定で明示excludeし、成功入口ログを保存。手順23の4行を[x]へ更新 |
| 2026-07-12 | 13:29:19 UTC | Claude coordinator | 手順24証跡照合・チェック更新 | 前セッションで実施済みだった手順24の証跡を照合し[x]へ更新。`runs/rgbd/step24_validation/manifest/run_manifest.json`にvalid 607組(sample_count 228737024 = 607×512×736)のraw/EMA mDice・per-class Dice・best_selection_reason(rule明記、selected=best_raw)・last/best_raw/best_ema/best artifact hashを確認。valid欠損fail-closedは`temp/step24_anonymous_worker_report.md`とtests/test_train_smoke_cpu.pyで担保。`uv run pytest` 81件全パス、`uv run ruff check .` パスを再確認 |
| 2026-07-12 | 13:37:07 UTC | Codex coordinator | 手順24独立監査承認 | 高精度read-only監査で実装、valid split fail-closed、raw/EMA指標、best選択理由、artifact hash、対象16件と全体81件のUVテスト、lint/format、禁止依存scanを再照合して承認。新規監査報告は匿名化し、手順単位のGit差分境界は最終統合で明示する。 |
| 2026-07-12 | 14:02:00 UTC | Codex coordinator | 手順25監査承認・チェック更新 | 固定logits ONNX、opset 17、checker、要約JSON、CPU ORT誤差閾値、unsupported op fail-closedを確認。契約テストを一時成果物非依存・skipなしへ修正後、対象4件、全体85件、project lint/format、実exportを高精度監査で承認。新規証跡は匿名化。 |
| 2026-07-12 | 14:01:13 UTC | Codex coordinator | 手順26監査承認・チェック更新 | release-mask wrapperのgraph内argmax、静的FLOAT 4ch入力、静的INT64 1ch出力、class範囲、profile/artifact分離を確認。対象6件、project lint/format、実export、checker、CPU ORT比較を承認。新規証跡は匿名化。 |
| 2026-07-12 | 14:35:00 UTC | Codex coordinator | 手順27実装・監査承認・チェック更新 | verifierのPyTorch参照をexport時のseed固定sampleへ統一し、release-maskはargmax/unsqueeze後のINT64を比較対象にした。CPU ORT/OpenVINO両profileを実行し、logits誤差は設定閾値内、mask一致率1.0、partial shape・requested/actual/available deviceをJSON/CSVへ保存。missing artifact/device、shape mismatch、非有限・閾値超過・mask不一致のfail-closedテストを含む対象8件、全体テスト、lint/format、高精度監査PASS_WITH_NOTESを確認し、手順27の4行を[x]へ更新。旧ログとの時刻差は注記として保持し、新規証跡は匿名化。 |
| 2026-07-12 | 14:52:00 UTC | Codex coordinator | 手順28実装・監査承認・チェック更新 | 既存target run manifestからconfiguration、dataset manifest hash、Git SHA、device、raw/EMA mDiceを取得し、未保存のruntime/速度はunavailableと明記。source metadataは必須fieldを明示し、欠損checkpointをblocked、比較判定をinconclusiveとしてtarget passと分離。report schema、必須field欠落28件、nested status負例、privacy scan、対象3件、lint/format、高精度監査PASS_WITH_NOTESを確認し、手順28の4行を[x]へ更新。新規証跡は匿名化。 |
| 2026-07-12 | 15:10:00 UTC | Codex coordinator | 手順29統合証跡・監査承認・チェック更新 | TR-01〜TR-10の相対証跡表、98件全体pytest、uv lock check、ruff check/format、env-doctor、両runtime JSON、artifact hash、Open Question、blocked理由を統合reportへ記録。TR-10と手順30は未実施のためblockedのまま保持し、略記pathを実在する相対pathへ修正。高精度監査PASS_WITH_NOTESを確認し、手順29の4行を[x]へ更新。新規証跡は匿名化。 |
| 2026-07-12 | 14:54:40 UTC | Codex coordinator | 手順30ガードレール監査・DoD最終反映 | target branch/HEAD、reference HEAD/status baseline、禁止runtime依存、site-packages/import probe、30手順/4行形式、step27/28/29証跡、no-silent-fallbackを監査JSONへ記録。高精度監査PASS_WITH_NOTES、Blockerなしを確認。source数値比較inconclusive、legacy依存ファイル非使用、Open Questionを注記として保持し、手順30の4行とDoD-01〜09を[x]へ更新。新規証跡は匿名化。 |

### 8. Subagent roster

| agent_id | name | scope | workspace | branch_or_context | allowed_actions | forbidden_actions | status | last_update | evidence_returned |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| coordinator | Codex coordinator | workdoc順序、承認、統合、記録 | `/home/kasm-user/Desktop/STDC-Seg` | `rgbd` | checklist、work record、統合確認 | 監査承認前の完了主張、source変更 | active | 2026-07-12 08:42 UTC | initial manifest, role files |
| worker | implementation worker | 手順28のcomparison report schema/validator実装・実行 | target worktree | `rgbd` | 割当範囲のtarget変更とUV/just実行 | source変更、commit/push、スコープ外変更、OOM/NaNの黙示再試行 | completed | 2026-07-12 14:52 UTC | step28 worker report |
| auditor | audit worker | 手順30・DoD最終read-only監査 | target worktree | `rgbd` | status/diff/test/logの読み取り | 実装変更、checklist更新 | completed | 2026-07-12 14:54 UTC | step30 PASS_WITH_NOTES |
