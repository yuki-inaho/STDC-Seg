# LLMオンボーディングサマリー

## 1. プロジェクト概要と目的

- **プロジェクト名称・領域:** standalone RGB-D semantic segmentation の実装・検証
- **最終成果物:** 4ch（RGB+depth）入力、学習・checkpoint・EMA、ONNX/OpenVINO出力と検証を含む、uvで再現可能な実装
- **ビジネス背景・価値:** RGBだけでは得にくい距離情報を加え、対象領域の分割精度と推論時の再現性を高める
- **現時点の進捗サマリ:** 作業書の30手順、runtime parity、比較report、guardrail audit、DoD証跡まで完了。数値比較は参照checkpoint欠損のため`inconclusive`として保持

## 2. クリティカルな要求・制約

- target側へOpenMMLab系runtime依存を追加しない。既存のlegacy dependency fileも新環境では使用しない
- Python操作はtargetのuv環境経由で実行し、`uv.lock`を依存解決の正本にする
- 参照実装側はread-only。targetとreferenceの役割・branch・baselineを混同しない
- 参照checkpointをtargetへ直接loadしない。欠損checkpoint、未確定metric、device、seed、iteration budgetを推測しない
- RGB-Dは4ch入力、3-class segmentation、固定shape契約を維持する。depthとmaskのgeometry変換はnearest、RGBの指定変換を守る
- ONNX release-maskはgraph内でargmaxを行い、INT64・class値契約を満たす。runtime側の黙示castやfallbackは禁止
- OpenVINO deviceは明示指定し、利用不能時にCPUへsilent fallbackしない
- 未実施事項は完了扱いにせず、証跡・blocked理由・再実行条件を記録する

## 3. 参照すべき合意済み資料

| 種別 | ファイル/リンク | 概要・用途 |
|------|------------------|------------|
| 要求定義書 | `temp/workdoc_*.md` | 30手順、Trace、DoD、ガードレール、blocked条件の正本 |
| 要件・比較契約 | `docs/rgbd_port_comparison_contract.md` | 入力、前処理、metric、比較範囲、未確定事項の契約 |
| 進捗・監査 | `runs/rgbd/step29_anonymous_integration_evidence_report.md` | TR-01〜TR-10の証跡対応と統合状態 |
| guardrail監査 | `runs/rgbd/audit_result.json`、`runs/rgbd/auditor_step30_final_report.md` | branch、reference baseline、依存禁止、privacy、no-fallbackの監査結果 |
| テスト資産 | `tests/` | dataset、augmentation、model、optimizer、EMA、checkpoint、export、runtime、comparisonの契約テスト |
| 実装 | `rgbd_seg/`、`tools/`、`conf/` | データ、loss、optimizer、EMA、checkpoint、trainer、export、runtime verifier、Hydra設定 |
| 既知課題リスト | `runs/rgbd/step28_comparison/comparison_report.json` | 参照checkpoint欠損、数値比較`inconclusive`、未保存値の扱い |

## 4. タスク境界（任せること / 任せないこと）

### 任せるタスク

- `rgbd_seg/`、`tools/`、`tests/`、`conf/`の範囲で、既存契約に沿った実装・テストを追加する
- uv環境でunit test、lint、format、smoke、export/runtime検証を実行し、相対pathの証跡を残す
- 失敗時の再現条件、error trace、artifact hash、status（pass/fail/inconclusive/blocked）を記録する
- 作業書の未完了手順について、実装前にscopeと受入条件を明示する

### 任せないタスク

- reference側の変更、submoduleの更新、外部checkpointの補完・改変
- OpenMMLab系依存のtarget導入、legacy requirementsへの依存切替、silent fallback
- 数値metric、seed、iteration budget、device、checkpoint pathの推測や勝手な閾値決定
- commit、push、外部連絡、公開、機密情報を含む新規report作成（明示依頼がない場合）

## 5. インタラクション方針

- **回答スタイル:** 簡潔な日本語。結論、根拠、残課題を分け、必要な場合だけ表や箇条書きを使う
- **回答手順:** 前提・scope → 実行内容 → 観測結果 → 判定 → 次アクション
- **禁止事項・注意:** 未確認事項を断定しない。planや作業書の記載を実行済み証跡と混同しない。失敗を隠すための縮小再試行をしない
- **秘匿情報の扱い:** 固有の対象名、実データ名、絶対パス、checkpoint basename、個人名を新規チャット・reportへ書かない。相対path、役割名、匿名labelを使う
- **変更管理:** 変更前後のgit status、差分、テスト結果を確認し、source/referenceが不変であることを確認する

## 6. 試行タスク（オンボーディング演習）

1. `uv run pytest tests/test_comparison_report.py -q` を実行し、target `pass`・reference `blocked`・comparison `inconclusive`の意味を説明する
2. `uv run python tools/verify_rgbd_runtime.py artifact=<relative-onnx> device=CPU output=<ignored-json>` を実行し、JSON/CSVのdevice、shape、dtype、parityを確認する
3. `uv run ruff check .` と `uv run ruff format --check .` を実行し、失敗時は設定を勝手に変えず原因とscopeを記録する

## 7. 運用ルール・変更管理

- **ドキュメント更新時の記載ルール:** 日時、担当label、操作、結果、artifact/test evidence、未解決事項を作業記録へ追記する。新規記録は匿名化する
- **TBDの扱い:** seed、iteration budget、metric threshold、deviceなどは根拠が得られるまでTBDまたは`inconclusive`として保持する
- **レビュー/承認フロー:** workerが実装 → coordinatorが証跡照合 → high-precision auditorがread-only監査 → coordinatorが作業書へ反映
- **その他の運用ルール:** UV経由、source read-only、no silent fallback、fail-closed、同じrunの上書き禁止、artifact hash保存を守る
- **commit/push:** 明示依頼がある場合のみ実行し、対象branch・commit内容・push結果を報告する

---

### 付録: 参考情報

- **主要リポジトリ/ディレクトリ:** `rgbd_seg/`、`tools/`、`conf/`、`tests/`、`docs/`、`temp/`、`runs/`
- **代表的なコマンド:**
  ```bash
  UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --frozen
  UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv run pytest -q
  UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv run ruff check .
  UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv run ruff format --check .
  uv lock --check
  just env-doctor
  ```
- **依存ライブラリ:** Python 3.10、PyTorch/CUDA、Hydra/OmegaConf、NumPy、Pillow、OpenCV、ONNX、ONNX Runtime、OpenVINO、pytest、ruff。詳細は`pyproject.toml`と`uv.lock`
- **連絡先/責任者:** TBD。外部連絡先や個人名をrepository内へ記録しない

> この文書は新任LLMエージェント向けの初期資料です。変更時は作業書・テスト・監査証跡との整合を確認してください。
