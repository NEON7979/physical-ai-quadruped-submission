# Physical AI Quadruped - Genesis

## プロジェクト概要

フィジカルAI講座の最終課題に向けて、Genesis Worldの公式サンプルをベースとした四足歩行ロボットの強化学習に取り組んだ。

Unitree Go2を対象として、平地、坂道、凹凸地形の3種類の環境で歩行を学習させた。

それぞれの地形で学習したモデルを異なる地形でも動作させ、学習環境の違いが歩行性能に与える影響を比較した。

## 使用した公式コード

Genesis Worldの公式歩行学習サンプルをベースとしている。

- [Genesis World公式リポジトリ](https://github.com/Genesis-Embodied-AI/genesis-world)
- [公式歩行学習ガイド](https://genesis-world.readthedocs.io/en/latest/user_guide/policy_training/examples/locomotion.html)
- バージョン：v1.5.0
- コミット：`4a8ee4bbf8b19020ec4073fa01769d3d02f7d9ac`
- ライセンス：Apache License 2.0

公式コードのライセンスは [upstream/LICENSE](upstream/LICENSE) に記載している。

PPO、Actor-Criticネットワーク、基本的な報酬設計、PD制御などは公式実装を利用した。

## 主な実装・変更内容

公式コードをベースとして、以下の機能を追加・変更した。

- 平地、坂道、凹凸地形の生成
- 地形に応じたロボットの初期位置とリセット処理
- 地面の高さを考慮した報酬計算
- 坂道の傾斜を考慮した姿勢の終了判定
- 地形の端に到達した場合のリセット処理
- 学習時と評価時の地形指定
- 学習済みモデルによる歩行評価
- 速度、移動距離、姿勢、転倒判定などの記録
- ロボットを追尾するカメラによる歩行動画の生成
- 異なる学習地形と評価地形の組み合わせによる比較

公式コードからの変更内容は、以下のパッチファイルにも保存している。

- `go2-recording.patch`
- `go2-terrain.patch`

## 開発環境

### ハードウェア

| 項目 | 使用環境 |
| --- | --- |
| CPU | AMD Ryzen 7 9800X3D |
| GPU | NVIDIA GeForce RTX 5070 Ti |
| VRAM | 16GB |
| RAM | 32GB |

### ソフトウェア

| 項目 | バージョン・環境 |
| --- | --- |
| OS | Windows 11 / WSL2 |
| Linux | Ubuntu 24.04 LTS |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu130 |
| CUDA Runtime (PyTorch) | 13.0 |
| Genesis World | 1.5.0 |
| Quadrants | 1.4.0 |
| RSL RL | 5.5.2 |
| TensorBoard | 2.22.0 |

## ディレクトリ構成

```text
physical-ai-quadruped-genesis/
├── logs/
├── upstream/
│   ├── examples/
│   │   └── locomotion/
│   │       ├── go2_env.py
│   │       ├── go2_eval.py
│   │       ├── go2_terrain.py
│   │       └── go2_train.py
│   ├── LICENSE
│   └── README.md
├── .gitignore
├── check_terrain.py
├── evaluate.py
├── go2-recording.patch
├── go2-terrain.patch
├── requirements-lock.txt
└── README.md
```

| ファイル・フォルダ | 内容 |
| --- | --- |
| logs/ | 学習済みモデル、学習ログ、評価データ、歩行動画 |
| upstream/ | Genesis公式サンプルをベースとしたコード |
| go2_env.py | 四足歩行ロボットの強化学習環境 |
| go2_terrain.py | 地形の生成と設定 |
| go2_train.py | PPOによる強化学習 |
| go2_eval.py | 公式の歩行評価コード |
| check_terrain.py | 地形やリセット処理の動作確認 |
| evaluate.py | 学習済みモデルの評価と動画生成 |
| go2-recording.patch | 録画機能に関する変更差分 |
| go2-terrain.patch | 地形対応と録画機能に関する変更差分 |
| requirements-lock.txt | 依存ライブラリのバージョン情報 |

## 強化学習環境

### 基本構成

| 項目 | 設定 |
| --- | --- |
| ロボット | Unitree Go2 |
| 観測次元 | 45 |
| 行動次元 | 12 |
| 制御方式 | PD制御 |
| 学習アルゴリズム | PPO |
| ニューラルネットワーク | Actor-Critic |
| 制御周期 | 0.02秒 |
| エピソード長 | 20秒 |
| 目標前進速度 | 0.5 m/s |
| 目標横方向速度 | 0 m/s |
| 目標旋回速度 | 0 rad/s |

### 地形の設定

| 地形 | 設定 |
| --- | --- |
| 平地（flat） | 水平な平面 |
| 坂道（slope） | 傾斜角5°の上り坂 |
| 凹凸（rough） | 最大絶対高さ2cmの凹凸地形 |

坂道と凹凸地形にはGenesisのTerrain機能を使用した。

凹凸地形は、波長、方向、位相の異なる複数の正弦波を重ね合わせることで生成した。

地形による高さの違いを考慮して初期位置や報酬計算を調整し、それぞれの地形で学習と評価ができるようにした。

## 環境構築

以下はWSL2上のUbuntuでの環境構築手順である。

NVIDIA GPUに対応したWSL2環境と、Pythonおよびuvが利用できることを前提とする。

本リポジトリには変更済みの公式サンプルが含まれているため、Genesis公式リポジトリの再取得やパッチの再適用は不要である。

### 1. GPUの確認

```bash
nvidia-smi
```

### 2. Python仮想環境の作成

プロジェクトのルートディレクトリで以下を実行する。

```bash
uv venv --python /usr/bin/python3 --cache-dir .uv-cache
source .venv/bin/activate
```

### 3. PyTorchのインストール

```bash
uv pip install --cache-dir .uv-cache \
  --index-url https://download.pytorch.org/whl/cu130 \
  'torch==2.11.0+cu130'
```

### 4. 依存ライブラリのインストール

```bash
uv pip install --cache-dir .uv-cache -r requirements-lock.txt
uv pip check
```

### 5. 環境変数の設定

WSL2上でGPUを使用するため、以下の環境変数を設定する。

```bash
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$PWD/.cache"
export PYOPENGL_PLATFORM=pyglet
```

### 6. GPUの動作確認

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

`True` が表示されれば、PyTorchからGPUを利用できる。

## 実行方法

以下のコマンドはプロジェクトのルートディレクトリで実行する。

事前に仮想環境を有効化し、環境変数を設定しておく。

### 地形の動作確認

```bash
python check_terrain.py --terrain flat
python check_terrain.py --terrain slope
python check_terrain.py --terrain rough
```

### 短時間の学習テスト

```bash
python upstream/examples/locomotion/go2_train.py \
  -e go2-smoke-test \
  -b 32 \
  --max-iterations 2 \
  --terrain flat
```

### 平地での学習

```bash
python upstream/examples/locomotion/go2_train.py \
  -e go2-flat-new \
  -b 4096 \
  --max-iterations 101 \
  --seed 1 \
  --terrain flat
```

### 坂道での学習

```bash
python upstream/examples/locomotion/go2_train.py \
  -e go2-slope-new \
  -b 4096 \
  --max-iterations 101 \
  --seed 1 \
  --terrain slope \
  --slope-deg 5 \
  --terrain-seed 1
```

### 凹凸地形での学習

```bash
python upstream/examples/locomotion/go2_train.py \
  -e go2-rough-new \
  -b 4096 \
  --max-iterations 101 \
  --seed 1 \
  --terrain rough \
  --rough-amplitude 0.02 \
  --terrain-seed 1
```

学習済みモデル、設定ファイル、TensorBoardのログは `logs/` に保存される。

既存の実験結果を上書きしないように、学習を実行する際は新しい実験名を指定する。

並列環境数はGPUのメモリ容量に応じて調整できる。

### 学習済みモデルによる歩行評価

以下は保存済みの平地モデルを用いて、20秒間の歩行を評価する例である。

```bash
python evaluate.py logs/go2-flat \
  --ckpt 100 \
  --terrain flat \
  --seconds 20 \
  --forward-speed 0.5 \
  --seed 1 \
  --video \
  --output logs/go2-flat-eval-new
```

`--terrain` を変更することで、学習時とは異なる地形で評価できる。

坂道の評価例：

```bash
python evaluate.py logs/go2-flat \
  --ckpt 100 \
  --terrain slope \
  --slope-deg 5 \
  --terrain-seed 1 \
  --seconds 20 \
  --forward-speed 0.5 \
  --seed 1 \
  --video \
  --output logs/go2-slope-eval-new
```

評価結果として以下のファイルが生成される。

| ファイル | 内容 |
| --- | --- |
| metrics.json | 平均速度、速度誤差、移動距離、転倒判定などの集計 |
| telemetry.csv | 各ステップにおける位置、速度、姿勢などの記録 |
| walk.mp4 | 歩行動画（録画を有効にした場合） |

学習済みモデルと設定ファイルは、信頼できるものを使用すること。

### 学習曲線の確認

```bash
tensorboard --logdir logs
```

提出用フォルダでは既存のTensorBoardイベントファイルを除外している。再学習すると新しいイベントファイルが生成される。

## 学習結果

### 平地での歩行学習

最初にGenesis公式サンプルを用いて平地での歩行学習を行った。

4096個の並列環境を使用し、101回の学習Iterationを実行した。

平均エピソード報酬は学習開始時の-0.17から、学習終了時には15.79まで上昇した。

学習済みモデルを用いた歩行評価の結果を以下に示す。

| 評価項目 | 20秒間 | 60秒間 |
| --- | ---: | ---: |
| 目標前進速度 (m/s) | 0.500 | 0.500 |
| 平均前進速度 (m/s) | 0.519 | 0.518 |
| 世界X方向の累積移動距離 (m) | 10.32 | 30.95 |
| 転倒判定回数 | 0 | 0 |
| タイムアウト回数 | 0 | 2 |

60秒間の評価における2回のタイムアウトは、エピソード長の上限に達したことによるリセットであり、転倒によるものではない。

- [歩行動画](logs/go2-flat-eval/walk.mp4)
- [20秒間の評価結果](logs/go2-flat-eval/metrics.json)
- [60秒間の評価結果](logs/go2-flat-eval-60s/metrics.json)

### 平地モデルの地形別評価

平地で学習したモデルを、追加学習を行わずに3種類の地形で評価した。

評価時間は各20秒、目標前進速度は0.5 m/sとした。

| 評価項目 | 平地 | 坂道 | 凹凸 |
| --- | ---: | ---: | ---: |
| 平均前進速度 (m/s) | 0.519 | 0.223 | 0.516 |
| 前進速度MAE (m/s) | 0.041 | 0.277 | 0.051 |
| 世界X方向の累積移動距離 (m) | 10.322 | 4.425 | 10.301 |
| 転倒判定回数 | 0 | 0 | 0 |

平地と凹凸地形では目標速度に近い歩行が確認できた。

一方、坂道では転倒せずに前進できたものの、平均前進速度が大きく低下した。

この結果を踏まえ、坂道と凹凸地形でもそれぞれ強化学習を行い、学習地形による歩行性能の違いを比較した。

## 地形別モデルの比較

平地、坂道、凹凸地形でそれぞれ学習したモデルを用意し、各モデルを3種類の地形で評価した。

合計9条件の比較を行った。

### 評価条件

| 項目 | 設定 |
| --- | --- |
| 学習地形 | 平地・坂道・凹凸 |
| 評価地形 | 平地・坂道・凹凸 |
| 評価時間 | 各20秒 |
| 評価ステップ数 | 1000 |
| 目標前進速度 | 0.5 m/s |
| 坂道の傾斜角 | 5° |
| 凹凸の最大絶対高さ | 0.02 m |
| 評価シード | 1 |
| 地形シード | 1 |

### 平均前進速度

機体座標系のX方向の平均速度を比較した。

目標速度は0.500 m/sである。

単位：m/s

| 学習地形 / 評価地形 | 平地 | 坂道 | 凹凸 |
| --- | ---: | ---: | ---: |
| 平地モデル | 0.549 | 0.152 | 0.545 |
| 坂道モデル | 0.906 | 0.592 | 0.867 |
| 凹凸モデル | 0.560 | 0.388 | 0.563 |

### 前進速度の平均絶対誤差（MAE）

目標速度と実際の前進速度との差の絶対値を平均した値である。

値が小さいほど、目標速度への追従性能が高いことを示す。

単位：m/s

| 学習地形 / 評価地形 | 平地 | 坂道 | 凹凸 |
| --- | ---: | ---: | ---: |
| 平地モデル | **0.063** | 0.348 | **0.066** |
| 坂道モデル | 0.416 | **0.110** | 0.385 |
| 凹凸モデル | 0.073 | 0.112 | 0.076 |

太字は各評価地形において最もMAEが小さかった結果を示す。

### 転倒判定回数

| 学習地形 / 評価地形 | 平地 | 坂道 | 凹凸 |
| --- | ---: | ---: | ---: |
| 平地モデル | 0 | 0 | 0 |
| 坂道モデル | 0 | 0 | 0 |
| 凹凸モデル | 0 | 0 | 0 |

すべての条件で、20秒間の評価中に姿勢しきい値による転倒判定は発生しなかった。

### 比較結果のまとめ

平地モデルは、平地と凹凸地形では目標速度に近い歩行ができたが、坂道では前進速度が大きく低下した。

坂道モデルは、坂道での速度追従性能が改善した。一方、平地や凹凸地形では目標速度を大きく超える結果となった。

凹凸モデルは、平地と凹凸地形で目標速度に近い歩行ができ、坂道でも平地モデルより高い前進速度を示した。

今回の評価条件では、凹凸モデルが3種類の地形に対して比較的バランスの取れた歩行性能を示した。

ただし、評価は限られた地形条件とシードで行ったものであり、すべての環境に対して同様の性能を示すとは限らない。

## 歩行動画

地形別モデルの比較実験における9種類の歩行動画を保存している。

| 学習地形 / 評価地形 | 平地 | 坂道 | 凹凸 |
| --- | --- | --- | --- |
| 平地モデル | [動画](logs/comparison-20261214-232226/flat-model-on-flat/walk.mp4) | [動画](logs/comparison-20261214-232226/flat-model-on-slope/walk.mp4) | [動画](logs/comparison-20261214-232226/flat-model-on-rough/walk.mp4) |
| 坂道モデル | [動画](logs/comparison-20261214-232226/slope-model-on-flat/walk.mp4) | [動画](logs/comparison-20261214-232226/slope-model-on-slope/walk.mp4) | [動画](logs/comparison-20261214-232226/slope-model-on-rough/walk.mp4) |
| 凹凸モデル | [動画](logs/comparison-20261214-232226/rough-model-on-flat/walk.mp4) | [動画](logs/comparison-20261214-232226/rough-model-on-slope/walk.mp4) | [動画](logs/comparison-20261214-232226/rough-model-on-rough/walk.mp4) |

各条件の評価データは以下のディレクトリに保存している。

[地形別モデルの比較実験データ](logs/comparison-20261214-232226/)

## 現状と今後の課題

Genesis公式実装をベースとして、平地、坂道、凹凸地形での歩行学習と評価を行うことができた。

また、学習地形の違いによって、異なる地形での速度追従性能に差が生じることを確認した。

今後の課題として、以下の内容が挙げられる。

- 異なる傾斜角や凹凸の大きさでの評価
- 複数のランダムシードを用いた学習と評価
- 長時間歩行における安定性の検証
- 未学習の地形に対する適応性能の向上
- 複数の地形を組み合わせた強化学習
- カリキュラム学習による段階的な難易度の変更

今回の開発と評価はシミュレーション上で行ったものであり、実機での動作は検証していない。