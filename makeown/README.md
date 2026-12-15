# Physical AI Quadruped

## プロジェクト概要

フィジカルAI講座の最終課題に向けて、GenesisとPyTorchを用いた四足歩行ロボットの強化学習に取り組んだ。

Unitree Go2をシミュレーション上で動作させ、強化学習によって平地を歩行するための制御方策を学習させた。

物理シミュレーションにはGenesisを使用し、強化学習環境、Actor-Criticネットワーク、PPOによる学習処理を独自に実装した。

## 主な実装内容

- Genesisによる四足歩行ロボットの物理シミュレーション
- PD制御による12関節の制御
- GPUを利用した並列シミュレーション
- 強化学習環境の構築
- 観測、行動、報酬、終了条件、リセット処理の実装
- Actor-Criticネットワークの実装
- Rollout Bufferによる経験データの保存
- GAEによるAdvantageの計算
- PPOによる方策の学習
- 学習ログと学習済みモデルの保存
- 学習済みモデルによる歩行の評価と動画の記録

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
| OS | Windows / WSL2 |
| Linux | Ubuntu 24.04.5 LTS |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu130 |
| CUDA Runtime (PyTorch) | 13.0 |
| Genesis | 1.5.0 |
| Quadrants | 1.4.0 |
| NumPy | 2.5.5 |

## ディレクトリ構成

```text
physical-ai-quadruped/
├── algorithms/
│   ├── ppo.py
│   └── rollout_buffer.py
├── checkpoints/
├── envs/
│   └── quadruped_env.py
├── logs/
├── models/
│   └── actor_critic.py
├── test/
├── videos/
├── .gitignore
├── play.py
├── train.py
├── requirements.txt
└── README.md
```

| ファイル・フォルダ | 内容 |
| --- | --- |
| algorithms/ | PPOおよびRollout Buffer |
| checkpoints/ | 学習済みモデル |
| envs/ | 四足歩行ロボットの強化学習環境 |
| logs/ | 学習結果を記録したCSVファイル |
| models/ | Actor-Criticネットワーク |
| test/ | 開発過程で使用した動作確認・検証コード |
| videos/ | 学習済みモデルによる歩行動画 |
| train.py | 強化学習の実行 |
| play.py | 学習済みモデルによる歩行・評価・録画 |
| requirements.txt | 依存ライブラリの一覧 |

## 強化学習環境

Unitree Go2を対象として、平地での歩行を学習する環境を構築した。

### 基本構成

| 項目 | 設定 |
| --- | --- |
| ロボット | Unitree Go2 |
| 地形 | 平地 |
| 観測次元 | 48 |
| 行動次元 | 12 |
| 制御方式 | PD制御 |
| 学習アルゴリズム | PPO |
| ニューラルネットワーク | Actor-Critic |

観測情報にはロボットの速度、姿勢、関節角度、関節速度、目標速度、直前の行動などを使用する。

Actorが出力した行動を目標関節角度に変換し、PD制御によって各関節を動作させる。

報酬には目標速度への追従、姿勢の安定性、胴体の高さ、行動の変化量などを使用する。

## 環境構築

以下はWSL2上のUbuntuでの環境構築手順である。

NVIDIA GPUおよびCUDAに対応した実行環境を前提とする。

### 1. 必要なシステムパッケージのインストール

```bash
sudo apt update
sudo apt install python3-venv build-essential mesa-utils
```

### 2. Python仮想環境の作成

プロジェクトのルートディレクトリで以下を実行する。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. PyTorchのインストール

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
```

### 4. 依存ライブラリのインストール

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

### 5. WSL2の環境変数の設定

必要に応じて、以下を `~/.bashrc` に追加する。

```bash
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
```

設定を反映する。

```bash
source ~/.bashrc
```

### 6. GPUの動作確認

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

`True` が表示されれば、PyTorchからGPUを利用できる。

OpenGLの動作環境は以下で確認できる。

```bash
glxinfo -B
```

## 実行方法

プロジェクトのルートディレクトリで仮想環境を有効化する。

```bash
source .venv/bin/activate
```

### 強化学習の実行

```bash
python train.py
```

現在の `train.py` における主な学習設定は以下の通りである。

| 項目 | 設定値 |
| --- | ---: |
| 並列環境数 | 4096 |
| Rollout Steps | 24 |
| 学習Iteration数 | 1000 |
| Mini-batches | 4 |
| Epochs | 5 |
| 割引率（Gamma） | 0.99 |
| GAE Lambda | 0.95 |
| Checkpoint保存間隔 | 50 Iterations |

学習結果は `logs/` にCSV形式で保存される。

学習済みモデルは `checkpoints/` に保存される。

並列環境数などの学習設定は `train.py` 内で変更できる。GPUのメモリ容量に応じて調整すること。

### 学習済みモデルによる歩行

```bash
python play.py
```

現在の `play.py` では、3回目の学習で保存されたCheckpoint 950を読み込むように設定している。

別の学習済みモデルを使用する場合は、`play.py` 内の `checkpoint_path` を変更する。

また、`record_video` を `True` に設定することで歩行動画を記録できる。

生成した動画は `videos/` に保存される。

## 学習結果

複数回の学習を行い、報酬や関節制御、行動生成方法などの調整を行った。

本リポジトリでは、比較的良好な歩行が確認できた3回目の学習結果を中心に保存している。

対応する学習ログ：

[training_20261214_194924_373653.csv](logs/training_20261214_194924_373653.csv)

### 歩行動画

学習の進行に伴う動作の変化を確認するため、以下の3つのCheckpointの歩行動画を保存している。

| Checkpoint | 動画 |
| --- | --- |
| 200 | [歩行動画](videos/training_20261214_194924_373653/checkpoint_000200_mean_action.mp4) |
| 400 | [歩行動画](videos/training_20261214_194924_373653/checkpoint_000400_mean_action.mp4) |
| 950 | [歩行動画](videos/training_20261214_194924_373653/checkpoint_000950_mean_action_20261215_194322_187362.mp4) |

Checkpoint 950を独自実装における代表的な歩行結果として採用した。

## 現状と今後の課題

独自に構築した強化学習環境とPPOを用いて、四足歩行ロボットを前進させることができた。

一方で、歩容の自然さや動作の安定性には改善の余地があり、十分に安定した四足歩行の実現には至らなかった。

今後の主な課題は以下の通りである。

- 報酬設計の改善
- 関節制御とPDゲインの調整
- 行動生成方法の改善
- 歩容の自然さと安定性の向上
- 異なる地形への対応

最終課題では、独自実装で得られた知見を踏まえ、Genesisの公式実装をベースとした別プロジェクトでも歩行学習を行い、異なる地形での歩行結果を比較した。