# Physical AI - Quadruped Locomotion

## プロジェクト概要

フィジカルAI講座の最終課題として、物理シミュレータGenesisを用いた四足歩行ロボットの強化学習に取り組んだ。

対象ロボットはUnitree Go2とし、強化学習環境やPPOの自作実装から始め、Genesisの公式コードを活用した地形別の歩行学習と比較を行った。

本リポジトリには、開発したコード、学習済みモデル、学習ログ、評価データ、歩行動画をまとめている。

## プロジェクト構成

| プロジェクト | 内容 |
| --- | --- |
| [makeown](makeown/) | 強化学習環境とPPOの自作実装 |
| [official](official/) | Genesis公式コードをベースとした地形別の歩行学習・比較 |

## 1. 自作実装（makeown）

四足歩行ロボットの強化学習の仕組みを理解するため、GenesisとPyTorchを使用して強化学習環境とPPOを実装した。

### 主な実装内容

- 四足歩行ロボットのシミュレーション環境
- PD制御による関節制御
- 並列シミュレーション
- 観測・行動・報酬・終了条件・リセット処理
- Actor-Criticネットワーク
- PPOによる強化学習
- 学習済みモデルによる歩行と動画生成

### 成果

強化学習によって四足歩行ロボットを前進させることができた。

一方で、歩行時の姿勢や脚の動きには改善の余地があり、安定した自然な歩行の実現が課題として残った。

- [詳細・実行方法](makeown/README.md)
- [歩行動画](makeown/videos/)
- [学習ログ](makeown/logs/)
- [学習済みモデル](makeown/checkpoints/)

## 2. 公式コードベース（official）

Genesisの公式歩行学習サンプルをベースとして、異なる地形での歩行学習と評価を行った。

### 主な実装・変更内容

- 平地・坂道・凹凸地形の生成
- 地形に応じた強化学習環境の調整
- 学習地形と評価地形の指定
- 歩行性能の評価と記録
- 歩行動画の生成

### 成果

平地、坂道、凹凸地形でそれぞれ歩行モデルを学習させ、3種類のモデルを3種類の地形で評価した。

合計9条件の比較を通して、学習地形の違いが歩行性能や目標速度への追従性能に与える影響を確認した。

- [詳細・実行方法・比較結果](official/README.md)
- [学習ログ・評価データ・歩行動画](official/logs/)
- [公式コードをベースとした実装](official/upstream/)

## 開発環境

| 項目 | 使用環境 |
| --- | --- |
| CPU | AMD Ryzen 7 9800X3D |
| GPU | NVIDIA GeForce RTX 5070 Ti |
| VRAM | 16GB |
| RAM | 32GB |
| OS | Windows 11 / WSL2 |
| Linux | Ubuntu 24.04 LTS |
| Python | 3.12.3 |
| 物理シミュレータ | Genesis World |
| 深層学習フレームワーク | PyTorch |
| 強化学習アルゴリズム | PPO |

## ディレクトリ構成

```text
physical-ai-quadruped/
├── README.md
├── .gitignore
├── makeown/
│   ├── algorithms/
│   ├── checkpoints/
│   ├── envs/
│   ├── logs/
│   ├── models/
│   ├── test/
│   ├── videos/
│   ├── README.md
│   ├── requirements.txt
│   ├── train.py
│   └── play.py
└── official/
    ├── logs/
    ├── upstream/
    ├── README.md
    ├── requirements-lock.txt
    ├── check_terrain.py
    └── evaluate.py
```

主要なファイルとフォルダのみを記載している。

## 実行方法

自作実装と公式コードベースでは、それぞれ独立したPython環境を使用する。

環境構築や学習・評価の実行方法については、各プロジェクトのREADMEを参照すること。

- [自作実装のREADME](makeown/README.md)
- [公式コードベースのREADME](official/README.md)

## 今回の取り組みを通して

強化学習環境やPPOを自作することで、ロボットの状態取得、関節制御、報酬設計、行動の決定、ニューラルネットワークの更新など、歩行学習を構成する仕組みについて学んだ。

また、公式コードを活用した地形別の学習と評価を通して、学習環境の違いによってロボットの歩行性能が変化することを確認した。

今後は、自作実装における歩行の安定性の向上や、より多様な地形に対応できる強化学習に取り組みたい。

なお、今回の開発・学習・評価はすべてシミュレーション上で行っており、実機での動作は検証していない。

## 公式コード・ライセンス

officialプロジェクトでは、Genesis Worldの公式歩行学習サンプルを利用している。

- [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world)
- [Apache License 2.0](official/upstream/LICENSE)

公式コードの取得元や変更内容の詳細は、[official/README.md](official/README.md) に記載している。