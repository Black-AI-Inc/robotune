# robotune: AI エージェントのためのロボットアーム制御パラメータチューニング

[English](README.md) | 日本語 | [简体中文](README.zh-CN.md)

<p align="center">
  <a href="docs/img/robotune-promo.mp4">
    <img src="docs/img/robotune-promo.gif" width="320" alt="RoboTune デモ：AI エージェントによる実機ロボットアームのチューニング（追従誤差 73% 低減）" />
  </a>
  <br />
  <sub>実機チューニングデモ：8 の字軌道の追従誤差を 7.08 mm から 1.92 mm へ 73% 低減 · <a href="docs/img/robotune-promo.mp4">高画質 MP4 を再生</a></sub>
</p>

![robotune — AI エージェントによるロボットアーム制御パラメータチューニング](docs/img/overview.png)

`robotune` は、AI エージェント（Claude や Cursor などの MCP クライアント）、スクリプト、あるいはエンジニア自身が、ロボットアームの制御パラメータ（関節ゲイン、フィードフォワード、摩擦補償、保持積分器、ダイレクトティーチ時のダンピング）を調整するためのツールセットです。

- **エージェントが読みやすい診断データ：** 実験ごとに制御ループの全周期データを記録し、生の大容量 CSV ではなく物理特徴量（追従誤差、オーバーシュート、整定時間、振動、定常偏差、チャタリング、モデル誤差）に要約して渡します。各指標には調整すべきパラメータの具体的なヒントが添えられ、他ツールの CSV / TSV ログも同様に取り込んで解析できます。
- **バージョン管理と自動ロールバック：** すべての変更はメモと実測コスト付きのリビジョンとして保存されます。1 回の呼び出しでいつでもロールバックでき、実験中にフォールトが発生した場合は直前の正常なパラメータへ自動で戻ります。
- **組み込みの最適化探索：** ベイズ最適化、Nelder–Mead 法、座標探索、ランダム探索に加え、オプションで Optuna も利用できます。バックグラウンドでの自動探索はもちろん、エージェントが 1 試行ずつ結果を見ながら進めるステップ実行にも対応しています。

操作は MCP サーバ（`robotune-mcp`）、`robotune` CLI、Python API のいずれからでも行えます。MCP サーバにはアームの移動、グリッパ制御、ダイレクトティーチ用のツールも含まれています。

![J2 のパラメータ探索結果：ステップ応答・追従誤差の前後比較と最良コスト推移](docs/img/tuning_search.png)

<sub>実機における J2 の kp・kd・保持積分器を対象としたベイズ最適化（16 試行）の結果。</sub>

チューニング層の下位には、**関節モジュール構成のアーム**（制御周期ごとにインピーダンス指令 `τ = kp·(q* − q) + kd·(q̇* − q̇) + τff`、いわゆる MIT モードを受け付けるモータ）向けに設計されたリアルタイム C++ 制御ループ（ロボットやバスに応じて 20〜1000 Hz で設定可能）を備えています。RNEA 動力学、ジャーク制限付き軌道生成、逆運動学（IK）、ダイレクトティーチ、物理シミュレータ、デバッガ GUI を同梱しており、標準プロファイルは **Unitree R1-7A（7 自由度＋DEX1-1 グリッパ）** です。対応機種はコードを書かずに YAML プロファイルで追加できます。

| 3D リアルタイム操作と波形モニタ | パラメータ調整タブとリビジョン履歴（ライトテーマ） |
|---|---|
| ![](docs/img/debugger_01_joints_movej.jpg) | ![](docs/img/debugger_06_params_light.jpg) |

<sub>同梱の Qt 3D デバッガ GUI（[その他の画面と使い方](#デバッガ-gui)）。</sub>

---

## 目次

- [クイックスタート](#クイックスタート)
- [チューニングの仕組み](#チューニングの仕組み)
- [MCP サーバ](#mcp-サーバ)
- [Python とコマンドライン](#python-とコマンドライン)
- [チューニング可能なパラメータ](#チューニング可能なパラメータ)
- [対応ロボット](#対応ロボット)
- [インストール](#インストール)
- [Unitree R1-7A + DEX1-1 の使い方](#unitree-r1-7a--dex1-1-の使い方)
- [ロボットの追加](#ロボットの追加)
- [設定](#設定)
- [API リファレンス](#api-リファレンス)
- [安全設計](#安全設計)
- [デバッガ GUI](#デバッガ-gui)
- [コントリビューション](#コントリビューション)
- [ライセンス](#ライセンス)

---

## クイックスタート

以下の手順はすべて内蔵シミュレータ上で完結するため、実機なしで今すぐ試せます。3 ステップでコーディングエージェントからロボットアームを操作・チューニングできます。

### 1. `robotune` と MCP サーバのインストール

```bash
sudo apt install -y build-essential cmake libeigen3-dev libyaml-cpp-dev
git clone https://github.com/Black-AI-Inc/robotune.git
cd robotune
pip install ".[mcp]"          # C++ コアをビルドし robotune-mcp を導入（Python 3.10 以上）
which robotune-mcp            # venv / conda 環境の場合はこのフルパスを控えておきます
```

### 2. お使いのコーディングエージェントに登録

- **Claude Code の場合：**
  ```bash
  claude mcp add robotune -- "$(which robotune-mcp)" --sim-realistic
  ```
- **Codex CLI の場合：**
  ```bash
  codex mcp add robotune -- "$(which robotune-mcp)" --sim-realistic
  ```
- **Cursor / Windsurf / VS Code / Claude Desktop / Antigravity の場合**（`mcpServers` JSON に追記します。venv 環境を使う場合は `command` に `which robotune-mcp` のフルパスを指定してください）：
  ```json
  {
    "mcpServers": {
      "robotune": {
        "command": "robotune-mcp",
        "args": ["--sim-realistic"]
      }
    }
  }
  ```

`--sim-realistic` は、実機と制御モデルの間に生じるギャップ（4 ms の通信遅延、モデル値の 1.6 倍の摩擦、未知の 0.4 kg 負荷）をあえて加えたモードです。エージェントが追従誤差の原因を特定し、チューニングで改善していく手応えをシミュレータ上でそのまま試せます。

### 3. チャットからエージェントに頼む

接続できたら、普段どおり日本語や英語でエージェントに話しかけるだけです。

> *J2 の 15° ステップ応答を計測して、オーバーシュートやチャタリングの原因を診断したうえで、kp・kd・保持積分器を最適化して前後比較をプロットして。*

エージェントは会話の意図に合わせて必要な MCP ツールを順番に呼び出します。

1. `get_state` / `list_params`：現在の状態、単位（deg / m）、各パラメータの現在値と許可範囲を確認
2. `run_experiment {"kind": "step", "joints": [2], "amplitude_deg": 15}`：全周期ログを取り、物理特徴量と診断コメントを取得
3. `set_params` / `tune_start` / `tune_status`：`control.kp[2]`・`control.kd[2]`・`control.ki` を調整または自動探索（異常時は直前の良好な値へ自動ロールバック）
4. `compare_sessions` / `plot_session`：改善前後の数値比較とグラフ（PNG）をチャット上に出力

**実機へ切り替えるとき**も設定ファイルを書き換える必要はありません。起動時に `--hardware` を付けてもよいですし、そのままチャットで *「`can0` につながる OpenArm 実機（`openarm_v1`）に接続して有効化し、J2 をチューニングして」* と伝えるだけで、エージェントが `connect(hardware=True, robot="openarm_v1", port="can0")` と `enable_arm` を呼び出して切り替えます。

エージェントを介さず、CLI から同じベイズ探索を実行することもできます：

```bash
robotune tune --sim-realistic --joints 2 --amplitude 15 --speed 1 \
              --param control.kp:2:100:400 --param control.kd:2:0.3:4 --param control.ki:0:6 --budget 16
robotune history --limit 5           # リビジョン、メモ、コスト、タグの一覧
robotune export <revision>           # パラメータを設定ファイルとして書き出し
```

---

## チューニングの仕組み

**実験（Experiment）** は再現性のあるテスト動作です。同じ条件を指定すれば毎回同じ軌道を生成するため、パラメータ変更前後の比較を正確に行えます。

| 種類 | 動作内容 | 主な用途 |
|---|---|---|
| `step` | 指定した各関節を `amplitude_deg` 動かして戻す | ゲイン調整：オーバーシュート、整定時間、剛性 |
| `sine` | 指定関節で正弦波スイープを行う | 帯域評価：`freq_hz` におけるゲインと位相遅れ |
| `hold` | `hold_s` 秒間その場で静止する | 定常偏差、チャタリング、静止時のモデル誤差 |
| `path` | 指定したウェイポイントを順に辿って戻る | 実運用に近い多軸軌道での評価 |

**特徴量**（関節ごとに算出）：追従誤差、立ち上がり時間、オーバーシュート／アンダーシュート、整定時間、振動回数とリンギング周波数、推定減衰比、定常偏差、チャタリング、フィードフォワードとの差分を補うフィードバックトルク、総トルク使用量、正負方向の非対称性、および正弦波実験でのゲイン／位相遅れ。さらに `diagnosis`（動作レジーム判定・各種フラグ）と `J2: overshoot 12.4% of the move, zeta~0.55: underdamped - raise control.kd[2] or lower control.kp[2]` のような具体的な診断コメントを返します。誤差は mrad（1 mrad ≈ 0.057°）、時間は ms、トルクは N·m です。

**目的関数**はこれらの特徴量を 1 つのコスト値に集約します。`tracking`（デフォルト）、`settling`（高速な点間位置決め重視）、`smooth`（チャタリングとトルク抑制重視）のほか、`{"settle_ms": 0.02, "overshoot_pct": 1}` のようなカスタム重みも指定できます。

**探索手法：**

| 手法 | 適した場面 |
|---|---|
| `bayes`（デフォルト） | パラメータ 1～6 個、1 回の試行コストが高い場合（実機など） |
| `nelder_mead` | 現在のパラメータ周辺での局所的な微調整 |
| `coordinate` | 1 パラメータずつ動かし、変化の因果関係を把握したい場合 |
| `random` | 探索範囲全体を大まかに把握したい場合 |
| `optuna` | Optuna の TPE サンプラ（`pip install optuna`） |

探索は必ず初期パラメータの測定から開始するため、開始前より悪い設定で終わることはありません。完了後は最良の結果が自動適用されます（開始時の値に戻す設定も可能）。

**ステップ実行：** エージェント主導で 1 試行ずつ確認しながら進めたい場合のフローです。

1. `search_suggest` に探索空間を渡して探索セッションを開始し、最初の候補を受け取る
2. `search_suggest(search_id, apply=true)` で次の候補を適用する
3. エージェントが `run_experiment` を実行して結果を評価し、`search_report(search_id, trial)` で報告する

エージェント側から `search_report(changes=...)` で独自の候補を差し込むこともできます。進行中の探索状態はサーバを再起動しても引き継がれます。

**リビジョン履歴：** すべての変更履歴はロボット別・環境別（シミュレーション／実機を分離）に `~/.local/share/robotune/tuning/<robot>/<sim|hardware>/` へ保存されます。各リビジョンにはメモ、全パラメータのスナップショット、その上で実施した全実験の結果が紐づき、ID・タグ・`head`・`head~N`・`best:<実験>` で参照可能です。ロールバックも新しいリビジョンとして追記されるため履歴は改変されません。`export` で書き出した YAML は `--config` でそのまま読み込めます。

**保護機能と異常時ロールバック：** エージェント・スクリプト・探索・GUI のどの経路から操作しても、制御系の基本保護が共通して働きます。

- **上下限ガード：** 各パラメータにはコントローラ側のハード制限があり、`tuning.gain_range` で探索範囲も設定できます（実機ではデフォルトでプロファイル値の 0.5〜2 倍、シミュレーションでは 0.1〜4 倍）。範囲外の値が指定された場合は許可範囲を添えてエラーを返すため、エージェントが次の呼び出しで即座に修正できます。
- **関節リミットチェック：** 実験や移動の開始前に、軌道全体が関節リミット内に収まるかを事前チェックします（実験のデフォルト上限は `max_amplitude_deg: 45`、`max_speed: 1.0` で、余計な速度制限や作業空間ボックスによる制限は設けません）。
- **フォールト時の自動復帰：** 実験中に異常が検知されると、そのリビジョンをフォールト記録したうえでベースラインの重力補償付きソフトホールドに移行し、直前の正常なパラメータへ自動ロールバックします（`auto_rollback: true`）。オペレータによる手動停止（`stop` / `cancel_motion`）がパラメータ不良として記録されることはありません。

---

## MCP サーバ

`robotune-mcp` はデフォルトでシミュレータモードで起動し、実行中のセッションのまま `connect` ツールを使ってシミュレータ・`--sim-realistic`・別ロボットプロファイル・実機をシームレスに切り替えられます。

**起動オプション：**

```bash
robotune-mcp                                                # シミュレータ、全ツールセット、stdio
robotune-mcp --sim-realistic                                # 遅延・摩擦増・未知負荷入りのシミュレータ
robotune-mcp --robot openarm_v1 --hardware --port can0      # 起動時から実機に接続
robotune-mcp --toolsets tuning,data                         # チューニングと解析ツールのみ（移動系を無効化）
robotune-mcp --read-only                                    # 状態参照・解析・履歴・停止のみ許可
robotune-mcp --transport streamable-http --http-port 8765   # 127.0.0.1 上で HTTP 公開
```

**仮想環境（venv / conda）にインストールした場合：** Cursor・Windsurf・VS Code・Claude Desktop などのデスクトップ／IDE 側クライアントはシェルの仮想環境を有効化せずにコマンドを実行するため、そのまま `robotune-mcp` と書くとコマンドが見つからないことがあります。`which robotune-mcp` のフルパスを指定するか、次のように仮想環境の `python` を直接指定してください。

```json
{
  "mcpServers": {
    "robotune": {
      "command": "/path/to/venv/bin/python",
      "args": ["-m", "robotune.agent.mcp_server", "--sim-realistic"]
    }
  }
}
```

リモート環境や共有セッションから接続する場合は `robotune-mcp --transport streamable-http --http-port 8765` を起動し、クライアントから `http://127.0.0.1:8765/mcp` に接続できます（HTTP トランスポートには認証がないため、信頼できるローカルネットワーク以外で `--allow-remote` を付けないでください）。

**ツールセット：** デフォルトでは 3 つのオプションツールセットがすべて有効です。`--toolsets` で絞ることができ、core ツールは常にロードされます。

| ツールセット | 含まれるツール |
|---|---|
| core | `get_robot_info`、`get_state`、`get_motor_diagnostics`、`list_robot_profiles`、`get_events`、`connect`、`stop`、`cancel_motion`、`enable_arm`、`recover`、`reset_faults`、`disable_arm` |
| `tuning` | `list_params`、`get_params`、`set_params`、`rollback`、`param_history`、`param_diff`、`tag_revision`、`export_params`、`run_experiment`、`tune_start`、`tune_status`、`tune_stop`、`list_searches`、`search_suggest`、`search_report` |
| `data` | `record_start`、`record_stop`、`import_log`、`list_sessions`、`analyze_session`、`get_signals`、`compare_sessions`、`plot_session`（診断パネル PNG）、`plot_compare`（前後比較 PNG） |
| `motion` | `move_joints`、`move_to_pose`、`move_relative`、`move_to_named_pose`、`play_recording`、`forward_kinematics`、`gripper_move` / `gripper_open` / `grasp`、`save_pose` / `delete_pose` / `list_poses`、`teach_start` / `teach_stop`、`list_recordings`、`sim_place_object` |

リソース（`robotune://robot/info`、`.../state`、`.../urdf`、`robotune://poses`、`robotune://tuning/params`、`.../history`）やプロンプト（`tune_joint`、`diagnose_tracking`、`pick_and_place`）も利用できます。実験・移動中の進捗は逐次通知され、リクエストをキャンセルすると即座に動作を停止または制動します。

実用性と応答性を損なわないよう、エージェント向けの速度制限・回数制限・作業空間ボックスによる弾き・確認ダイアログ・監査ログといった過度な制約は設けていません。一方で C++ 制御ループ側の関節リミットとフォールト時の重力補償ソフトホールドは常に有効です。実機を動かす際は非常停止スイッチや電源にすぐ手を伸ばせる環境で運用してください。

---

## Python とコマンドライン

```python
from robotune import Arm
from robotune.tuning import Tuner

arm = Arm(sim=True)
arm.ConnectPort(); arm.EnableArm()
tuner = Tuner(arm)

step = {"kind": "step", "joints": [2], "amplitude_deg": 10}
base = tuner.experiment(step)                            # 特徴量・診断所見・コスト
print(base["cost"], base["analysis"]["observations"])

tuner.set({"control.kd[2]": 1.8, "control.ki": 2.0}, note="less overshoot")
print(tuner.experiment(step)["cost"])
tuner.rollback("head~1")                                 # リビジョン ID やタグ指定も可

job = tuner.start_search([{"param": "control.kp", "joint": 2, "lo": 100, "hi": 400},
                          {"param": "control.kd", "joint": 2, "lo": 0.5, "hi": 3.0}],
                         experiment=step, objective="tracking", budget=20, method="bayes")
print(tuner.wait_search(job)["best"])
tuner.export("head", "j2-tuned")                         # ~/.local/share/robotune/tuning/<robot>/sim/exports/j2-tuned.yaml
```

CLI コマンド一覧（`--hardware` を付けない場合は内蔵シミュレータ上で動作します）：

```
robotune robots                              # 同梱プロファイルとドライバ一覧
robotune [--robot NAME] info                 # 設定・モデル・関節リミットを確認
robotune [--hardware] status                 # 読み取り専用：トルクゼロで角度・温度・エラーを表示
robotune [--hardware] demo                   # 簡単な動作デモを実行
robotune [--hardware] teach --out t.json     # ダイレクトティーチの軌道を記録
robotune [--hardware] play t.json --speed 0.5
robotune --hardware calib-tcp                # 対話式 TCP ピボットキャリブレーション
robotune [--hardware] gravity-check          # モデルの重力トルクと実測値を比較
robotune [--hardware] experiment --experiment step --joints 2 --amplitude 10
robotune [--hardware] tune --param control.kp:2:100:400 --param control.ki:0:5 --budget 20
robotune [--hardware] history | export       # 履歴参照／YAML 設定としてエクスポート
robotune analyze log.csv                     # robotune や他ツールのログを解析
robotune plot log.csv [--compare b.csv]      # インタラクティブ HTML（--out fig.png で PNG 出力）
```

**外部ログの取り込み：** `robotune analyze`、MCP ツール `import_log`、`robotune.tuning.read_csv` は、時刻列と関節ごとの現在値・目標値を含む任意の CSV / TSV（PlotJuggler や rosbag の出力、既存コントローラのログなど）を読み込めます。

- よく使われる列名（`q1`、`q_ref1`、`joint2_pos`、`j3_target`、`/joint_states/joint_2/position` 等）は自動認識します。一致しない場合は `--map t=time --map q=a1,a2 --map q_ref=c1,c2` のように明示できます。
- 時間単位や度／ラジアンの判定も自動ですが、`--time-unit` や `--angles` で指定することも可能です。
- ファイルに含まれない信号は空として扱われ、それらを必要とする指標のみ省かれます（レポートに明記）。

---

## チューニング可能なパラメータ

いずれの項目も動作中のまま、次の制御周期から即時反映されます。関節ごとの項目はリストで全関節を並べるか、`name[j]`（1 始まり）で特定の関節のみを指定できます。

| パラメータ名 | 関節ごと | 単位 | 説明 |
|---|---|---|---|
| `control.kp` | ○ | N·m/rad | 位置剛性（比例ゲイン） |
| `control.kd` | ○ | N·m·s/rad | 速度ダンピング（微分ゲイン） |
| `control.gravity_ratio` | | – | 重力補償の係数 |
| `control.inertia_ff_ratio` | | – | 慣性フィードフォワードの係数 |
| `control.friction_ff_ratio` | | – | 摩擦フィードフォワードの係数 |
| `control.tau_ff_max` | ○ | N·m | フィードフォワード合計トルクの上限 |
| `control.lead_limit` | | rad | 指令位置と現在位置の許容偏差上限 |
| `control.ki`, `control.integral_limit_nm`, `control.integral_settle_s` | | 1/s, N·m, s | 保持積分器：ゲイン、トルク上限、静止後の積分開始遅延 |
| `friction.coulomb`, `friction.viscous` | ○ | N·m, N·m·s/rad | クーロン摩擦・粘性摩擦モデル |
| `friction.v_eps` | | rad/s | 速度ゼロ付近における摩擦補償の平滑化幅 |
| `teach.kd_min`, `teach.kd_max` | ○ | N·m·s/rad | ダイレクトティーチ時のダンピング（高速時／静止時） |
| `teach.v_ref`, `teach.kd_alpha`, `teach.friction_comp_ratio` | | rad/s, –, – | ティーチ時のダンピング遷移速度、平滑化、摩擦補償率 |
| `limits.joint_vel`, `limits.joint_acc`, `limits.joint_jerk` | ○ | rad/s, rad/s², rad/s³ | 軌道の上限値（実行時は下げる方向のみ許可） |

オペレータ側のチューニング制限定義（`tuning:` セクション）：

```yaml
tuning:
  gain_range: {sim: [0.1, 4.0], hardware: [0.5, 2.0]}   # プロファイル値に対する kp / kd の許容倍率
  max_rel_change: null                                 # 任意：1 回の変更幅上限（例：0.3）
  experiment:
    max_amplitude_deg: 45
    max_speed: 1.0
  max_trials: 300
  auto_rollback: true
  auto_recover: {sim: true, hardware: false}
  on_start: profile                                    # または "head" で起動時に最新リビジョンを再適用
```

---

## 対応ロボット

| プロファイル | アーム | ドライバ | グリッパ | 実機検証 |
|---|---|---|---|---|
| `unitree_r1_7a`（デフォルト） | Unitree R1-7A（7 自由度） | `unitree_serial`（RS485） | DEX1-1（DDS） | 実機検証済み |
| `openarm_v1` | OpenArm v1.0（7 自由度） | `mit_can`（SocketCAN CAN-FD 1/5 Mbps） | `parallel_link`（`mit_can`、DM4310） | 実機検証済み |
| `agilex_piper` | AgileX PiPER（6 自由度） | `piper_can`（SocketCAN 1 Mbps） | 平行グリッパ（`piper_can`） | プロトコル実装・シミュレータ検証のみ |
| `i2rt_yam` | I2RT YAM v1（6 自由度） | `mit_can`（SocketCAN 1 Mbps） | `linear_4310`（`mit_can`、DM4310） | プロトコル実装・シミュレータ検証のみ |
| `example_6dof` | 独自の 6 自由度アーム用テンプレート | `mit_can`（SocketCAN） | なし | テンプレート |

> **実機検証と互換性に関するご注意：** `robotune` には複数機種のプロファイルとドライバを同梱していますが、**これまでに実機で動作確認を行っているのは Unitree R1-7A と OpenArm v1.0 のみです**。`agilex_piper` と `i2rt_yam` は公開されているプロトコル／SDK 仕様をもとに実装しており、現時点ではシミュレータと内蔵バスエミュレータ上でのみ検証しています。お使いの SDK バージョン、モータファームウェア、制御方式によっては、`robotune` をそのまま使えず薄い互換レイヤやアダプタ（あるいはプロファイル・`ArmTransport` の調整）が必要になる場合があります（[ロボットの追加](#ロボットの追加)参照）。実機でのテスト報告や新規対応の Pull Request・Issue はいつでも歓迎します。

`mit_can` は Classic CAN および CAN-FD（`can_fd: true`）上の Mini Cheetah／Damiao 互換 MIT モード関節モジュールと CAN グリッパ（`gripper.backend: mit_can`）に対応しています。`piper_can` は AgileX PiPER の CAN V2 MIT 制御（`0x15A`–`0x15F`）と平行グリッパ（`0x159`/`0x2A8`）を実装しています。どちらも `port: emulated` を指定すれば内蔵のバスエミュレータが起動するため、実機なしでも動作を試せます。

なお、`robotune` は制御周期ごとに位置・速度・`kp`・`kd`・トルク指令をすべて受け取れるモータが前提です。位置指令や速度指令しか受け付けないクローズドコントローラ型のアーム（多くの産業用ロボットなど）では、重力補償、ダイレクトティーチ、トルクフィードフォワードが機能しないため非対応です。

---

## インストール

動作要件：Linux、CMake 3.16 以上、GCC 9 以上、Eigen3、`yaml-cpp`、`numpy` および `pyyaml` を含む Python 3.9 以上。

```bash
sudo apt install -y build-essential cmake libeigen3-dev libyaml-cpp-dev
git clone https://github.com/Black-AI-Inc/robotune.git
cd robotune
pip install .                # または uv pip install .
pip install ".[mcp]"         # AI エージェント向け MCP サーバ（Python 3.10 以上）
pip install ".[debugger]"    # Qt 3D デバッガ GUI
pip install ".[optuna]"      # 任意：Optuna TPE 探索バックエンド
```

- **DEX1-1 グリッパ：** [`unitree_sdk2`](https://github.com/unitreerobotics/unitree_sdk2) が `/usr/local` に必要です。未導入でもビルドとその他すべての機能は問題なく動作し、グリッパはシミュレーション動作になります。
- **権限設定：** シリアルデバイスを使う場合は `dialout` グループへの所属が必要です。リアルタイムスケジューリングを有効にするには `/etc/security/limits.conf` でユーザーに `rtprio 90` を許可してください。

最初の動作確認：

```bash
robotune robots                      # プロファイルとドライバの一覧
robotune demo                        # シミュレータでの動作デモ
robotune --robot example_6dof demo   # 6 自由度テンプレートアームでのデモ
```

```python
from robotune import Arm

with Arm(sim=True) as arm:                # トルクゼロで接続
    arm.EnableArm()                       # 現在姿勢でホールド開始
    q = arm.rest_pose.copy(); q[0] += 0.3
    arm.MoveJ(q, duration=2.0)            # 関節空間移動
    arm.MoveLRelative(dz=0.03)            # ツール先端を真上に 3 cm 移動
    print(arm.GetArmJointMsgs())          # 関節角とグリッパ開き幅
    print(arm.GetArmEndPoseMsgs())        # x y z rx ry rz
```

C++ API も用意しています。使い方は `examples/cpp/example.cpp` をご覧ください。

---

## Unitree R1-7A + DEX1-1 の使い方

R1-7A は個体ごとに関節のゼロ点オフセットが異なるため、**実機を動かす前に必ずお持ちの機体のキャリブレーションファイルを用意してください**。安全のため、同梱のサンプルファイルのままでは実機へ接続できない仕様になっています。

```bash
# 1) キャリブレーション：Unitree r1-7a_sdk の bin/calibrate_joints で joint_calib.txt を生成
mkdir -p ~/.config/robotune && cp joint_calib.txt ~/.config/robotune/
cat > ~/.config/robotune/robotune.yaml <<'EOF'
robots:
  unitree_r1_7a:
    calibration_file: joint_calib.txt     # このファイルからの相対パス
EOF
# 2) グリッパサービス（Unitree dex1_1_service、sudo が必要、必ず 1 インスタンスのみ起動）
sudo ./dex1_1_gripper_server --network lo
# 3) 読み取り専用チェック：トルクゼロのまま状態のみ確認
robotune --hardware status
```

```python
from robotune import Arm

arm = Arm()                           # /dev/ttyUSB3、個別キャリブレーション、DDS 経由の DEX1
arm.ConnectPort()
arm.EnableArm()
arm.MoveJ(arm.rest_pose, speed=0.3)
arm.GripperGrasp(effort=0.5)          # -> GraspResult(grasped=True, width=0.024, ...)
arm.DisconnectPort()                  # トルクが抜けるため、必ず安全な姿勢に置いてから実行
```

**初回実機チェックリスト**（各手順ではアームを支えられる人がそばに付いた状態で進めてください）：

1. `robotune info` でポート（標準 `/dev/ttyUSB3`）、キャリブレーションファイル、グリッパバックエンドが正しく認識されていることを確認します。
2. `robotune --hardware status` を実行し、各関節角度が Unitree 公式 SDK の値と一致していること、温度・電圧・エラー状態に異常がないことを確認します（アームは動きません）。
3. 静止時に J2・J4・J6 がソフトリミット付近またはわずかに外側に位置していることがありますが、異常ではありません。`EnableArm()` が最初にゆっくりとリミット内へ引き戻します。
4. アームを手で支えた状態で `robotune --hardware gravity-check` を実行し、静止保持誤差が 5 mrad 未満に収まることを確認します。
5. 設定で `limits.joint_vel` を `0.3` 程度に落とした上で、`robotune --hardware demo` を試します。
6. `robotune --hardware teach` でアームを軽く押してみます。手を離しても勝手に流れていく場合は `teach.friction_comp_ratio` を下げてください。
7. `robotune --hardware calib-tcp` で TCP オフセットを計測し、設定ファイルの `tcp.xyz` に反映します。
8. グリッパは `GripperGrasp(effort=0.3)` のように弱いトルクから試してください。

**R1-7A デフォルト設定について：** ゲインは J2/J4 が `200 / 1.41`、その他の関節が `100 / 1` に設定されています。J2/J4/J6 以外の摩擦値、グリッパ慣性、TCP オフセットは推定値であり、右手 R1-7A のフランジに DEX1-1 を取り付けた構成を想定しています。構成が異なる場合は実機に合わせて調整してください。

---

## ロボットの追加

MIT モードの関節モジュールで構成された回転関節のシリアルアームであれば、C++ コードを書かずに YAML 設定だけで追加できます。まずはテンプレートをコピーします：

```bash
mkdir -p ~/.config/robotune/robots
cp -r $(python -c "import robotune, pathlib; print(pathlib.Path(robotune.__file__).parent / 'resources/robots/example_6dof')") \
      ~/.config/robotune/robots/my_arm
```

1. **モデル生成：** URDF を `my_arm/urdf/` に配置し（全リンクに `<inertial>` が必須）、リポジトリのルートディレクトリから `model.yaml` を生成します。先端にグリッパやツールを載せる場合は `--payload` で重量・慣性を加えないと、重力補償がその分を落としてしまいます。

   ```bash
   python tools/gen_model.py --urdf ~/.config/robotune/robots/my_arm/urdf/my_arm.urdf \
          --out ~/.config/robotune/robots/my_arm/model.yaml --name "My arm" [--payload tool.yaml]
   ```

2. **モータとバスの設定：** `robot.yaml` で関節順に `motor_ids` を並べ、`mit:` のスケーリング範囲を**モータのデータシートどおりに**設定してください（ここを誤るとすべての指令値がずれます）。モータのゼロ点や回転方向が URDF と異なる場合はキャリブレーションファイルも指定します。
3. **初期制御パラメータ：** 最初は控えめな `control.kp` / `kd`、`limits`、`friction.coulomb`、安全な待機姿勢（`ik.rest_q`、`sim.initial_q`）、`tcp` を設定します。
4. **実機につなぐ前に、シミュレーションとエミュレータで検証する：**

   ```bash
   robotune --robot my_arm info                          # モデル・リミット・待機姿勢の重力トルク確認
   robotune --robot my_arm demo                          # 物理シミュレータ上でテスト
   robotune --robot my_arm --port emulated demo          # 実ドライバをバスエミュレータに繋いでテスト
   robotune-debugger --robot my_arm                      # 3D 表示・スライダ・ティーチ画面を確認
   sudo ip link set can0 up type can bitrate 1000000
   robotune --robot my_arm --hardware status             # トルクゼロのまま実機フィードバックを確認
   ```

   その後の実機確認は、上記の R1-7A チェックリストと同じ要領で慎重に進めてください。

未対応の通信方式や独自 SDK を追加したい場合は、C++ で `robotune::ArmTransport` を継承して実装できます（`src/mit_can.cpp` と `src/piper_can.cpp` が参考になります）。現在の制限は回転関節のみ・単一シリアルチェーン・最大 8 関節です。

---

## 設定

設定は以下の順で重ね合わされ、後ろの層が優先されます。

1. `python/robotune/resources/robotune.yaml`：全機種共通のデフォルト設定
2. ロボットプロファイル（`robot:`）：同梱、または `~/.config/robotune/robots/<name>/`、あるいは直接パス指定
3. `~/.config/robotune/robotune.yaml`（自動読み込み）：`robots: {<name>: {...}}` セクションはそのロボットにのみ適用
4. `--config` / `Arm("my.yaml")` または `$ROBOTUNE_CONFIG` で渡した設定ファイル（`robotune export` の出力もそのまま利用可）
5. コード・CLI からの上書き：`Arm(overrides={...})`、`--robot`

関節ごとの値は、単一のスカラー値または関節数分のリストのどちらでも記述できます。

| セクション | 主な項目 |
|---|---|
| `robot`, `model`, `calibration_file` | プロファイル指定、動力学モデル、関節ゼロ点キャリブレーション |
| `arm` | ドライバ種別、ポート、モータ ID、バス設定 |
| `control` | 制御周期（`rate_hz`、20〜1000 Hz）、PD ゲイン、フィードフォワード係数、フォールト閾値、保持積分器 |
| `friction`, `limits`, `teach`, `ik` | 摩擦モデル、速度/加速度リミット、ダイレクトティーチ、IK と待機姿勢 |
| `tcp`, `payload`, `gripper` | ツール先端座標、把持負荷、グリッパバックエンド |
| `sim` | シミュレータの物理・リアリズム設定 |
| `agent` | 保存済み姿勢や記録データの `data_dir` などエージェントサービス設定 |
| `tuning` | チューニング時の変更制限（[チューニング可能なパラメータ](#チューニング可能なパラメータ)参照） |

---

## API リファレンス

動作系メソッドは成功・失敗を `True` / `False` で返し、失敗理由は `arm.last_error` に格納されます（`Arm(raise_on_error=True)` の場合は `ArmError` 例外を送出）。単位はラジアン（rad）とメートル（m）、関節番号は 1 始まりです。

| 分類 | 主なメソッド |
|---|---|
| ライフサイクル | `Arm(config=None, robot=None, sim=False, port=None, ...)`、`ConnectPort()`（トルクゼロ）、`EnableArm()`、`DisableArm()`（脱力）、`EmergencyStop(release=False)`、`Recover()`、`ResetFaults()`、`DisconnectPort()`、`GetArmStatus()` |
| 関節空間 | `MoveJ(q, duration=None, speed=1.0, block=True)`、`MoveWaypoints([q...])`、`JointCtrl(*q)`（ストリーミング）、`wait_for_motion()`、`cancel_motion()` |
| デカルト空間 | `MovePose(pose)`（IK 後に順次移動）、`MoveL(pose)`（直線補間）、`MoveLRelative(dx, dy, dz, ..., frame="base"/"tool")`、`CartesianVelocityCtrl(...)`（テレオペレーション向け）、`ForwardKinematics(q)`、`InverseKinematics(pose, seed)` |
| グリッパ | `GripperCtrl(width, effort)`、`GripperOpen()`、`GripperClose(effort)`、`GripperGrasp(effort)` → `GraspResult(grasped, width, status)`、`GetGripperState()` |
| ティーチング | `ZeroTorqueMode(True/False)`、`StartTeachRecording()` / `StopTeachRecording()`、`PlayTrajectory(rec_or_path, speed=1.0)` |
| 状態取得 | `GetArmJointMsgs()`、`GetArmJointVelocities()`、`GetArmJointEfforts()`、`GetArmEndPoseMsgs()`、`GetMotorStates()`（温度・電圧・エラー）、`GetLoopStats()` |
| 動力学 | `ComputeGravityTorques(q)`、`GetJacobian(q)`、`GetMassMatrix(q)`、`InverseDynamics(q, v, a)`、`ForwardDynamics(q, v, tau)` |
| パラメータ | `GetTuning()` / `SetTuning({...})`（[チューニング可能なパラメータ](#チューニング可能なパラメータ)参照。履歴管理を伴う変更は `robotune.tuning.Tuner` を使用）、`SetJointPD`、`SetFeedforward`、`SetSpeedLimits`、`SetTCP`、`SetPayload`、`StartLogging(csv)` / `StopLogging()` |

---

## 安全設計

- **リミット監視：** すべての目標姿勢と計画軌道は、動作開始前にサンプル単位で関節リミットに対してチェックされます。
- **フォールト時の保持動作：** 追従誤差超過、速度超過、リミット超過、過熱、フィードバック途絶、モータエラーを検知すると直ちに動作を止め、**脱力せず設定上の重力補償を効かせたまま柔らかくその場に保持**します。チューニングで変えたゲインはこの保持重力計算に影響しないため、誤調整によってアームが落下する心配がありません。復帰には `Recover()` / `ResetFaults()` を呼びます。
- **完全脱力する操作：** モータ出力を完全に切るのは `DisableArm()`、`EmergencyStop(release=True)`、`DisconnectPort()` だけです。
- **通信途絶時の挙動：** Unitree R1-7A ではホストからの送信が途絶えるとモータ側で自動停止します。`mit_can` や `piper_can` の場合は各モータ／アーム側のファームウェア仕様に依存するため、必ずデータシートをご確認ください。
- **ソフトウェア保護の限界：** 周囲との衝突チェックは行いません。実機の初回運転時は必ず物理的に支えられる状態を確保し、非常停止や電源スイッチにすぐ手を伸ばせるようにしてください。

---

## デバッガ GUI

```bash
pip install ".[debugger]"
sudo apt install -y libxcb-cursor0     # Ubuntu で Qt 実行時に必要
robotune-debugger                      # シミュレータ起動；--robot NAME, --hardware, --lang en|ja|zh, --theme light
```

日本語・英語・中国語の 3 言語に対応したデスクトップアプリです。シミュレータでも実機でも同じ画面・操作感で利用できます：

- **ツールバー：** 接続切替、Enable / Recover、状態バッジ、制御周波数表示、**E-stop** ボタン（`Esc` キー対応）
- **3D ビュー：** アーム姿勢、目標ゴースト、手先軌跡の可視化。リンクを直接ドラッグして関節を動かせます
- **リアルタイムプロット：** 目標値と実測値、追従誤差、速度、トルクを同時描画し、CSV エクスポートも可能
- **各種パネル：** 関節スライダ、デカルト移動・ジョグ、ウェイポイント実行、ダイレクトティーチ＆再生、グリッパ操作、モータ診断、および MCP / CLI と共通の**リビジョン履歴**付きパラメータ調整タブ

実機への接続・有効化・無効化時には毎回確認ダイアログを表示します。

| | |
|---|---|
| ![](docs/img/debugger_02_cartesian_movel.jpg) | ![](docs/img/debugger_04_teach.jpg) |
| ![](docs/img/debugger_03_gripper_grasp.jpg) | ![](docs/img/debugger_05_diagnostics_drag.jpg) |

---

## コントリビューション

Issue でのご報告や Pull Request の投稿を歓迎しています。新しいロボットプロファイルの追加、実機での動作確認レポート、各社 SDK 向け互換アダプタの共有、チューニングやドライバ機能の改善など、ぜひ [Issues](https://github.com/Black-AI-Inc/robotune/issues) または PR にてお寄せください。

---

## ライセンス

Copyright (c) 2026 Black AI Inc. 本ソフトウェアは [MIT ライセンス](LICENSE) のもとで公開されています。

同梱されている一部の素材・ライブラリ（R1-7A、DEX1-1、AgileX PiPER、OpenArm v1.0、I2RT YAM の URDF とメッシュデータ、Unitree プロトコルテストベクタ、`unitree_sdk2` などのサードパーティライブラリ）の権利は各権利者に帰属し、それぞれのオリジナルライセンスに従って利用しています（詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください）。
