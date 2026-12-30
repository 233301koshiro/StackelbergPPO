# main と軸6 ブランチの境界

RobotAssembler（軸6）の設定が、main の実験（カプセルの腕・実在の物理）に混ざらないようにするための一覧とチェックリスト。逆向き（main の変更が軸6 の run を黙って変える）も同じく防ぐ。

**確かめ方は検査 1 本**（2026-11-02、ユーザー「何回も言っているけど、混ざらないようになっている？」。11-01 にも同じ問いがあり、そのときは口頭の答えだけで、検査も一覧も残さなかった）:

```bash
python3 scripts/check_branch_isolation.py              # ⛔ が出たら混ざっている疑い（終了コード 1）
python3 scripts/check_branch_isolation.py --reproduce  # 検査そのものが既知の混ざり方を拾えるか
```

下の一覧は、この検査が毎回 git から出し直す一覧の 11-02 時点の写しである。食い違ったら検査の出力を正とする。

## 混ざってはいけない 3 つの層

| 層 | 中身 | どこにあるか | 混ざらない仕組み |
|---|---|---|---|
| ① RobotAssembler の設定 | 部品・スケール表・部品の質量・組み方・1/5 の腕の XML と cfg | **ブランチだけ**（`e2e_a1v_ra15.xml`・`e2e_a1v_ra15_mass.json`・`pusher_ra15.yml`・道具 19 本） | main には存在しない。main の run はこの XML と cfg を名指しできない |
| ② 幾何のリンクの設定 | カプセルの骨・太さ・横のずれ・長さから作る質量 | **共用**（`khrylib/robot/xml_robot.py`）。ブランチの版だけが軸6 の口を持つ | 口は cfg のキー（`capsule_lateral`・`part_mass_file`）。キーが無ければ従来どおり。main の cfg と main の run の config にこのキーは無い（検査 C） |
| ③ 物理の環境 | `CNOID_*` の環境変数、`*_phys` の XML の値 | **共用**（`mujoco_env_choreonoid.py`・`choreonoid_train.py`）。値は run ごとの `launch_env.json` に残る | 軸6 だけの値は環境変数の口（`CNOID_JOINT_LIMIT_TORQUE`）で、既定では効かない。main の run の launch_env に無く、軸6 の run の launch_env には必ずある（検査 C）。例外は四脚（`cfg=quad_walk_ra`、系譜 9-342）だけで、軸6 の部品を近似した物理の起動行を main で使うので `CNOID_JOINT_LIMIT_TORQUE` を持ってよい（検査の `MAIN_OK_ENV`。2026-11-10 ユーザー判断）。もう 1 つは縦型の荷物の答え合わせの 3 本（`e2e_a1v_reach_p10_fl_z06_lt_vp`・`e2e_a1v_reach_p20_fl_z06_lt_vp`・`e2e_a1v_reach_p20_fl_z06_lt_s2_vp`、系譜 9-370 読み 66）で、可動域の書き戻しが荷重を受けないように腕の main の run で可動域をトルクで掛けると 11-29 夜にユーザーが決めた。cfg の `_pay10_fixlen` は 9-366 の書き戻しの run と共用なので、cfg ではなく run 名で許す（検査の `MAIN_OK_RUNS`、12-01）。目標を z 0.8 へ上げた確かめ直しの 3 本（`e2e_a1v_reach_p10_fl_z08_lt_vp`・`e2e_a1v_reach_p20_fl_z08_lt_vp`・`e2e_a1v_reach_p20_fl_z08_lt_s2_vp`、系譜 9-370 読み 67）も同じ理由で run 名で許す（12-02）。縦の 3 関節を ±180° にした取り直しの 3 本（`e2e_a1v_reach_p10_fl_z06_lt_wr_vp`・`e2e_a1v_reach_p20_fl_z06_lt_wr_vp`・`e2e_a1v_reach_p20_fl_z06_lt_wr_s2_vp`、読み 68。12-02）と、後方延長を外した cfg `*_fixlen_nx` で取り直す 4 本（`e2e_a1v_reach_p20_fl_z08_lt_s2_vp_nx`・`e2e_a1v_reach_p10_fl_z06_lt_wr_vp_nx`・`e2e_a1v_reach_p20_fl_z06_lt_wr_vp_nx`・`e2e_a1v_reach_p20_fl_z06_lt_wr_s2_vp_nx`、読み 67・68。12-04）も同じ。⭐ 12-11 に足した: ばねの箱の取り直し 6 本（`e2e_a1v_spring{350,900}{,_s2_ws,_s3}_cw1_nxagv`、系譜 9-354 読み 63。11-29 夜にユーザーが可動域をトルクで掛けると決めた、Bug 115）・荷物の 3 段の seed 2 の 2 本（`e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx{,_fz}`、9-373 読み 71）・案 A のスモーク（`smoke_armA_p15`・`_e11`・`smoke_armA170_p15_e11`）。それまで一覧に無く、検査 C が ⛔ を出していた（混ざりではなく足し忘れ）。荷物の 3 段の 8 本（`e2e_a1v_reach_p{10,15}_fl_z08_lt{,_s2}_vp_nx{,_fz}`、系譜 9-373 読み 70、`queue_1209_payload_tiers.sh`。読み 67 の seed 1 の `_nx` の起動行を継ぐ。12-09）も同じ。読み 73 の延長 6 本（`e2e_a1v_reach_p15_fl_z08_lt{,_s2,_s3}_vp_nx{,_fz}_e400{,w}`、元の launch_env を継ぐ）と再開の試運転（`smoke_adamwarm_p15_s2`・`_b`・`_c`、Bug 133）も同じ（12-13）。最初から 400 epoch で取り直す 4 本（読み 73b、`…_e400s`）も同じ（12-14）。形の学習を待たせる口の試運転 `smoke_designstart_p0`・`_b` と旋回 90° の試運転 `smoke_armA90_p0`・`_p15`・`_p0_z` も同じ。旋回 90° の本番 `e2e_a1v_armA90_p{0,15}_fl_vp_nxag{_z,_zds,_fz}`（読み 74）も同じ（12-14）。12-15 以降に main で起動した 29 本も、上の系列の起動行を継ぐので同じ（12-21 の棚卸しで足した。それまで検査 C が ⛔ を出していたのは足し忘れ。本番 17 本はキューのログに「launch_env.json は元と同じ」）: 旋回して運ぶ seed 1 `e2e_a1v_armA90_p0_fl_s2_vp_nxag{_z,_zds,_fz}`（読み 76）、補正後の値で学び直す `e2e_a1v_reach_p15_fl_z08_lt{,_s2}_vp_nx_fix15s0_fz_e400s`（読み 78）、吸盤の試運転 `e2e_a1v_armA90_suc15_fl_vp_nxag_z_try30`、柱越え・こぼさずに運ぶ `e2e_a1v_armA90_p15_{wall,tilt30}_fl{,_s2}_vp_nxag{_z,_fz}`（読み 82・80）、ホッケーの取り直し `hockey_fl{,_s2}_nxag{_z,_zds,_fz}`（読み 75。今のシステムの設定で取り直すと 12-17 にユーザーが決めた）、その試運転（`smoke_armA90_p15_{tilt30,wall}{,_cfgtest}`・`smoke_hockey_fl_nxag{,2}`・`smoke_suction_p15{,_cfgtest}`）と Bug 134 のプローブ 4 本。起動前の吸盤の本番・コンベア `e2e_a1v_armA90_{suc,conv}15r10_fl{,_s2}_vp_nxag{_z,_fz}`（読み 79・81）も先に入れた。12-25 の監査で、12-22 以降の仕切り 0.4 m `e2e_a1v_armA90_p15_{wall04,wall04top}_fl{,_s2}_vp_nxag_z`（読み 83・88）・こぼさずに運ぶ `e2e_a1v_armA90_p15_tilt30st_fl{,_s2}_vp_nxag{_z,_fz}`（読み 84）・試運転 `smoke_tilt30ft_p15` の 9 本と、起動前の `…wall04top10…`（読み 89）・`…tilt30ft…` と `e2e_a1v_armA90_p15_fl{,_s2}_vp_nxag{_z,_fz}`（読み 90）も同じ理由で入れた。12-27・12-28 に、コンベアを形を固定して学ぶ `e2e_a1v_armA90_conv15r10_fl{,_s2}_vp_nxag_fix79s0_fz`（読み 91）と、仕切りを続きから学ぶ `e2e_a1v_armA90_p15_wall04top10ft_fl{,_s2}_vp_nxag_z`（読み 92）も同じ理由で入れた。12-30 に、コンベアの 2 段の学習 `e2e_a1v_armA90_conv15r10{st,ft}_fl{,_s2}_vp_nxag_z`（読み 93）と、触れたら話を終える報酬の `e2e_a1v_armA90_p15_wall04endft_fl{,_s2}_vp_nxag_z`（読み 94）・試運転 `smoke_wall04end_s2` も同じ理由で入れた。これ以外の腕の main の run が持てば ⛔ のまま |

見た目だけのもの（画面のデモ・mp4）は物理に触れない。`CNOID_VISUAL_RAW`・`ra_visual/` のメッシュは、学習・再生・判定のどれも読まない。

## 共用しているファイル（main にあり、軸6 の口を持つ。変えるとブランチの run にも効く）

| ファイル | 層 | 軸6 の口 | 口が無いとき |
|---|---|---|---|
| `khrylib/robot/xml_robot.py` | ② 幾何 | （ブランチの版だけ）`capsule_lateral`・`part_mass_file`。main の版は `<inertial>` を消さない直し（Bug 86）を持つ | 従来どおり |
| `khrylib/rl/envs/common/mujoco_env_choreonoid.py` | ③ 物理 | `CNOID_JOINT_LIMIT_TORQUE`・`_SLACK`（可動域をトルクで掛ける、Bug 85） | 書き戻しの可動域（従来どおり） |
| `scripts/choreonoid_train.py` | ③ 物理 | 上の 2 つを `launch_env.json` に書き残す | 指定していない run のファイルは変わらない |
| `scripts/record_arm_trace.py` | ③ 物理（再生） | 同じ 2 つを再生の一覧に持つ | 同上 |
| `design_opt/envs/pusher.py` | タスク | `init_contact_margin`（既定 0.03）・`cube_init_noise`（無ければ乱数の引き方も同じ） | 従来どおり |
| `scripts/diagnose_morphology.py` | 判定 | `length_scale`・`bone_len`・部品で固定した設計変数 | 既定 1 ＝従来どおり（`--self-check` 3 項目） |
| `scripts/compare_morphology.py` | 判定 | （`bone_len` は出力の列の名前で、軸6 の cfg キーとは別。検査が語で拾っている） | — |
| `khrylib/rl/envs/common/visual_mesh.py` | 見た目 | `CNOID_VISUAL_RAW`・`joints.json` の `tip`・頂点色の GLB | 既定の出力はバイト単位で同じ（11-02 に md5 で確かめた） |
| `scripts/render_arm_video.py` | 見た目 | `tip`・頂点色の GLB | 従来どおり |
| `scripts/prune_archived_ckpts.sh`・`sync_branch_md.sh`・`queue_1029_fix1_seed2.sh` | 運用 | 軸6 の run を見分ける・md をブランチへ取り込む（コメントでの言及を含む） | — |

## 両方にあって中身が違うファイル（理由のあるものだけ。増えたら検査 A が ⛔）

| ファイル | 理由 |
|---|---|
| `khrylib/robot/xml_robot.py` | ② 幾何の軸6 の口（系譜 9-328） |
| `scripts/demo_cnoid.sh` | 画面のデモの `ra_*`（XML がブランチにしか無い） |
| `scripts/watch_midrun.sh`・`scripts/queue_postrun_replay.sh` | 見張りと自動再生を軸6 の run に向ける（系譜 9-329） |

`single_run/` は worktree から main へのシンボリックリンクで、結果は 1 か所に集まる（意図した作り）。どちらで走ったかは各 run の `.hydra/hydra.yaml` の `runtime.cwd` に残り、検査 B がそれを見る。

## チェックリスト

**A. main の共用ファイルを変えるとき**
1. 軸6 だけで要る振る舞いは、cfg のキーか環境変数の口にし、**既定では今までと同じ**にする
2. 既定で同じことを、数値かバイト単位で比べて確かめる（例: 11-02 の `visual_mesh.py` は A1 の 4 リンクの .dae の md5 を新旧で比べた）
3. main にコミットする → worktree で動いている bash が無いことを確かめて `git merge main`（`check_branch_isolation.py` の D が「取り込み済み」になる）
4. `python3 scripts/check_branch_isolation.py`

**B. 軸6 の run を投入するとき**
1. worktree（`/userdir/StackelbergPPO_ra`）から起動する。キューに `git rev-parse --short HEAD` を書く
2. 検査 D が「取り込み済み」（main の共用コードの直しが入っている）
3. 起動行に `CNOID_JOINT_LIMIT_TORQUE=1`（完走後に検査 C が launch_env で確かめる）

**C. main の run を投入するとき**
1. main（`/userdir/StackelbergPPO`）から起動する
2. 軸6 の XML・cfg・cfg キー・環境変数を使わない（検査 C）

**D. 軸6 の結果を再生する・描くとき**
1. 再生は worktree から（XML がブランチにしか無い）。main から描く道具には `--xml /userdir/StackelbergPPO_ra/assets/mujoco_envs/e2e_a1v_ra15.xml` を渡す（省くと箱が点で描かれる。系譜 9-330 の 11-02 の追記）
2. 画面のデモは `cd /userdir/StackelbergPPO_ra && bash scripts/demo_cnoid.sh ra_beta`

**E. ブランチで共用ファイルを変えたくなったとき**
1. まず main で口を足せないかを考える（足せるなら A へ）
2. ブランチだけで変えるなら、`check_branch_isolation.py` の `KNOWN_DIFF` と上の表に理由を書く

## いつ回すか

- 軸6 の run を投入する前と、main の共用ファイルを変えてコミットした後
- 週に 1 回の棚卸し（CLAUDE.md §4-2「定期棚卸し」）
