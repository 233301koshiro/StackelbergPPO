#!/usr/bin/env python3
"""学習済み方策を1エピソード実行し、**実物メッシュで動画を作るための軌跡**を記録する。

**なぜ要るか**: 発表で「描いた絵がそのまま動く」ことを見せたい。
`diagnose_morphology.py` の第3層は数値でしか結果を返さず、
`save_morphology_urdf.py` は静止した形態しか出さない。
**動きと形態の両方**を1ファイルに落とす口が無かった。

出力（`<restore_dir>/trace/arm_trace.npz`）:
  body_names   リンク名（根元から順）
  xpos         (T, L, 3)  各リンクのワールド位置
  xmat         (T, L, 3, 3) 各リンクのワールド回転
  bone_offset  (L, 3)  **最適化後**のボーン（設計図の値ではない）
  cube         (T, 3)  Pusher の対象物（無い場合は形状 (0,)）
  target       (3,)    Reach の目標
  ep_*         採用した全話の軌跡・置いた瞬間・形（ep_bone / ep_geom）・報酬（ep_reward / ep_reward_ctrl）
  ep_ctrl      (話ごとに T, 制御の数)  関節ごとの制御入力（9-360。指令トルク ＝ clip(u, ±1) × ep_gear_eff、actuators_map の順。後ろの列は対象のスライド）
  ep_gear_eff  (話ごとに 関節の数)  実行時のシミュレータのギア比（TRACE_GEAR_OVERRIDE の差し替え後の値）

環境変数: TRACE_EPISODES（既定 5）・TRACE_SKIP（既定 0。9-237）・TRACE_STEPS（既定 1200）・TRACE_OUT（出力先）・
  ⭐ TRACE_STOCHASTIC=1 で**学習中と同じ確率的な行動**で回す（9-225。既定は平均の行動＝評価と同じ）
  ⭐ TRACE_GEAR_OVERRIDE="g1,g2,…" で実行の間だけシミュレータのギア比を差し替える（観測は変えない。原因調べ用）
  ⭐ TRACE_RADIUS_OVERRIDE="11:0.0501,111:0.0466,…"（body 名:半径 m）で、設計の段の後にカプセルの半径だけを差し替えて
     質量・慣性ごとシミュレータを組み直す（観測の設計の値は変えない。2026-12-14、太さが効いているかの反実仮想）
  ⭐ TRACE_TORQUE_CAP="c1,c2,…"（関節ごとの N·m。actuators_map の順。0 か空は上限を変えない）で、実行の間だけ
     トルクの上限を下げる（ギア比・速度の上限・回転子の慣性は変えない。ctrlrange を ±c/ギア比 に狭め、CNOID_CTRL_CLIP=1 が切る）。
     第2層の感度（系譜 9-371・9-375、2026-12-14）: 上限に張り付いた関節の上限を下げて成績が落ちるか

⚠️ **最適化後の形態を使うこと。** co-design はリンク長も太さも変えるので、
XML の設計値でメッシュを並べると**学習結果と違う絵**になる。

使い方:
  EVAL_RESTORE_DIR=single_run/e2e_a1v_reach EVAL_CHECKPOINT=best \\
  USE_CHOREONOID=1 OMP_NUM_THREADS=1 /choreonoid_ws/install/bin/choreonoid \\
      --no-window --python scripts/record_arm_trace.py
"""
import os, sys, json
sys.path.append(os.getcwd())
os.environ['USE_CHOREONOID'] = '1'

# ⭐ 系譜 9-236: 学習時の物理の環境変数を run のフォルダから読み、同じ環境で再生する。
#   ⛔ 以前は手で渡しており、渡し忘れて別の物理で測った（9-229 の訂正）。
#   ⭐ 明示的に渡した値は上書きしない（違えば警告を出す）。使った値は軌跡ファイルにも残す。
_le = os.path.join(os.environ['EVAL_RESTORE_DIR'], 'launch_env.json')
LAUNCH_ENV = json.load(open(_le)) if os.path.exists(_le) else None
if LAUNCH_ENV is None:
    print('[trace] ⚠️ launch_env.json が無い（9-236 より前の run）。物理の環境変数は手で渡したものだけ', flush=True)
else:
    for _k, _v in LAUNCH_ENV.items():
        if _k not in os.environ:
            os.environ[_k] = _v
        elif os.environ[_k] != _v:
            print(f'[trace] ⚠️ {_k}: 学習時 {_v} ／ 再生 {os.environ[_k]}（手で渡した値を使う）', flush=True)
    print(f'[trace] ⭐ 学習時の環境で再生: {LAUNCH_ENV}', flush=True)
_PHYS = ('CNOID_SELF_COLLISION', 'CNOID_CULLING_DEPTH', 'CNOID_CTRL_CLIP', 'CNOID_HINGE_DAMP_TORQUE', 'CNOID_JOINT_MAX_VEL', 'CNOID_JOINT_MAX_VEL_STRICT', 'CNOID_TICK_SYNC', 'CNOID_FRICTION', 'CNOID_MATERIAL_TABLE',
         'CNOID_RESTITUTION', 'HOCKEY_WALL_RESTITUTION', 'HOCKEY_ARM_BLOCK', 'ARM_SWEEP_OFF',
         'CNOID_SUBSTEPS',   # ⭐ 10-27 Bug 82: 刻みも物理（無いと 0.002 s で学習した run を 0.01 s で再生する）
               'CNOID_JOINT_LIMIT_TORQUE', 'CNOID_JOINT_LIMIT_SLACK',   # ⭐ 10-29 Bug 85（系譜 9-329）: 可動域の掛け方も物理（無いと軸6 の run を書き戻しで再生する）
         'CNOID_ACT_DELAY', 'CNOID_JOINT_FRICTION', 'CNOID_JOINT_FRICTION_VS',   # ⭐ 11-02 系譜 9-332: 軸6 の指令の遅れと関節の摩擦も物理（ブランチの口。無いと遅れ・摩擦なしで再生する）
         'CNOID_FLOOR_BODY',   # ⭐ 11-08 Bug 100: 床の大きさも物理
         'CNOID_TORQUE_SPEED',   # ⭐ 11-08 系譜 9-342: モータのトルクと速さの特性も物理
         'CNOID_JOINT_MAX_VEL_PRETICK', 'CNOID_CAPSULE_INERTIA_ROT')   # ⭐ 11-16 Bug 106・107（系譜 9-350）
# ⭐ Bug 109: launch_env.json にあるキーは、上の一覧に無くても記録する。
#   ⛔ 一覧は choreonoid_train.py の PHYSICS_ENV と 2 箇所に書いてあり、Bug 106・107 の 2 つを足し忘れた。
#   物理には効いていた（上で全キーを環境へ入れている）が、軌跡に残す「再生の環境」から漏れ、
#   check_before_conclusion.py の「再生の環境」が ⛔ を出し続けた。
REPLAY_ENV = {k: os.environ[k] for k in (*_PHYS, *(LAUNCH_ENV or {})) if k in os.environ}

import numpy as np
import yaml
import torch
from omegaconf import OmegaConf

from design_opt.utils.config import Config, replay_robot_param_scale
from design_opt.agents.genesis_agent import BodyGenAgent, tensorfy
from design_opt.utils.tools import set_global_seed

project_path = os.getcwd()
restore_dir = os.environ['EVAL_RESTORE_DIR']
checkpoint = os.environ.get('EVAL_CHECKPOINT', 'best')
# ⚠️⚠️ 既定を 400 → 1200 にした（2026-09-20、9-137）。
#   ⛔ **旧既定 400 は 1 エピソード（実測 985〜991 step）の 40 % しか記録しない。**
#   ⭐ **打ち切られたことは出力のどこにも出ず、「全部見た」つもりで比較してしまう。**
#   ⚠️ 9-136 で実際に踏んだ: 最初の 400 step だけで「対象の移動量は +2 %」と書いた。
#   ⭐ `done` で自然に終わるので、大きくしても余計な時間はかからない。
max_steps = int(os.environ.get('TRACE_STEPS', '1200'))

FLAGS = OmegaConf.create(yaml.safe_load(open(f'{restore_dir}/.hydra/config.yaml')))
d = OmegaConf.to_container(FLAGS, resolve=True)
d.pop('restore_dir', None)
FLAGS = OmegaConf.create(d)
cfg = Config(FLAGS, project_path, restore_dir)
cfg.restore_dir = restore_dir
replay_robot_param_scale(cfg, restore_dir)   # 9-283: Bug 74 の修正前の run は学習時の値で
cfg.control_prior = False
cfg.morph_prior = False
# ⭐ 学習時と違う XML で再生する口（2026-10-24、系譜 9-297。箱の質量・減衰を変えて押しの順位が保たれるかを見る）。
#   例: TRACE_XML=_cf_tmp/tripo_arm_v2c_pj_mid_phys_arm171_cubeden50（assets/mujoco_envs/ からの相対、.xml なし）
#   ⚠️ 腕の形は checkpoint から来るので、XML で変わるのは腕以外（箱・床など）。使ったら必ず記録に書く
_tx = os.environ.get('TRACE_XML')
if _tx:
    print(f'[trace] ⚠️ XML を差し替えた: {cfg.xml_name} → {_tx}', flush=True)
    cfg.xml_name = _tx
# ⭐ 学習時と違う env_specs で再生する口（2026-10-09、系譜 9-234）。例: TRACE_ENV_SPECS='{"cube_x_offset": 100}'
#   ⚠️ 学習時の設定と違う環境で再生することになるので、使ったら必ず記録に書く
_es = os.environ.get('TRACE_ENV_SPECS')
if _es:
    import json
    cfg.env_specs.update(json.loads(_es))
    print(f'[trace] ⚠️ env_specs を上書きした: {json.loads(_es)}', flush=True)
torch.set_default_dtype(torch.float64)
set_global_seed(cfg.seed)

# ⚠️ int で渡さないと models/epoch_0010.p ではなく models/10.p を探しに行く（9-66）
ckpt_arg = int(checkpoint) if checkpoint != 'best' else 'best'
# ⭐ Bug 131（2026-12-11）: checkpoint が無いと BodyGenAgent が例外で止まり、Choreonoid のイベントループが残って
#   timeout まで終わらなかった（Bug 43 と同じ型）。先に確かめて理由を出し、os._exit で落とす
_ck = os.path.join(restore_dir, 'models', 'best.p' if ckpt_arg == 'best' else f'epoch_{ckpt_arg:04d}.p')
if not os.path.exists(_ck):
    print(f'[trace] ⛔ checkpoint が無い: {_ck}（models/ にあるもの: {sorted(os.listdir(os.path.join(restore_dir, "models"))) if os.path.isdir(os.path.join(restore_dir, "models")) else "フォルダなし"}）', flush=True)
    os._exit(1)
agent = BodyGenAgent(cfg=cfg, dtype=torch.float64, device=torch.device('cpu'),
                     seed=cfg.seed, num_threads=1, training=False, checkpoint=ckpt_arg)
env = agent.env

# ⭐ 2026-12-14（ユーザー「描いた太さで再生して確かめて」、系譜 読み 70-3 の追記）: TRACE_RADIUS_OVERRIDE="名:半径,…"。
#   Leader が決めた形を set_design_params で組んだ直後に、指定した body のカプセルの半径だけを差し替え、
#   sync_node（質量・慣性・先端の荷物の点を計算し直す）→ XML を書き出してシミュレータを組み直す。
#   ⚠️ 方策が見る観測（design_cur_params）は Leader の値に戻す＝「同じ観測・同じ指令を、太さだけ違う体で打つ」試験
_ro = os.environ.get('TRACE_RADIUS_OVERRIDE')
if _ro:
    RAD_OVR = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in _ro.split(',')}
    _bn = [b.name for b in env.robot.bodies]
    _miss = [n for n in RAD_OVR if n not in _bn]
    if _miss:
        print(f'[trace] ⛔ TRACE_RADIUS_OVERRIDE の body が無い: {_miss}（ある body: {_bn}）', flush=True)
        os._exit(1)
    _orig_sdp = env.set_design_params
    _ro_log = {'n': 0}

    def _set_design_params_ovr(p):
        ok = _orig_sdp(p)
        if not ok:
            return ok
        keep = np.array(env.design_cur_params, copy=True)
        before = {b.name: float(b.geoms[0].size[0]) for b in env.robot.bodies if b.name in RAD_OVR}
        for b in env.robot.bodies:
            if b.name in RAD_OVR:
                b.geoms[0].size[0] = RAD_OVR[b.name]
                b.sync_node()
        xs = env.robot.export_xml_string().decode('utf-8')
        env.cur_xml_str = xs
        env.reload_sim_model(xs)
        env.design_cur_params = keep
        _ro_log['n'] += 1
        if _ro_log['n'] <= 1:
            print(f'[trace] ⭐ 半径を差し替えた（観測は変えない）: '
                  + ', '.join(f'{n}: {before[n]*1000:.1f} → {RAD_OVR[n]*1000:.1f} mm' for n in RAD_OVR), flush=True)
        return True
    env.set_design_params = _set_design_params_ovr

# ⚠️ 9-96: Target-Pusher は目標を reward_specs に持つ（env_specs ではない）。
#   旧実装は env_specs しか見ず、TP の trace に既定の [0.8,0,0.15] を書いていた。
#   土日の再分析で「対象が目標から離れていく」ように見えた原因。
_rs = cfg.reward_specs if hasattr(cfg, 'reward_specs') else {}
# ⛔ Bug 121（11-30）: 到達（use_reach）も env は reward_specs から読む（pusher.py の step）。旧実装は use_target_reward
#   だけを見ていたので、到達の軌跡には既定の [0.8,0,0.15] が書かれていた（目標 z 0.6 の 9-370 で 450 mm と出た）。
#   既定値も env にそろえる（target_x 1.5・target_y 0・到達の target_z 0.2）
if _rs.get('use_target_reward', False) or _rs.get('use_reach', False):
    target = np.array([_rs.get('target_x', 1.5), _rs.get('target_y', 0.0),
                       _rs.get('target_z', 0.2 if _rs.get('use_reach', False) else 0.15)])
else:
    _src = cfg.env_specs
    target = np.array([_src.get('target_x', 0.8),
                       _src.get('target_y', 0.0),
                       _src.get('target_z', 0.15)])
print(f'[trace] 目標 {target.tolist()}（{"reward_specs" if (_rs.get("use_target_reward") or _rs.get("use_reach")) else "env_specs"} から）', flush=True)

# ⭐ Bug 47 / 9-142: 1 話だけでは判定しない（対照 Pusher で 1 話目 15.11 m に対し 6 話で 6.54〜15.97 m）。
#   ⛔ 9-237 で訂正: 頭の話に特別な性質は無い。どの話も初期状態のくじ（関節と箱に ±0.1）で、
#     種が run の seed に固定されているので毎回同じ順に出るだけ。⭐ **N 話すべてを使い、分布で見る。**
#   `TRACE_SKIP` は既定 0（過去の「頭 2 話を捨てた 3 話」を再現したいときだけ 2 を渡す）
N_EP = int(os.environ.get('TRACE_EPISODES', '5'))
SKIP = int(os.environ.get('TRACE_SKIP', '0'))
# ⭐ 2026-10-05（9-225）: 学習中と同じく**確率的な行動**で回す（既定は平均の行動＝評価と同じ）。
#   学習中の探索がパックに触れていたかを測るため。⚠️ 設計の行動も確率的になるので形は話ごとに変わる
STOCH = os.environ.get('TRACE_STOCHASTIC') == '1'
# ⭐ TRACE_GEAR_OVERRIDE="g1,g2,...": 実行の間だけシミュレータのギア比を差し替える（観測は変えない。原因調べ用）
_go = os.environ.get('TRACE_GEAR_OVERRIDE')
GEAR_OVR = [float(v) for v in _go.split(',')] if _go else None
# ⭐ TRACE_TORQUE_CAP="c1,c2,...": 実行の間だけトルクの上限を下げる（2026-12-14、第2層の感度。系譜 9-375）
_tc = os.environ.get('TRACE_TORQUE_CAP')
TORQUE_CAP = [float(v) if v.strip() else 0.0 for v in _tc.split(',')] if _tc else None
if TORQUE_CAP is not None and os.environ.get('CNOID_CTRL_CLIP') != '1':
    print('[trace] ⛔⛔ TRACE_TORQUE_CAP は CNOID_CTRL_CLIP=1 のときしか効かない（制御入力を ctrlrange で切らないので上限が掛からない）。止める', flush=True)
    os._exit(2)
if STOCH:
    print('[trace] ⭐ 確率的な行動で回す（学習中の探索と同じ。TRACE_STOCHASTIC=1）', flush=True)

def _cap_fromto(b):
    """body の形の線分（局所座標の始点 3 ＋ 終点 3）。カプセルは `fromto`、球は `pos` を両端に。無ければ nan"""
    g = b.geoms[0].node if getattr(b, 'geoms', None) else None
    if g is None:
        return np.full(6, np.nan)
    if g.get('fromto'):
        return np.array(g.get('fromto').split(), dtype=float)
    p = np.array((g.get('pos') or '0 0 0').split(), dtype=float)
    return np.concatenate([p, p])


names = None
bone = None
geom_size = None
eps = []          # 採用した話ごとの (xpos, xmat, cube)

for k in range(N_EP):
    state = env.reset()
    xpos, xmat, cube = [], [], []
    shape = None      # ⭐ 9-225: この話の形（ボーンと半径）
    r_tot = r_ctrl = 0.0   # ⭐ 9-225: この話の報酬の合計と、そのうち制御コストの合計
    u_abs = []             # ⭐ 9-240: 実行フェーズの step ごとの |制御入力| の最大（ctrlrange ±1 を超えるか）
    obs_pen = []           # ⭐ 2026-12-18（系譜 9-380 の ⑤）: 実行フェーズの step ごとの障害物への食い込み [m]（env の info['obstacle_pen_m']。
                           #   仮想の仕切り・太さ・途中の姿勢を env と同じ式で測った値。減点を使わない run は nan）
    tilt = []              # ⭐ 2026-12-18（系譜 9-380 の ②）: 実行フェーズの step ごとの先端の傾き [deg]（env の info['tilt_deg']。
                           #   運び始めに鉛直だった向きからの傾き。傾きの制約を使わない run は nan）。こぼれた step は info['spilled']
    spilled = False
    suc = []               # ⭐ 2026-12-18（系譜 9-380 の ①③）: 実行フェーズの step ごとに吸盤が荷物を吸っているか（env の info['suction_on']。
                           #   吸盤を使わない run は -1）
    u_vec = []             # ⭐ 9-360: 実行フェーズの step ごとの関節ごとの制御入力（トルク ＝ clip(u) × ギア比、actuators_map の順）
    gear_eff = None        # ⭐ 9-360: 実行に入った時点のシミュレータのギア比（差し替え後の値）
    init = None       # ⭐ 9-218: execution に入った瞬間（最初の step の前）の腕とパック
    for _ in range(cfg.skel_transform_nsteps + 2 + max_steps):
        in_exec = env.stage == 'execution'
        if in_exec and init is None and GEAR_OVR is not None:
            # ⭐ 2026-10-09（崩れの原因調べ）: 実行に入った瞬間に**シミュレータのギア比だけ**を差し替える。
            #   ⚠️ 方策が見る観測（設計パラメータ）は差し替えない＝「同じ指令を別のトルク倍率で打つ」試験
            _am = env._world.actuators_map
            for (_jn, _ai), _g in zip(_am.items(), GEAR_OVR):
                _ai['gear'] = float(_g)
            print(f'[trace] ⭐ ギア比を差し替えた: {[round(a["gear"],1) for a in _am.values()]}', flush=True)
        if in_exec and init is None and TORQUE_CAP is not None:
            # ⭐ 2026-12-14（系譜 9-375）: トルクの上限だけを下げる。ctrlrange を ±cap/ギア比 にし、CNOID_CTRL_CLIP=1 が u を切る
            _am = env._world.actuators_map
            if len(TORQUE_CAP) != len(_am):
                print(f'[trace] ⛔⛔ TRACE_TORQUE_CAP の数 {len(TORQUE_CAP)} が関節の数 {len(_am)} と違う。止める', flush=True)
                os._exit(2)
            for (_jn, _ai), _c in zip(_am.items(), TORQUE_CAP):
                if _c > 0:
                    _ai['ctrlrange'] = (-_c / abs(float(_ai['gear'])), _c / abs(float(_ai['gear'])))
            if k == 0:
                print('[trace] ⭐ トルクの上限を下げた（N·m ＝ ギア比 × ctrlrange の上限）: ' + ', '.join(
                    f"{_jn}: gear {float(_ai['gear']):.1f} × {max(abs(x) for x in _ai['ctrlrange']):.4f} = {abs(float(_ai['gear'])) * max(abs(x) for x in _ai['ctrlrange']):.1f}"
                    for _jn, _ai in _am.items()), flush=True)
        if in_exec and gear_eff is None:
            gear_eff = [float(a['gear']) for a in env._world.actuators_map.values()]
            if k == 0:
                # ⭐ 9-361: ギア比と、シミュレータに読み込まれた回転子の慣性（armature）を関節ごとに出す（cfg の armature_ref_gear が効いたかを確かめる）
                _arm = getattr(env._world, '_joint_armatures', {})
                print('[trace] ⭐ 実行時のギア比と回転子の慣性: ' + ', '.join(f"{jn}: gear {float(a['gear']):.1f} armature {_arm.get(jn, float('nan')):.4f}" for jn, a in env._world.actuators_map.items()), flush=True)
                # ⭐ 9-366: シミュレータに読み込まれたリンクごとの質量と重心（先端の荷物 `robot.payload_mass` が効いたかを確かめる）
                _ab = getattr(env._world, '_arm_body', None)
                if _ab is not None:
                    print('[trace] ⭐ 実行時のリンクの質量 [kg]・重心（リンク座標）: ' + ', '.join(
                        f"{_ab.link(_k).name}: {_ab.link(_k).m:.4f} c {np.round(np.asarray(_ab.link(_k).c, dtype=float), 4).tolist()}"
                        for _k in range(_ab.numLinks)), flush=True)
        if in_exec and init is None:
            try:
                _nm = [b.name for b in env.robot.bodies]
                init = (np.array([np.asarray(env._body_xpos[n], dtype=float) for n in _nm]),
                        np.array([np.asarray(env._body_xmat[n], dtype=float).reshape(3, 3) for n in _nm]),
                        np.asarray(env.get_body_com('cube'), dtype=float))
            except Exception:
                init = False
        sv = tensorfy([state])
        if agent.obs_norm is not None:
            sv = agent.normalize_observation(sv)
        with torch.no_grad():
            action = agent.policy_net.select_action(sv, mean_action=not STOCH).numpy().astype(np.float64)
        if in_exec:
            _c = np.asarray(env.action_to_control(action[:, :env.control_action_dim]), dtype=float).ravel()
            u_abs.append(float(np.abs(_c).max()))
            u_vec.append(_c)
        # ⛔ 9-246（Bug 63）: 打ち切り（truncation、max_nsteps 1000）も話の終わりにする。旧版は捨てていて、
        #   学習では 1000 step で切れる話を 1200 step まで再生していた（最後の 200 step は方策が学習していない区間）
        state, reward, term, trunc, info = env.step(action)
        done = term or trunc
        r_tot += float(reward); r_ctrl += float(info.get('reward_ctrl', 0.0))
        if in_exec:
            obs_pen.append(float(info.get('obstacle_pen_m', np.nan)))
            _t = info.get('tilt_deg')
            tilt.append(np.nan if _t is None else float(_t))
            spilled = spilled or bool(info.get('spilled', False))
            suc.append(int(info['suction_on']) if 'suction_on' in info else -1)

        if in_exec:
            if shape is None:
                # 設計フェーズが終わった時点の形態を確定させる（この話の中ではここから先は変わらない）
                # ⭐ 9-225: **話ごとに**取る。確率的な行動（TRACE_STOCHASTIC）では形が話ごとに変わるので、
                #   ⛔ 1 話目の形を全話に使うと、当たったリンクを取り違える
                shape = (np.array([np.asarray(getattr(b, 'bone_offset', [0, 0, 0]), dtype=float)
                                   for b in env.robot.bodies]),
                         # ⭐ リンク半径（カプセルの size[0]）。**貫通判定にはこれが要る**
                         #   （`check_cube_penetration.py`。軸だけでは食い込みを過小評価する）。
                         np.array([float(np.asarray(b.geoms[0].size, dtype=float).flatten()[0])
                                   if getattr(b, 'geoms', None) else np.nan
                                   for b in env.robot.bodies]),
                         # ⭐ 2026-10-09: ギア比も話ごとに（関節の無い body は nan）。形の崩れを追うため
                         np.array([float(b.joints[0].actuator.gear)
                                   if getattr(b, 'joints', None) and b.joints[0].actuator is not None else np.nan
                                   for b in env.robot.bodies]),
                         # ⭐ 2026-10-20（Bug 72）: カプセルの始点と終点（body の局所座標、XML の `fromto` そのもの）。
                         #   ⛔ ボーンだけでは**関節の後ろへのはみ出し（設計変数 `ext_start`）**が見えず、
                         #     dist の `11` が台座の球に 13 cm 食い込んでいたのを検査が 0 mm と出した。球は始点＝終点＝`pos`
                         np.array([_cap_fromto(b) for b in env.robot.bodies]))
            if names is None:
                names = [b.name for b in env.robot.bodies]
                bone, geom_size = shape[:2]
            xpos.append([np.asarray(env._body_xpos[n], dtype=float) for n in names])
            xmat.append([np.asarray(env._body_xmat[n], dtype=float).reshape(3, 3) for n in names])
            # Pusher の対象物。⚠️ **`_body_xpos` には cube が入っていない**（腕の body だけ）。
            # 静止した初期値を読み続けて「動かない cube」を記録する事故を起こしたので、
            # `probe_cube_trace.py` と同じ `get_body_com()` を使う。
            try:
                cube.append(np.asarray(env.get_body_com('cube'), dtype=float))
            except Exception:
                cube.append(np.zeros(3))
        if done:
            break
    if k >= SKIP:
        eps.append((np.array(xpos), np.array(xmat), np.array(cube), init, shape, (r_tot, r_ctrl), np.array(u_abs),
                    np.array(u_vec), gear_eff, np.array(obs_pen), np.array(tilt), spilled, np.array(suc)))
    print(f'[trace] 話 {k+1}/{N_EP}  step={len(xpos)}  '
          f'{"⭐ 採用" if k >= SKIP else "捨てる（TRACE_SKIP 指定）"}', flush=True)

assert eps, 'TRACE_EPISODES が TRACE_SKIP 以下です'

# ⭐ 下流（check_before_conclusion・check_obstacle_clearance）は単一話の配列を読むので、
#   **採用した話のうち中央値のもの**を従来のキーに入れる。1 話目は入れない。
def _score(e):
    c = e[2]
    return float(c[-1, 0] - c[0, 0]) if len(c) else 0.0
order = sorted(range(len(eps)), key=lambda i: _score(eps[i]))
rep = eps[order[len(order) // 2]]
xpos, xmat, cube = rep[:3]

# ⭐ TRACE_OUT があればそちらへ書く（run の軌跡を上書きせずに比較したいとき。
#   `probe_material_table_inert.py` が使う。2026-09-26）
out = os.environ.get('TRACE_OUT')
if out:
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
else:
    out_dir = os.path.join(restore_dir, 'trace')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'arm_trace.npz')
np.savez_compressed(out, replay_env=json.dumps(REPLAY_ENV),
                    launch_env=json.dumps(LAUNCH_ENV) if LAUNCH_ENV is not None else '',
                    body_names=np.array(names),
                    xpos=xpos, xmat=xmat,
                    bone_offset=bone, geom_size=geom_size, cube=cube, target=target,
                    # ⭐ 採用した全話の要約。量を比べるときはこちらを使う（Bug 47）
                    ep_cube_dx=np.array([_score(e) for e in eps]),
                    ep_count=len(eps), ep_skipped=SKIP,
                    # ⭐ 採用した全話の対象の軌跡（2026-10-05、系譜 9-213）。中央値の話だけでは
                    #   「動いた話でパックがどこへ行ったか」が分からない
                    ep_cubes=np.array([e[2] for e in eps], dtype=object),
                    # ⭐ 全話の腕の位置と姿勢（9-218）。「何がパックに当たったか」を話ごとに見る
                    ep_xpos=np.array([e[0] for e in eps], dtype=object),
                    ep_xmat=np.array([e[1] for e in eps], dtype=object),
                    # ⭐ 9-218: 最初の step の前の状態。置いた瞬間にリンクとパックが重なっていないかを見る
                    ep_init=np.array([e[3] for e in eps], dtype=object),
                    # ⭐ 9-225: 話ごとの形（ボーン・半径）。確率的な行動では話ごとに違う
                    ep_bone=np.array([e[4][0] if e[4] else None for e in eps], dtype=object),
                    ep_geom=np.array([e[4][1] if e[4] else None for e in eps], dtype=object),
                    ep_gear=np.array([e[4][2] if e[4] else None for e in eps], dtype=object),
                    # ⭐ Bug 72: 話ごとのカプセルの始点・終点（局所座標、(L, 6)）。`cap_fromto` は中央値の話の分
                    ep_cap=np.array([e[4][3] if e[4] else None for e in eps], dtype=object),
                    cap_fromto=rep[4][3] if rep[4] else np.zeros((0, 6)),
                    # ⭐ 9-225: 話ごとの報酬の合計と制御コストの合計（どちらが効いているかを分ける）
                    ep_reward=np.array([e[5][0] for e in eps]), ep_reward_ctrl=np.array([e[5][1] for e in eps]),
                    # ⭐ 9-240: step ごとの |制御入力| の最大。ctrlrange ±1 は Choreonoid 側で切られない
                    ep_u_abs=np.array([e[6] for e in eps], dtype=object),
                    # ⭐ 9-360: 関節ごとの制御入力（step × 関節）と、実行時のシミュレータのギア比（差し替え後）。
                    #   指令トルク ＝ clip(ep_ctrl, ctrlrange) × ep_gear_eff（CNOID_CTRL_CLIP=1 のとき）
                    ep_ctrl=np.array([e[7] for e in eps], dtype=object),
                    ep_gear_eff=np.array([e[8] for e in eps], dtype=object),
                    # ⭐ 2026-12-18（系譜 9-380 の ⑤）: step ごとの障害物への食い込み [m]（`judge_virtual_wall.py` が読む）
                    ep_obs_pen=np.array([e[9] for e in eps], dtype=object),
                    # ⭐ 2026-12-18（系譜 9-380 の ②）: step ごとの先端の傾き [deg] と、話がこぼれて終わったか（`judge_tilt_carry.py` が読む）
                    ep_tilt=np.array([e[10] for e in eps], dtype=object),
                    ep_spilled=np.array([e[11] for e in eps]),
                    # ⭐ 2026-12-18（系譜 9-380 の ①③）: step ごとに吸っているか（1/0、吸盤なしは -1。`judge_suction_carry.py` が読む）
                    ep_suction=np.array([e[12] for e in eps], dtype=object))

print(f'[trace] {restore_dir} ckpt={checkpoint}')
print(f'[trace] リンク: {names}')
print(f'[trace] 最適化後のボーン長: ' +
      ' / '.join(f'{np.linalg.norm(b):.4f}' for b in bone) +
      f'  合計 {sum(np.linalg.norm(b) for b in bone):.4f} m')
_dx = np.array([_score(e) for e in eps])
print(f'[trace] 採用 {len(eps)} 話（頭 {SKIP} 話を捨てた）  保存したのは中央値の話  実行ステップ {len(xpos)}')
print(f'[trace] 話ごとの cube 移動: {np.round(_dx, 3).tolist()}  '
      f'→ 幅 {(_dx.max()-_dx.min()):.3f} m')
print(f'[trace] → {out}')
# ⭐ 打ち切りを黙って通さない（9-137）
if len(xpos) >= max_steps:
    print(f'⛔ **{max_steps} step で打ち切られた。エピソードは終わっていない。**')
    print(f'⚠️ **この軌跡で「最終位置」「総移動量」を語ってはいけない。**'
          f' TRACE_STEPS を増やして取り直すこと（9-136 で実際に誤った）')

# ⚠️ **os._exit で落とす。** Choreonoid（Qt）のイベントループが残り、
#   出力を書き終えた後もプロセスが生き続ける。2026-09-10 の確認で
#   **9 月 4 日から 5 日 18 時間、孤児プロセスが 414 MB 抱えたまま残っていた**
#   （Bug 26 と同型。1 本あたり約 800 MB）。
#   CLAUDE.md §5-2 ⑤-3 で「結果を論じる前に再生する」を規律にしたので、
#   **これを直さないと再生のたびに漏れる。**
#   `eval_reach_hover.py` は既に同じ手当てをしている。
sys.stdout.flush()
os._exit(0)
