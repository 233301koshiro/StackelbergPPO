"""
Choreonoid の GUI ビューアでポリシーを再生するスクリプト。

使い方:
  vglrun choreonoid --python scripts/eval_cnoid_viewer.py -- \
      --restore_dir single_run/pusher_cnoid

  または（VGL なし・X11 ディスプレイあり）:
  choreonoid --python scripts/eval_cnoid_viewer.py -- \
      --restore_dir single_run/pusher_cnoid

オプション:
  --restore_dir   学習ディレクトリ（必須）
  --epoch         使用するチェックポイント（デフォルト: best）
  --fps           再生フレームレート（デフォルト: 25）
  --episodes      繰り返しエピソード数（デフォルト: 3、0 で無限ループ）
"""

import sys, os, time, argparse

# GUI モードでは Python stdout が Choreonoid の Message View に行き端末に出ない。
# ファイルにもリダイレクトしてデバッグを容易にする。
_log_path = os.environ.get('VIEWER_LOG', '/tmp/cnoid_viewer.log')
_log_file = open(_log_path, 'w', buffering=1)
class _Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, data):
        for s in self.streams:
            try: s.write(data); s.flush()
            except Exception: pass
    def flush(self):
        for s in self.streams:
            try: s.flush()
            except Exception: pass
sys.stdout = _Tee(sys.__stdout__, _log_file)
sys.stderr = _Tee(sys.__stderr__, _log_file)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['USE_CHOREONOID'] = '1'

# ⭐ 系譜 9-236: 学習時の物理の環境変数を run のフォルダから読む（record_arm_trace.py と同じ）。手で渡した値は上書きしない
# ⛔ Bug 127（12-02）: **khrylib・design_opt を import する前に**入れる。mujoco_env_choreonoid.py は物理の環境変数の多く
#   （CNOID_TICK_SYNC・CTRL_CLIP・JOINT_MAX_VEL*・PRETICK・CAPSULE_INERTIA_ROT など）を import の時点で読む。
#   旧版は import の後に入れていたので、実行時に読む 2 つ（CULLING_DEPTH・SELF_COLLISION）しか効かず、
#   tick の同期も切れて毎回違う動きになった（水平の押しの長腕で箱の移動 −0.70〜−1.90 m、trace は +0.89 m）
import json as _json
_le = os.path.join(os.environ.get('VIEWER_RESTORE_DIR', ''), 'launch_env.json')
if os.path.exists(_le):
    for _k, _v in _json.load(open(_le)).items():
        if _k not in os.environ:
            os.environ[_k] = _v
        elif os.environ[_k] != _v:
            print(f'[viewer] ⚠️ {_k}: 学習時 {_v} ／ 再生 {os.environ[_k]}（手で渡した値を使う）', flush=True)
    print(f'[viewer] ⭐ 学習時の環境で再生: {_json.load(open(_le))}', flush=True)
else:
    print('[viewer] ⚠️ launch_env.json が無い（9-236 より前の run）。物理の環境変数は手で渡したものだけ', flush=True)

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf
import cnoid.IRSLUtil as IU
try:
    from cnoid.Base import MessageView as _MV
    def _msg(text): _MV.instance.putln(text)
except Exception:
    def _msg(text): pass

from khrylib.utils import *
from design_opt.utils.config import Config
from design_opt.agents.genesis_agent import BodyGenAgent, tensorfy
from design_opt.utils.tools import set_global_seed

# ---- 引数: 環境変数から取得（choreonoid は sys.argv を渡さないため）-------
# 例: VIEWER_RESTORE_DIR=single_run/pusher_cnoid VIEWER_FPS=25 choreonoid --python ...
restore_dir = os.environ.get('VIEWER_RESTORE_DIR', '')
if not restore_dir:
    print('[viewer] ERROR: VIEWER_RESTORE_DIR を設定してください')
    import os as _os; _os._exit(1)

class args:
    restore_dir = os.environ.get('VIEWER_RESTORE_DIR', '')
    epoch       = os.environ.get('VIEWER_EPOCH', 'best')
    fps         = int(os.environ.get('VIEWER_FPS', '25'))
    episodes    = int(os.environ.get('VIEWER_EPISODES', '3'))
    # ⭐ デモ用（2026-10-05）。既定 0 なので従来どおり
    start_delay  = float(os.environ.get('VIEWER_START_DELAY', '0'))    # 起動してから再生を始めるまで [s]（録画のウィンドウを選ぶ時間）
    design_pause = float(os.environ.get('VIEWER_DESIGN_PAUSE', '0'))   # 形態が変わるたびに止める [s]（形が育つ様子を見せる）
    # 頭の話を早送りで流してから見せる（既定 0）。⛔ 「読み込み直後の話は当てにならない」は誤り（系譜 9-237）。初期状態のくじが毎回同じ順に出るだけ
    warmup       = int(os.environ.get('VIEWER_WARMUP', '0'))

# ⭐ Bug 127（12-02）: 物理の環境変数が効いたかを、env のモジュールが読んだ値で確かめる（読む順番を戻したら ⛔ が出る）
_env_mod = sys.modules.get('khrylib.rl.envs.common.mujoco_env_choreonoid')
if _env_mod is not None:
    _chk = {'CNOID_TICK_SYNC': '_TICK_SYNC', 'CNOID_CTRL_CLIP': '_CTRL_CLIP', 'CNOID_JOINT_MAX_VEL_STRICT': '_JOINT_MAX_VEL_STRICT',
            'CNOID_JOINT_MAX_VEL_PRETICK': '_JOINT_MAX_VEL_PRETICK', 'CNOID_CAPSULE_INERTIA_ROT': '_CAPSULE_INERTIA_ROT'}
    _bad = [k for k, a in _chk.items() if bool(os.environ.get(k)) != bool(getattr(_env_mod, a, None))]
    print(f'[viewer] ⛔⛔ 物理の環境変数がモジュールに届いていない: {_bad}（学習と違う物理で再生する）' if _bad else
          f'[viewer] ⭐ 物理の環境変数がモジュールに届いた: ' + ', '.join(f'{k}={bool(os.environ.get(k))}' for k in _chk), flush=True)
else:
    print('[viewer] ⚠️ mujoco_env_choreonoid が読み込まれていない（物理の環境変数を確かめられない）', flush=True)

step_interval = 1.0 / args.fps

# ---- 設定読み込み -------------------------------------------------------
project_path = os.getcwd()
train_cfg_path = os.path.join(project_path, args.restore_dir, '.hydra', 'config.yaml')
FLAGS = OmegaConf.create(yaml.safe_load(open(train_cfg_path)))
cfg = Config(FLAGS, project_path, args.restore_dir)
cfg.restore_dir = args.restore_dir
# 転用起動 run の再評価時に転用フィルタが残ると重みが読み込まれない（Bug 10）。
cfg.control_prior = False
cfg.morph_prior = False

dtype = torch.float64
torch.set_default_dtype(dtype)
device = torch.device('cpu')
set_global_seed(cfg.seed)

epoch = int(args.epoch) if isinstance(args.epoch, str) and args.epoch.isnumeric() else args.epoch

# ---- エージェント読み込み -----------------------------------------------
print(f'[viewer] チェックポイント読み込み: {args.restore_dir}  epoch={epoch}')
agent = BodyGenAgent(cfg=cfg, dtype=dtype, device=device,
                     seed=cfg.seed, num_threads=1, training=False, checkpoint=epoch)
env   = agent.env
policy = agent.policy_net
policy.eval()
if agent.obs_norm is not None:
    agent.obs_norm.eval()
    agent.obs_norm.to(device)

print(f'[viewer] ロボット形態: {[b.name for b in env.robot.bodies]}')
print(f'[viewer] {args.fps} fps で再生開始  （Ctrl+C で停止）')
print()

# ⭐ 最初のカメラ（2026-10-05、デモ用）: VIEWER_CAMERA=視点x,y,z,注視点x,y,z。
#   ⚠️ `viewAll` は床全体に合わせて腕が小さく映るので使わない。指定が無ければ Choreonoid の既定のまま
_cam = os.environ.get('VIEWER_CAMERA')
if _cam:
    try:
        from cnoid.Base import SceneView
        v = [float(x) for x in _cam.split(',')]
        eye, ctr = np.array(v[:3]), np.array(v[3:6])
        SceneView.instance.sceneWidget.setCameraPosition(eye, (ctr - eye) / np.linalg.norm(ctr - eye),
                                                         np.array([0.0, 0.0, 1.0]))
        print(f'[viewer] カメラ: 視点 {eye.tolist()} → 注視点 {ctr.tolist()}')
    except Exception as e:
        print(f'[viewer] ⚠️ カメラを設定できない（既定のまま）: {e!r}')

# ⭐ 先端の荷物を画面に描く（2026-12-02、デモ用、ユーザー「choreonoidでやるのは難しいの？」→ B 案）。
#   物理の荷物は cfg の robot.payload_mass で、先端のリンクのカプセルの端に置いた点の質量（xml_robot._sync_inertial）。形が無いので
#   画面では見えない。ここでは mp4（render_arm_video.py --payload）と同じく、先端から真下へ糸を垂らし、鋼の立方体
#   （1 辺は密度 7850 kg/m³ から。20 kg で 137 mm）を毎コマその位置へ動かす。
#   **見た目だけ**: 物体は RootItem 直下の SceneItem に置き、シミュレーションの世界（WorldItem）にも body の定義にも入れない
#   （body を足すと状態の並びが変わりうる。mujoco_env_choreonoid.py の目標の印の注記）。糸はいつも鉛直で、箱は振れない。
#   VIEWER_PAYLOAD=<kg> で上書き、0 で描かない。VIEWER_PAYLOAD_STRING=<m> で糸の長さ（既定 0.10、mp4 と同じ）
_pay_kg = float(os.environ.get('VIEWER_PAYLOAD', (getattr(cfg, 'robot_cfg', None) or {}).get('payload_mass', 0) or 0))
_pay = None
if _pay_kg > 0:
    try:
        import cnoid.Util as _U
        from cnoid.Base import SceneItem as _SceneItem, RootItem as _RootItem
        _side = (_pay_kg / 7850.0) ** (1.0 / 3.0)
        _str_len = float(os.environ.get('VIEWER_PAYLOAD_STRING', '0.10'))
        _mg = _U.MeshGenerator()

        def _sg_shape(mesh, rgb):
            sh = _U.SgShape()
            sh.setMesh(mesh)
            sh.getOrCreateMaterial().setDiffuseColor(np.array(rgb, dtype=float))
            return sh

        _box_tf = _U.SgPosTransform()
        _box_tf.addChild(_sg_shape(_mg.generateBox(np.array([_side] * 3)), [0.36, 0.39, 0.42]))
        _str_tf = _U.SgPosTransform()
        _str_tf.addChild(_sg_shape(_mg.generateBox(np.array([0.006, 0.006, _str_len])), [0.15, 0.15, 0.15]))
        # 「20 kg」の字: 箱のカメラ側（−y）の面のすぐ外に置く
        _txt = _U.SgText()
        _txt.text = f'{_pay_kg:g} kg'
        _txt.textHeight = 0.17 * _side   # ⚠️ 字の幅は描画の環境で違う（実機の画面は仮想画面より約 1.8 倍広い）。実機で面に収まる大きさ
        _txt.color = np.array([1.0, 1.0, 1.0])
        _txt_tf = _U.SgPosTransform()
        # SgText は局所の xy 平面に +z を向いて描かれる → x 軸まわりに +90° 回して −y（カメラ側）へ向け、字の上を +z にする
        _txt_tf.setRotation(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]))
        _txt_tf.addChild(_txt)
        _pay_item = _SceneItem()
        _pay_item.setName(f'荷物 {_pay_kg:g} kg（見た目だけ）')
        for _n in (_str_tf, _box_tf, _txt_tf):
            _pay_item.topNode.addChild(_n)
        _RootItem.instance.addChildItem(_pay_item)
        _pay_item.setChecked(True)
        _pay = (_box_tf, _str_tf, _txt_tf, _side, _str_len)
        print(f'[viewer] ⭐ 荷物 {_pay_kg:g} kg を描く（見た目だけ）: 立方体の 1 辺 {_side*1000:.0f} mm、糸 {_str_len*1000:.0f} mm', flush=True)
    except Exception as e:
        print(f'[viewer] ⚠️ 荷物を描けない（物理はそのまま）: {e!r}', flush=True)


def _payload_point():
    """物理の荷物の点（先端のリンクのカプセルの終点、世界座標）。record_arm_trace.py の _cap_fromto・mp4 と同じ点"""
    last = env.robot.bodies[-1]
    pos, mat = env._body_xpos.get(last.name), env._body_xmat.get(last.name)
    g = last.geoms[0].node if getattr(last, 'geoms', None) else None
    if pos is None or mat is None or g is None or not g.get('fromto'):
        return np.asarray(env._arm_tip_pos, dtype=float)
    end_local = np.array(g.get('fromto').split(), dtype=float)[3:]
    return np.asarray(pos, dtype=float) + np.asarray(mat, dtype=float).reshape(3, 3) @ end_local


def _update_payload():
    if _pay is None:
        return
    box_tf, str_tf, txt_tf, side, L = _pay
    try:
        tip = _payload_point()
    except Exception:
        return
    if not np.all(np.isfinite(tip)):
        return
    box_c = tip - np.array([0.0, 0.0, L + side / 2])
    str_tf.setTranslation(tip - np.array([0.0, 0.0, L / 2]))
    box_tf.setTranslation(box_c)
    txt_tf.setTranslation(box_c + np.array([-0.39 * side, -(side / 2 + 0.002), -0.08 * side]))   # 字の原点は左端・下寄りなので、左下へずらして面の中央に（実機の画面で合わせた）
    for n in (str_tf, box_tf, txt_tf):
        n.notifyUpdate()


def _say(text):
    """ターミナルと Choreonoid のメッセージ欄の両方に出す。"""
    print(text, flush=True)
    _msg(text)


def _wait(sec):
    """画面を止めずに待つ（Qt のイベントを回し続ける）。"""
    t_end = time.time() + sec
    while time.time() < t_end:
        IU.processEvent()
        time.sleep(0.03)


# ⭐ 何を見ているかを言葉で出すための準備（2026-10-05、デモ用）
_rs = cfg.reward_specs or {}
_is_reach = bool(_rs.get('use_reach', False))
_tsrc = _rs if (_rs.get('use_target_reward', False) or _is_reach) else cfg.env_specs
_target = np.array([_tsrc.get('target_x', 0.8), _tsrc.get('target_y', 0.0), _tsrc.get('target_z', 0.15)])
_has_target = _is_reach or bool(_rs.get('use_target_reward', False))
_task = 'Reach（先端を目標へ）' if _is_reach else ('Target-Pusher（箱を目標へ）' if _rs.get('use_target_reward') else 'Pusher（箱を押す）')


def _lengths():
    """いまのリンク長 [m]（取り付け用の球は除く）。"""
    return [float(np.linalg.norm(b.bone_offset)) for b in env.robot.bodies[1:]
            if getattr(b, 'bone_offset', None) is not None]


def _fmt(ls):
    return ' / '.join(f'{x:.2f}' for x in ls)


if args.start_delay > 0:
    _say(f'[デモ] {args.restore_dir}  タスク: {_task}')
    _say(f'[デモ] {args.start_delay:.0f} 秒後に再生を始めます（録画するウィンドウを選んでください）')
    for _k in range(int(args.start_delay), 0, -1):
        if _k <= 5 or _k % 5 == 0:
            _say(f'[デモ] あと {_k} 秒')
        _wait(1.0)

# ---- 再生ループ ----------------------------------------------------------
ep = 0
try:
    while args.episodes == 0 or ep < args.episodes + args.warmup:
        warm = ep < args.warmup
        state = env.reset()
        step  = 0
        design_steps = 0
        sketch_len = _lengths()
        _say('=' * 50)
        _say(f'[デモ] 第 {ep + 1} 話  タスク: {_task}' + ('  ⏩ 早送り（VIEWER_WARMUP）' if warm else ''))
        _say(f'[デモ] 描いた形（初期）のリンク長 [m]: {_fmt(sketch_len)}')
        _say('[デモ] 形態変化を始めます（Leader が形を決めます）')
        exec_steps = 0
        total_reward = 0.0
        cube_start_x = None
        cube_end_x   = None

        while True:
            # ネットワーク推論
            state_var = tensorfy([state])
            if agent.obs_norm is not None:
                state_var = agent.normalize_observation(state_var)
            with torch.no_grad():
                action = policy.select_action(state_var, mean_action=True).numpy().astype(np.float64)

            # シミュレーション 1 ステップ
            next_state, reward, term, trunc, info = env.step(action)

            # GUI 更新：processEvent() でシーンビューを描画
            _update_payload()
            IU.processEvent()

            if info.get('stage') == 'skeleton_transform':
                # 骨格（リンクの本数）を決める段。本研究ではスケッチのまま固定（fix_skeleton）なので形は変わらない
                _say('[デモ] 骨格（リンクの本数）はスケッチのまま固定します')
                if args.design_pause > 0 and not warm:
                    _wait(args.design_pause)
            elif info.get('stage') != 'execution':
                design_steps += 1
                _say(f'[デモ] 形態変化 {design_steps} 回目  リンク長 [m]: {_fmt(_lengths())}')
                if args.design_pause > 0 and not warm:
                    _wait(args.design_pause)
            elif exec_steps == 0:
                now = _lengths()
                _say('[デモ] 形態変化が完了しました。実行に移ります（Follower が関節を動かします）')
                _say('[デモ] リンク長 [m]  描いた形 → 学習後: '
                     + '  '.join(f'{a:.2f}→{b:.2f}' for a, b in zip(sketch_len, now)))
                if args.design_pause > 0 and not warm:
                    _wait(args.design_pause * 2)

            if info.get('stage') == 'execution':
                total_reward += reward
                exec_steps += 1
                cube_pos = env.get_body_com('cube')
                if cube_start_x is None:
                    cube_start_x = cube_pos[0]
                cube_end_x = cube_pos[0]
                # 実行フェーズのみスリープ（形態変換フェーズは速送り）
                if not warm:
                    time.sleep(step_interval)
                # ⭐ 確かめる用（2026-12-02）: VIEWER_SNAPSHOT=<接頭辞> で、実行の 1・250・500・1000 step の画面を png に保存する
                #   （Xvfb の上で回すと、画面を出さずに見た目を確かめられる）
                _snap = os.environ.get('VIEWER_SNAPSHOT')
                if _snap and exec_steps in (1, 250, 500, 1000):
                    try:
                        # ⚠️ SceneWidget.getImage() は QImage を Python へ渡せない（TypeError）ので、X の画面ごと ffmpeg で撮る
                        import subprocess as _sp
                        _p = f'{_snap}_ep{ep + 1}_s{exec_steps}.png'
                        _sp.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'x11grab', '-i', os.environ.get('DISPLAY', ':0'),
                                 '-frames:v', '1', _p], check=True, timeout=20)
                        print(f'[viewer] 画面を保存: {_p}' + (f'  荷物の点 {np.round(_payload_point(), 3).tolist()}'
                              f'  先端（報酬の点） {np.round(np.asarray(env._arm_tip_pos), 3).tolist()}' if _pay is not None else ''),
                              flush=True)
                    except Exception as e:
                        print(f'[viewer] ⚠️ 画面を保存できない: {e!r}', flush=True)
                if exec_steps % 250 == 0:
                    if _is_reach:
                        _d = float(np.linalg.norm(np.asarray(env._arm_tip_pos) - _target)) * 1000
                        _say(f'[デモ] 実行中 {exec_steps} step  先端と目標の距離 {_d:.0f} mm')
                    else:
                        _say(f'[デモ] 実行中 {exec_steps} step  箱の移動 {cube_end_x - cube_start_x:.2f} m'
                             + (f'  目標まで {float(np.linalg.norm(np.asarray(cube_pos)[:2] - _target[:2])):.2f} m'
                                if _has_target else ''))

            done = term or trunc
            step += 1

            if done:
                break
            state = next_state

        ep += 1
        pushed = (cube_end_x - cube_start_x) if (cube_start_x is not None and cube_end_x is not None) else 0.0
        term_reason = 'truncation(max steps)' if trunc else 'termination(fallen/NaN)'
        line1 = (f'[viewer] Ep {ep}: reward={total_reward:.1f}  実行ステップ={exec_steps}  '
                 f'cube移動={pushed:.3f}m  終了={term_reason}')
        line2 = f'         bodies({len(env.robot.bodies)}体)={[b.name for b in env.robot.bodies]}'
        print(line1)
        print(line2)
        print('-' * 70)
        _msg('-' * 50)
        _msg(line1)
        _msg(line2)
        _say(f'[デモ] 第 {ep} 話の終わり')
        if args.design_pause > 0 and not warm:
            _wait(args.design_pause * 2)

except KeyboardInterrupt:
    print('\n[viewer] 停止しました')

env.close()

# choreonoid は --python スクリプト終了後も Qt イベントループが残り続け、プロセスが
# 終了しないことがある（eval_cross_env.py / eval_cnoid_visual.py と同根の問題）。
os._exit(0)
