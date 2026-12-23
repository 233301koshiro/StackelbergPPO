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

# ⭐ 見た目だけの物（どれも**見た目だけ**。RootItem 直下の SceneItem に置き、シミュレーションの世界〔WorldItem〕にも body の定義にも入れない。
#   body を足すと状態の並びが変わりうる〔mujoco_env_choreonoid.py の目標の印の注記〕。物理・報酬・判定は何も変わらない）
#   - 2026-12-02: 先端の荷物（ユーザー「choreonoidでやるのは難しいの？」→ B 案）
#   - 2026-12-23: 運ぶ課題の仮想の物（金曜のミーティングのデモ用、ユーザー「choreonoidで見せる用の質量を持たない障害物や見せかけの荷物」。
#     系譜 9-380 の 4 つの課題は、仕切り・水・吸盤を体の外の仮想として env の中の計算だけで持つので、画面には何も映らない。
#     映らないままだと、仕切りを突き抜けた run も「タスクできてる」に見える。だから食い込み・こぼれ・吸ったかを env の info から読んで色で出す）
#     ・仮想の仕切り（reward_specs.virtual_obstacles）: 半透明の青い板。食い込んでいる step は赤、食い込んだ後のその話は橙。最大の食い込みを字で
#     ・こぼさずに運ぶ（reward_specs.tilt_max_deg）: 荷物を「15 kg の水を入れた内径 30 cm の円筒の容器」（系譜 9-380 の θ = 30° の根拠）で描き、
#       先端のリンクの向き（env の傾きの基準 _tilt_u）と一緒に傾ける。傾きが θ を超えたら（info の spilled）水を赤に。⚠️ 水面は容器と一緒に傾けて描く（揺れも描かない）
#     ・吸盤（reward_specs.suction_pick）: 荷物を吸う点 P(t) に置き、吸った後（info の suction_on）は先端に付ける。P が動くならコンベアの台も描く
#     ・VIEWER_AB=1（demo_cnoid.sh の旋回の運搬）: 出発の先端の位置に青い球と「A」、目標に「B」
_rs0 = cfg.reward_specs or {}
_suc_cfg = _rs0.get('suction_pick') is not None
_tilt_max = _rs0.get('tilt_max_deg')
_vobs = [np.asarray(list(v), dtype=float) for v in (_rs0.get('virtual_obstacles') or [])]
_pay_default = (getattr(cfg, 'robot_cfg', None) or {}).get('payload_mass', 0) or 0
if _suc_cfg and not _pay_default:
    _pay_default = _rs0.get('suction_mass', 0) or 0       # 吸盤の荷物は先端の点の質量ではなく、吸った時に足す（env の _suction_*）
_pay_kg = float(os.environ.get('VIEWER_PAYLOAD', _pay_default))
_pay_mode = 'suction' if _suc_cfg else ('tilt' if _tilt_max is not None else 'cube')
_R_FACE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # x 軸まわりに +90°: SgText を −y（カメラ側）へ向ける／円柱の軸 y を z へ
_vis = {'spilled': False, 'pen_max': 0.0, 'pen_said': False, 'a_set': False}   # 話ごとに戻す

try:
    import cnoid.Util as _U
    from cnoid.Base import SceneItem as _SceneItem, RootItem as _RootItem
    _mg = _U.MeshGenerator()
    _VIS_OK = True
except Exception as e:
    print(f'[viewer] ⚠️ 見た目だけの物を描けない（物理はそのまま）: {e!r}', flush=True)
    _VIS_OK = False


def _sg_shape(mesh, rgb, transparency=0.0):
    sh = _U.SgShape()
    sh.setMesh(mesh)
    m = sh.getOrCreateMaterial()
    m.setDiffuseColor(np.array(rgb, dtype=float))
    if transparency > 0:
        try:
            m.setTransparency(float(transparency))
        except Exception:
            pass
    return sh


def _set_color(sh, rgb):
    m = sh.getOrCreateMaterial()
    m.setDiffuseColor(np.array(rgb, dtype=float))
    try:
        m.notifyUpdate()
    except Exception:
        pass
    sh.notifyUpdate()


def _ascii(text):
    """⛔ 2026-12-23: SgText に日本語（ASCII の外の字）を渡すと、描く時に Choreonoid が落ちる（Segmentation fault。「仮想」で再現、「15 kg」は描ける）。
    画面の中の字は英数字だけにし、日本語の説明はメッセージ欄とターミナル（_say）に出す。° も外の字なので deg と書く"""
    return text.encode('ascii', 'replace').decode('ascii')


def _sg_text(text, height, rgb=(1.0, 1.0, 1.0)):
    t = _U.SgText()
    t.text = _ascii(text)
    t.textHeight = height
    t.color = np.array(rgb, dtype=float)
    tf = _U.SgPosTransform()
    tf.setRotation(_R_FACE)
    tf.addChild(t)
    return tf, t


def _add_item(name, nodes):
    it = _SceneItem()
    it.setName(name)
    for n in nodes:
        it.topNode.addChild(n)
    _RootItem.instance.addChildItem(it)
    it.setChecked(True)
    return it


def _rot_z_to(u):
    """z 軸を単位ベクトル u へ向ける最小の回転（容器を先端の向きに合わせて傾ける）"""
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)
    v = np.cross([0.0, 0.0, 1.0], u)
    c = float(u[2])
    if c < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


# ---- 先端の荷物 ----------------------------------------------------------------------------------------
#   物理の荷物は cfg の robot.payload_mass で、先端のリンクのカプセルの端に置いた点の質量（xml_robot._sync_inertial）。形が無いので
#   画面では見えない。cube（既定）は mp4（render_arm_video.py --payload）と同じく、先端から真下へ糸を垂らし、鋼の立方体
#   （1 辺は密度 7850 kg/m³ から。20 kg で 137 mm）を毎コマその位置へ動かす。糸はいつも鉛直で、箱は振れない。
#   VIEWER_PAYLOAD=<kg> で上書き、0 で描かない。VIEWER_PAYLOAD_STRING=<m> で糸の長さ（既定 0.10、mp4 と同じ）
_pay = None
if _VIS_OK and _pay_kg > 0:
    try:
        _side = (_pay_kg / 7850.0) ** (1.0 / 3.0)
        if _pay_mode == 'tilt':
            _cr, _ch = 0.15, 0.30                                  # 内径 30 cm・高さ 30 cm（系譜 9-380 の θ の根拠）
            _wh = _pay_kg / (1000.0 * np.pi * _cr ** 2)            # 水深（15 kg で 0.212 m）
            _glass_tf = _U.SgPosTransform()
            _glass_tf.addChild(_sg_shape(_mg.generateCylinder(_cr + 0.006, _ch), [0.85, 0.9, 0.95], 0.65))
            _water_sh = _sg_shape(_mg.generateCylinder(_cr, _wh), [0.15, 0.45, 0.95], 0.15)
            _water_tf = _U.SgPosTransform()
            _water_tf.addChild(_water_sh)
            _txt_tf, _txt = _sg_text(f'water {_pay_kg:g} kg', 0.06, (1.0, 1.0, 1.0))
            _add_item(f'水の容器 {_pay_kg:g} kg（見た目だけ）', [_glass_tf, _water_tf, _txt_tf])
            _pay = dict(mode='tilt', glass=_glass_tf, water=_water_tf, water_sh=_water_sh, txt_tf=_txt_tf, txt=_txt,
                        cr=_cr, ch=_ch, wh=_wh)
            print(f'[viewer] ⭐ 荷物を水の容器で描く（見た目だけ）: 内径 {2*_cr*100:.0f} cm・高さ {_ch*100:.0f} cm・水深 {_wh*100:.1f} cm、'
                  f'傾き {_tilt_max}° を超えたら水を赤に', flush=True)
        else:
            _str_len = 0.0 if _pay_mode == 'suction' else float(os.environ.get('VIEWER_PAYLOAD_STRING', '0.10'))
            _box_sh = _sg_shape(_mg.generateBox(np.array([_side] * 3)), [0.36, 0.39, 0.42])
            _box_tf = _U.SgPosTransform()
            _box_tf.addChild(_box_sh)
            _str_tf = _U.SgPosTransform()
            if _str_len > 0:
                _str_tf.addChild(_sg_shape(_mg.generateBox(np.array([0.006, 0.006, _str_len])), [0.15, 0.15, 0.15]))
            # 「20 kg」の字: 箱のカメラ側（−y）の面のすぐ外に置く
            # ⚠️ 字の幅は描画の環境で違う（実機の画面は仮想画面より約 1.8 倍広い）。実機で面に収まる大きさ
            _txt_tf, _txt = _sg_text(f'{_pay_kg:g} kg', 0.17 * _side)
            _add_item(f'荷物 {_pay_kg:g} kg（見た目だけ）', [_str_tf, _box_tf, _txt_tf])
            _pay = dict(mode=_pay_mode, box=_box_tf, box_sh=_box_sh, str=_str_tf, txt_tf=_txt_tf, side=_side, L=_str_len)
            print(f'[viewer] ⭐ 荷物 {_pay_kg:g} kg を描く（見た目だけ）: 立方体の 1 辺 {_side*1000:.0f} mm、'
                  + ('吸う点 P に置き、吸ったら先端に付ける' if _pay_mode == 'suction' else f'糸 {_str_len*1000:.0f} mm'), flush=True)
    except Exception as e:
        print(f'[viewer] ⚠️ 荷物を描けない（物理はそのまま）: {e!r}', flush=True)
        _pay = None

# ---- 仮想の仕切り・コンベアの台・A と B の印 -------------------------------------------------------------
_obs_vis = []          # (変換, 形)
_obs_txt = None
if _VIS_OK and _vobs:
    try:
        _nodes = []
        for _v in _vobs:
            _lo, _hi = _v[:3], _v[3:]
            _tf = _U.SgPosTransform()
            _tf.setTranslation((_lo + _hi) / 2)
            _sh = _sg_shape(_mg.generateBox(_hi - _lo), [0.45, 0.7, 0.95], 0.45)
            _tf.addChild(_sh)
            _obs_vis.append((_tf, _sh))
            _nodes.append(_tf)
        _lo0, _hi0 = _vobs[0][:3], _vobs[0][3:]
        _obs_txt_tf, _obs_txt = _sg_text(f'virtual wall  h {_hi0[2]:.1f} m', 0.07, (1.0, 1.0, 1.0))
        _obs_txt_tf.setTranslation(np.array([_lo0[0] + 0.05, _lo0[1] - 0.01, _hi0[2] + 0.04]))   # 仕切りの上の縁のすぐ上、カメラ側
        _nodes.append(_obs_txt_tf)
        _add_item('仮想の仕切り（見た目だけ。物理には無い）', _nodes)
        print(f'[viewer] ⭐ 仮想の仕切りを描く（見た目だけ）: {[v.tolist() for v in _vobs]}。食い込んだ step は赤', flush=True)
    except Exception as e:
        print(f'[viewer] ⚠️ 仮想の仕切りを描けない: {e!r}', flush=True)
        _obs_vis, _obs_txt = [], None

if _VIS_OK and _suc_cfg and any(float(x) != 0.0 for x in (_rs0.get('suction_pick_vel') or [0, 0, 0])):
    try:
        _p0 = np.asarray(list(_rs0.get('suction_pick')), dtype=float)
        _vv = np.asarray(list(_rs0.get('suction_pick_vel')), dtype=float)
        _uu = _vv / np.linalg.norm(_vv)
        _side_c = (max(_pay_kg, 1e-6) / 7850.0) ** (1.0 / 3.0)
        _belt_len, _belt_th = 1.5, 0.04
        _belt_c = _p0 + _uu * (_belt_len / 2 - 0.25) - np.array([0.0, 0.0, _side_c + _belt_th / 2])   # 荷物の上面が P（箱の底が台の上面）
        _belt_tf = _U.SgPosTransform()
        _belt_tf.setTranslation(_belt_c)
        _belt_tf.setRotation(np.array([[_uu[0], -_uu[1], 0.0], [_uu[1], _uu[0], 0.0], [0.0, 0.0, 1.0]]))
        _belt_tf.addChild(_sg_shape(_mg.generateBox(np.array([_belt_len, 0.35, _belt_th])), [0.22, 0.22, 0.25]))
        _add_item('コンベアの台（見た目だけ）', [_belt_tf])
        print(f'[viewer] ⭐ コンベアの台を描く（見た目だけ）: 向き {np.round(_uu, 3).tolist()}・長さ {_belt_len} m', flush=True)
    except Exception as e:
        print(f'[viewer] ⚠️ コンベアの台を描けない: {e!r}', flush=True)

# 吸盤の荷物を置く台（見た目だけ）: 止まった P なら箱の下に床からの台と「A」の字、動く P ならコンベアの台の両端に脚
if _VIS_OK and _suc_cfg:
    try:
        _p0 = np.asarray(list(_rs0.get('suction_pick')), dtype=float)
        _side_c = (max(_pay_kg, 1e-6) / 7850.0) ** (1.0 / 3.0)
        _vv = np.asarray(list(_rs0.get('suction_pick_vel') or [0, 0, 0]), dtype=float)
        _nodes = []
        if not np.any(_vv != 0.0):
            _ped_top = _p0[2] - _side_c                       # 箱の底
            if _ped_top > 0.01:
                _ped_tf = _U.SgPosTransform()
                _ped_tf.setTranslation(np.array([_p0[0], _p0[1], _ped_top / 2]))
                _ped_tf.addChild(_sg_shape(_mg.generateBox(np.array([0.22, 0.22, _ped_top])), [0.8, 0.8, 0.78]))
                _nodes.append(_ped_tf)
            _pa_tf, _ = _sg_text('A', 0.14, (0.55, 0.8, 1.0))
            _pa_tf.setTranslation(_p0 + np.array([0.08, -0.02, 0.04]))
            _nodes.append(_pa_tf)
        else:
            _uu = _vv / np.linalg.norm(_vv)
            _belt_bot = _p0[2] - _side_c - 0.04
            for _e in (-0.2, 1.2):                            # コンベアの台（長さ 1.5 m、P0 の 0.25 m 手前から）の両端の少し内側
                _leg_tf = _U.SgPosTransform()
                _leg_tf.setTranslation(np.array([_p0[0] + _uu[0] * _e, _p0[1] + _uu[1] * _e, _belt_bot / 2]))
                _leg_tf.addChild(_sg_shape(_mg.generateBox(np.array([0.06, 0.3, _belt_bot])), [0.35, 0.35, 0.38]))
                _leg_tf.setRotation(np.array([[_uu[0], -_uu[1], 0.0], [_uu[1], _uu[0], 0.0], [0.0, 0.0, 1.0]]))
                _nodes.append(_leg_tf)
        if _nodes:
            _add_item('荷物を置く台（見た目だけ）', _nodes)
    except Exception as e:
        print(f'[viewer] ⚠️ 荷物を置く台を描けない: {e!r}', flush=True)

_a_tf = None
if _VIS_OK and os.environ.get('VIEWER_AB') == '1':
    try:
        _tg = _rs0 if _rs0.get('use_reach', False) else cfg.env_specs
        _B = np.array([_tg.get('target_x', 0.8), _tg.get('target_y', 0.0), _tg.get('target_z', 0.15)], dtype=float)
        _b_tf, _ = _sg_text('B', 0.14, (1.0, 0.62, 0.0))
        _b_tf.setTranslation(_B + np.array([0.05, -0.02, 0.04]))
        _nodes = [_b_tf]
        if not _suc_cfg:                                       # 吸盤の課題は出発が B・吸う点が A（荷物の箱が印になる）
            _a_tf = _U.SgPosTransform()
            _a_tf.addChild(_sg_shape(_mg.generateSphere(0.035), [0.15, 0.45, 0.95]))
            _a_txt_tf, _ = _sg_text('A', 0.14, (0.55, 0.8, 1.0))
            _a_txt_tf.setTranslation(np.array([0.05, -0.02, 0.04]))
            _a_tf.addChild(_a_txt_tf)
            _a_tf.setTranslation(np.array([0.0, 0.0, -10.0]))   # 出発の位置が決まるまで床の下に隠す
            _nodes.append(_a_tf)
        _add_item('A と B の印（見た目だけ）', _nodes)
    except Exception as e:
        print(f'[viewer] ⚠️ A と B の印を描けない: {e!r}', flush=True)
        _a_tf = None


def _payload_point():
    """物理の荷物の点（先端のリンクのカプセルの終点、世界座標）。record_arm_trace.py の _cap_fromto・mp4 と同じ点"""
    last = env.robot.bodies[-1]
    pos, mat = env._body_xpos.get(last.name), env._body_xmat.get(last.name)
    g = last.geoms[0].node if getattr(last, 'geoms', None) else None
    if pos is None or mat is None or g is None or not g.get('fromto'):
        return np.asarray(env._arm_tip_pos, dtype=float)
    end_local = np.array(g.get('fromto').split(), dtype=float)[3:]
    return np.asarray(pos, dtype=float) + np.asarray(mat, dtype=float).reshape(3, 3) @ end_local


def _vis_new_episode():
    _vis.update(spilled=False, pen_max=0.0, pen_said=False, a_set=False)
    if _pay is not None and _pay['mode'] == 'tilt':
        _set_color(_pay['water_sh'], [0.15, 0.45, 0.95])
    for _tf, _sh in _obs_vis:
        _set_color(_sh, [0.45, 0.7, 0.95])
    if _obs_txt is not None:
        _obs_txt.text = _ascii(f'virtual wall  h {_vobs[0][5]:.1f} m')
        _obs_txt.notifyUpdate()


def _update_payload(info=None):
    info = info or {}
    if _pay is None:
        return
    try:
        tip = _payload_point()
    except Exception:
        return
    if not np.all(np.isfinite(tip)):
        return
    mode = _pay['mode']
    if mode == 'tilt':
        u = getattr(env, '_tilt_u', None)
        try:
            up = env._tilt_tip_R() @ u if u is not None else np.array([0.0, 0.0, 1.0])
        except Exception:
            up = np.array([0.0, 0.0, 1.0])
        R = _rot_z_to(up) @ _R_FACE                         # 円柱の軸（y）を up へ
        up = up / np.linalg.norm(up)
        ch, wh, cr = _pay['ch'], _pay['wh'], _pay['cr']
        _pay['glass'].setRotation(R)
        _pay['glass'].setTranslation(tip - up * (ch / 2))   # 容器の上の縁の中心を先端に（先端が縁を持つ）
        _pay['water'].setRotation(R)
        _pay['water'].setTranslation(tip - up * (ch - wh / 2))
        tilt = info.get('tilt_deg')
        if info.get('spilled') and not _vis['spilled']:
            _vis['spilled'] = True
            _set_color(_pay['water_sh'], [0.9, 0.12, 0.1])
        _pay['txt'].text = _ascii(f'water {_pay_kg:g} kg' + (f'  tilt {tilt:.0f} deg' if tilt is not None else '')
                                  + ('  SPILLED' if _vis['spilled'] else ''))
        _pay['txt'].notifyUpdate()
        _pay['txt_tf'].setTranslation(tip - up * (ch / 2) + np.array([-cr, -(cr + 0.02), -0.02]))
        for n in (_pay['glass'], _pay['water'], _pay['txt_tf']):
            n.notifyUpdate()
        return
    side, L = _pay['side'], _pay['L']
    if mode == 'suction' and not getattr(env, '_suction_on', False):
        try:
            top = np.asarray(env._suction_P(), dtype=float)   # まだ吸っていない: 箱の上面の中心が吸う点 P(t)
        except Exception:
            top = tip
    elif mode == 'suction':
        top = np.asarray(env._arm_tip_pos, dtype=float)       # 吸った: 箱の上面を先端（吸う条件を測る点）に付ける
    else:
        top = tip - np.array([0.0, 0.0, L])
    box_c = top - np.array([0.0, 0.0, side / 2])
    if L > 0:
        _pay['str'].setTranslation(tip - np.array([0.0, 0.0, L / 2]))
    _pay['box'].setTranslation(box_c)
    _pay['txt_tf'].setTranslation(box_c + np.array([-0.39 * side, -(side / 2 + 0.002), -0.08 * side]))   # 字の原点は左端・下寄りなので、左下へずらして面の中央に（実機の画面で合わせた）
    for n in (_pay['str'], _pay['box'], _pay['txt_tf']):
        n.notifyUpdate()


def _update_task_vis(info, exec_steps):
    """仮想の仕切りの色と字、A の印（実行の段の最初の step の先端）"""
    if _a_tf is not None and not _vis['a_set'] and info.get('stage') == 'execution':
        _a_tf.setTranslation(np.asarray(env._arm_tip_pos, dtype=float))
        _a_tf.notifyUpdate()
        _vis['a_set'] = True
    if not _obs_vis:
        return
    pen = info.get('obstacle_pen_m')
    if pen is None:
        return
    pen = float(pen)
    if pen > 0.0:
        _vis['pen_max'] = max(_vis['pen_max'], pen)
    for _tf, _sh in _obs_vis:
        _set_color(_sh, [0.9, 0.12, 0.1] if pen > 0.0 else ([1.0, 0.6, 0.25] if _vis['pen_max'] > 0 else [0.45, 0.7, 0.95]))
    if _obs_txt is not None:
        _obs_txt.text = _ascii(f'virtual wall  h {_vobs[0][5]:.1f} m'
                               + (f'  penetration max {_vis["pen_max"]*1000:.0f} mm' if _vis['pen_max'] > 0 else ''))
        _obs_txt.notifyUpdate()


def _vis_status():
    """250 step ごとの字に足す: 仕切りの食い込み・傾き・吸ったか"""
    s = ''
    if _obs_vis:
        s += f'  仕切りへの食い込み 最大 {_vis["pen_max"]*1000:.0f} mm'
    if _pay is not None and _pay['mode'] == 'tilt':
        s += '  こぼれた' if _vis['spilled'] else '  こぼれていない'
    if _suc_cfg:
        s += '  吸った' if getattr(env, '_suction_on', False) else '  まだ吸っていない'
    return s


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
# ⭐ 2026-12-23: 運ぶ課題（系譜 9-373・9-380）の呼び名。到達の報酬で動くので上では Reach になる
if _suc_cfg:
    _task = '吸盤で取りに行って運ぶ' + ('（動くコンベアから拾う）' if any(float(x) != 0.0 for x in (_rs.get('suction_pick_vel') or [0, 0, 0])) else '')
elif _tilt_max is not None:
    _task = f'こぼさずに運ぶ（傾き {_tilt_max:g}° まで）'
elif _vobs:
    _task = f'仮想の仕切り（高さ {_vobs[0][5]:.1f} m）を越えて運ぶ'
elif os.environ.get('VIEWER_AB') == '1':
    _task = f'荷物 {_pay_kg:g} kg を A から B へ運ぶ'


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
        _vis_new_episode()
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
            _update_payload(info)
            _update_task_vis(info, exec_steps)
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
                # VIEWER_SNAPSHOT_STEPS=1,8,250 で撮る step を変える（2026-12-23。仕切りへの食い込みは最初の 5〜12 step）
                _snap_at = [int(x) for x in os.environ.get('VIEWER_SNAPSHOT_STEPS', '1,250,500,1000').split(',') if x.strip()]
                if _snap and exec_steps in _snap_at:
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
                        _say(f'[デモ] 実行中 {exec_steps} step  先端と目標の距離 {_d:.0f} mm' + _vis_status())
                    else:
                        _say(f'[デモ] 実行中 {exec_steps} step  箱の移動 {cube_end_x - cube_start_x:.2f} m'
                             + (f'  目標まで {float(np.linalg.norm(np.asarray(cube_pos)[:2] - _target[:2])):.2f} m'
                                if _has_target else ''))

            # ⭐ 2026-12-23: 仮想の物で起きたことを言葉でも出す（こぼれたら話はそこで終わるので、少し止めて見せる）
            if info.get('stage') == 'execution':
                if _obs_vis and _vis['pen_max'] > 0 and not _vis['pen_said']:
                    _say(f'[デモ] 実行中 {exec_steps} step  仮想の仕切りに食い込んだ（判定では食い込み 0 mm を超えたら不合格）')
                    _vis['pen_said'] = True
                if info.get('spilled'):
                    _say(f'[デモ] 実行中 {exec_steps} step  こぼれた: 傾き {info.get("tilt_deg") or 0:.0f}° ＞ {_tilt_max:g}°（ここで話が終わる）')
                    if not warm:
                        _wait(2.0)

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
        if _is_reach and exec_steps > 0:
            _d = float(np.linalg.norm(np.asarray(env._arm_tip_pos) - _target)) * 1000
            _say(f'[デモ] 最後の先端と目標の距離 {_d:.0f} mm' + _vis_status())
        _say(f'[デモ] 第 {ep} 話の終わり')
        if args.design_pause > 0 and not warm:
            _wait(args.design_pause * 2)

except KeyboardInterrupt:
    print('\n[viewer] 停止しました')

env.close()

# choreonoid は --python スクリプト終了後も Qt イベントループが残り続け、プロセスが
# 終了しないことがある（eval_cross_env.py / eval_cnoid_visual.py と同根の問題）。
os._exit(0)
