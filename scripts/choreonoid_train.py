#!/usr/bin/env python3
"""
Entry point for training inside Choreonoid.

ChoreonoidEnv requires WorldItem / AISTSimulatorItem, which need the Qt
application context.  Run this script via choreonoid --no-window:

  USE_CHOREONOID=1 OMP_NUM_THREADS=1 \
    choreonoid --no-window --python scripts/choreonoid_train.py cfg=pusher

Hydra overrides (cfg=..., etc.) are passed as positional args by choreonoid
and appear in sys.argv after this script's path.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('USE_CHOREONOID', '1')

# choreonoid --python does not populate sys.argv with script arguments.
# Recover them from /proc/self/cmdline: everything after "--python <script>" is
# passed to Hydra as overrides.
with open('/proc/self/cmdline', 'rb') as _f:
    _cmdline = [a.decode(errors='replace') for a in _f.read().split(b'\x00') if a]
try:
    _python_idx = _cmdline.index('--python')
    _script = _cmdline[_python_idx + 1]
    sys.argv = [_script] + _cmdline[_python_idx + 2:]
except (ValueError, IndexError):
    pass

# ⭐ 系譜 9-236: 物理に効く環境変数を run のフォルダへ書き残す。
#   ⛔ 環境変数は .hydra に残らず、再生で渡し忘れて別の物理で測った（9-229 の訂正）。
#   ⭐ record_arm_trace.py がこのファイルを読んで同じ環境で再生する。
PHYSICS_ENV = ('CNOID_SELF_COLLISION', 'CNOID_CULLING_DEPTH', 'CNOID_CTRL_CLIP', 'CNOID_HINGE_DAMP_TORQUE', 'CNOID_JOINT_MAX_VEL', 'CNOID_JOINT_MAX_VEL_STRICT', 'CNOID_TICK_SYNC', 'CNOID_FRICTION', 'CNOID_MATERIAL_TABLE',
               'CNOID_RESTITUTION', 'HOCKEY_WALL_RESTITUTION', 'HOCKEY_ARM_BLOCK', 'ARM_SWEEP_OFF',
               'CNOID_SUBSTEPS',   # ⭐ 10-27 Bug 82: 刻みも物理（無いと 0.002 s で学習した run を 0.01 s で再生する）
               'CNOID_JOINT_LIMIT_TORQUE', 'CNOID_JOINT_LIMIT_SLACK',   # ⭐ 10-29 Bug 85（系譜 9-329）: 可動域の掛け方も物理（無いと軸6 の run を書き戻しで再生する）
               'CNOID_ACT_DELAY', 'CNOID_JOINT_FRICTION', 'CNOID_JOINT_FRICTION_VS',   # ⭐ 11-02 系譜 9-332: 軸6 の指令の遅れと関節の摩擦も物理（ブランチの口。無いと遅れ・摩擦なしで再生する）
               'CNOID_FLOOR_BODY',   # ⭐ 11-08 Bug 100: 床の大きさも物理（無いと広い床で学習した四脚を 10 m 四方の床で再生する）
               'CNOID_TORQUE_SPEED',   # ⭐ 11-08 系譜 9-342: モータのトルクと速さの特性も物理
               'CNOID_JOINT_MAX_VEL_PRETICK', 'CNOID_CAPSULE_INERTIA_ROT',   # ⭐ 11-16 Bug 106・107（系譜 9-350）: 速度の上限の掛け方とカプセルの慣性の向き
               'CNOID_CUBE_SPRING_K', 'CNOID_CUBE_SPRING_AXIS',   # ⭐ 11-19 系譜 9-354: 箱を引き戻すばねとその向き（無いとばね無しで再生する）
               'CNOID_PIPE_WALL', 'CNOID_PIPE_RHO',   # ⭐ 11-27 系譜 9-362: カプセルの密度をいまの半径から薄肉パイプで計算する（無いと XML の固定の密度で再生する）
               'CNOID_JOINT_MAX_VEL_GEAR_REF',   # ⭐ 11-28 系譜 9-367: 速度の上限を減速比に反比例（無いと全関節 3.1416 で再生する）
               'CNOID_SELF_CONTACT_CAPS')   # ⭐ 12-04 Bug 128: 自分のリンクどうしの初期接触の門を本当のカプセルで測る（下で既定 1）
# ⭐ 12-04 Bug 128（ユーザー「旗を既定で有効にする」）: Bug 72 の直し `init_self_contact_caps` は既定が無効で、
#   旗を写し忘れた荷物のキューで穴が開き直した。学習の起動では既定で有効にし、launch_env.json に残す。
#   ⭐ 過去の run の launch_env には無いので、再生は今までどおり無効のまま（学習時と同じ環境）。
#   ⚠️ 門そのものは `init_self_contact=true` のときだけ働く（そちらの既定は変えていない）。止めるときは CNOID_SELF_CONTACT_CAPS=0
os.environ.setdefault('CNOID_SELF_CONTACT_CAPS', '1')
_rd = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('hydra.run.dir=')), None)
if _rd:
    import json
    os.makedirs(_rd, exist_ok=True)
    with open(os.path.join(_rd, 'launch_env.json'), 'w') as _f:
        json.dump({k: os.environ[k] for k in PHYSICS_ENV if k in os.environ}, _f, ensure_ascii=False, indent=1)

from design_opt.train import main
main()

# choreonoid は --python スクリプト終了後も Qt イベントループが残り続け、プロセスが
# 終了しないことがある（eval_cross_env.py / eval_cnoid_visual.py と同根の問題）。
# 学習完了後に SIGABRT で落ちて呼び出し元（run_2axis_mvp.sh の set -e 等）に
# 偽の失敗として伝播するのを防ぐため、明示的に正常終了させる。
os._exit(0)
