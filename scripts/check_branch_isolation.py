#!/usr/bin/env python3
"""main と軸6 のブランチ（feat/layer4-robotassembler）の設定が混ざっていないかを確かめる（2026-11-02、ユーザー「何回も言っているけど」）。

    python3 scripts/check_branch_isolation.py          # ⛔ が 1 つでもあれば終了コード 1
    python3 scripts/check_branch_isolation.py --reproduce   # 既知の混ざり方を人工的に作り、全部 ⛔ になるかを確かめる

混ざってはいけない 3 つの層（境界の説明・共用のファイルの一覧・チェックリストは docs/リポジトリ説明/03_環境と外部連携/mainと軸6ブランチの境界.md）:
  ① RobotAssembler の設定（部品・スケール表・部品の質量・組み方）… ブランチだけ
  ② 幾何のリンクの設定（カプセルの骨・太さ・横ずれ。khrylib/robot/xml_robot.py）… 共用。ブランチは cfg の口で足す
  ③ 物理の環境（CNOID_* の環境変数・*_phys の XML）… 共用。軸6 だけの値は環境変数の口で足し、既定では効かない

検査:
  A. ファイル: 両方にあって中身が違うファイルが、既知の一覧（KNOWN_DIFF）の外に増えていないか。ブランチだけのファイルと、
     main にあって軸6 の口を持つ共用ファイルは一覧として出す（共用のファイルを変えたら、ブランチの run にも効く）
  B. run: 軸6 の run（ブランチだけの XML か cfg を使う）は worktree で、それ以外は main で起動したか（hydra の runtime.cwd）
  C. 設定: 軸6 だけの cfg キーが軸6 以外の run の config に無いか。軸6 だけの環境変数が軸6 以外の run の launch_env に無いか。
     軸6 の run の launch_env に要るもの（REQUIRED_RA_ENV）があるか
  D. ブランチが main の今の共用コードを取り込んでいるか（取り込んでいないと、次の軸6 の run は古い共用コードで走る）
"""
import glob
import json
import os
import subprocess
import sys

import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
BRANCH = 'feat/layer4-robotassembler'
MAIN_DIR = '/userdir/StackelbergPPO'
RA_DIR = '/userdir/StackelbergPPO_ra'
# 両方にあって中身が違ってよいファイル（理由つき）。増やすときは境界の md の表にも書く
KNOWN_DIFF = {
    'khrylib/robot/xml_robot.py': '② 幾何: cfg の capsule_lateral（カプセルの横ずれを保つ）と part_mass_file（長さから部品の質量を作る）。どちらも cfg に無ければ従来どおり（系譜 9-328）',
    'scripts/demo_cnoid.sh': '見た目だけ: ra_* のタスク（部品のメッシュ。XML がブランチにしか無い）',
    'scripts/watch_midrun.sh': '見張り: RUN_FILTER で軸6 の run だけを見る（系譜 9-329）',
    'scripts/queue_postrun_replay.sh': '自動再生: 軸6 の run の一覧（系譜 9-329）',
}
# 軸6 だけが使う環境変数（main の既定では効かない）。物理のものは軸6 の run の launch_env に要る
RA_ENV = {
    'CNOID_JOINT_LIMIT_TORQUE': '③ 物理: 可動域をトルクで掛ける（Bug 85）',
    'CNOID_JOINT_LIMIT_SLACK': '③ 物理: 同上の遊び',
    'CNOID_ACT_DELAY': '③ 物理: 腕への指令の遅れ（系譜 9-332、ブランチの口）',
    'CNOID_JOINT_FRICTION': '③ 物理: 関節の摩擦（系譜 9-332、ブランチの口）',
    'CNOID_JOINT_FRICTION_VS': '③ 物理: 同上の直線部の速さ',
    'CNOID_VISUAL_RAW': '見た目だけ: 部品のメッシュを間引かず出す（画面のデモ）',
}
REQUIRED_RA_ENV = {'CNOID_JOINT_LIMIT_TORQUE'}
# 軸6 だけの環境変数を、main の run でも使ってよい cfg（理由つき）。ここに無い main の run が持てば ⛔ のまま。増やすときは境界の md の表にも書く
MAIN_OK_ENV = {
    'CNOID_JOINT_LIMIT_TORQUE': ({'quad_walk_ra'}, '四脚は軸6 の部品を近似した物理の起動行を main で使う（系譜 9-342、queue_quad_walk*.sh）。main のコードもこの環境変数を読む'),
}
# 同じく run 名で許すもの（cfg を書き戻しの run と共用していて、cfg で許すと広すぎるとき）。増やすときは境界の md の表にも書く
MAIN_OK_RUNS = {
    'CNOID_JOINT_LIMIT_TORQUE': ({'e2e_a1v_reach_p10_fl_z06_lt_vp', 'e2e_a1v_reach_p20_fl_z06_lt_vp', 'e2e_a1v_reach_p20_fl_z06_lt_s2_vp',
                                  'e2e_a1v_reach_p10_fl_z08_lt_vp', 'e2e_a1v_reach_p20_fl_z08_lt_vp', 'e2e_a1v_reach_p20_fl_z08_lt_s2_vp',
                                  'e2e_a1v_reach_p10_fl_z06_lt_wr_vp', 'e2e_a1v_reach_p20_fl_z06_lt_wr_vp', 'e2e_a1v_reach_p20_fl_z06_lt_wr_s2_vp',
                                  'e2e_a1v_reach_p20_fl_z08_lt_s2_vp_nx', 'e2e_a1v_reach_p10_fl_z06_lt_wr_vp_nx',
                                  'e2e_a1v_reach_p20_fl_z06_lt_wr_vp_nx', 'e2e_a1v_reach_p20_fl_z06_lt_wr_s2_vp_nx'}
                                 | {f'e2e_a1v_reach_p{m}_fl_z08_lt{s}_vp_nx{f}' for m in (10, 15) for s in ('', '_s2') for f in ('', '_fz')}
                                 # 12-11: ばねの箱の取り直し 6 本（系譜 9-354 読み 63。11-29 夜にユーザー「おすすめで」、Bug 115）・
                                 #   荷物の 3 段の seed 2 の 2 本（9-373 読み 71）・案 A（旋回 A→B）のスモークと cfg の確かめ・案 A の本番 4 本（読み 72）
                                 | {f'e2e_a1v_spring{k}{s}_cw1_nxagv' for k in (350, 900) for s in ('', '_s2_ws', '_s3')}
                                 | {'e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx', 'e2e_a1v_reach_p15_fl_z08_lt_s3_vp_nx_fz',
                                    'smoke_armA_p15', 'smoke_armA_p15_e11', 'smoke_armA170_p15_e11', 'smoke_armA_cfgcheck_p0', 'smoke_armA_cfgcheck_p0b', 'smoke_armA_cfgcheck_p15'}
                                 | {f'e2e_a1v_armA_p{m}_fl_vp_nxag{s}' for m in (0, 15) for s in ('', '_fz')}
                                 # 12-13: 荷物の 3 段の 15 kg の 6 本を 400 epoch へ延長（9-373 読み 73、元の launch_env をそのまま使う）と、その再開の試運転（Bug 133）
                                 | {f'e2e_a1v_reach_p15_fl_z08_lt{s}_vp_nx{f}_e400{w}' for s in ('', '_s2', '_s3') for f in ('', '_fz') for w in ('', 'w', 's')} | {'smoke_designstart_p0', 'smoke_designstart_p0_b', 'smoke_armA90_p0', 'smoke_armA90_p15', 'smoke_armA90_p0_z'} | {f'e2e_a1v_armA90_p{m}_fl_vp_nxag{x}' for m in (0, 15) for x in ('_z', '_zds', '_fz')}
                                 | {'smoke_adamwarm_p15_s2', 'smoke_adamwarm_p15_s2_b', 'smoke_adamwarm_p15_s2_c'}
                                 # 12-21 の棚卸し: 12-15 以降に main で起動した run 29 本。どれも上の系列の起動行を継ぐ（本番 17 本はキューのログに
                                 #   「launch_env.json は元と同じ」）。旋回して運ぶ seed 1（読み 76・queue_1215_armA90 / 1219）、補正後の値で学び直す（読み 78、
                                 #   queue_1220_fix_and_suction）、吸盤の試運転（読み 79）、柱越え（読み 82、queue_1221_wall）、こぼさずに運ぶ（読み 80、
                                 #   queue_1222_tilt）、ホッケーの取り直し（読み 75、queue_1217_hockey_fl。今のシステムの設定で取り直すと 12-17 にユーザーが決めた）、
                                 #   その試運転と Bug 134 のプローブ。これから起動する吸盤の本番・コンベア（queue_1223_suction）も同じ系列
                                 | {f'e2e_a1v_armA90_p0_fl_s2_vp_nxag{x}' for x in ('_z', '_zds', '_fz')}
                                 | {f'e2e_a1v_armA90_p15_{t}_fl{s}_vp_nxag{x}' for t in ('wall', 'tilt30') for s in ('', '_s2') for x in ('_z', '_fz')}
                                 | {'e2e_a1v_armA90_suc15_fl_vp_nxag_z_try30'}
                                 | {f'e2e_a1v_reach_p15_fl_z08_lt{s}_vp_nx_fix15s0_fz_e400s' for s in ('', '_s2')}
                                 | {f'hockey_fl{s}_nxag{x}' for s in ('', '_s2') for x in ('_z', '_zds', '_fz')}
                                 | {f'probe_b134_e2e_a1v_reach_p15_fl_z08_lt{s}_vp_nx' for s in ('', '_s2', '_s3')} | {'probe_b134_e2e_a1v_armA_p15_fl_vp_nxag'}
                                 | {'smoke_armA90_p15_tilt30', 'smoke_armA90_p15_tilt30_cfgtest', 'smoke_armA90_p15_wall', 'smoke_armA90_p15_wall_cfgtest',
                                    'smoke_hockey_fl_nxag', 'smoke_hockey_fl_nxag2', 'smoke_suction_p15', 'smoke_suction_p15_cfgtest'}
                                 | {f'e2e_a1v_armA90_{t}15r10_fl{s}_vp_nxag{x}' for t in ('suc', 'conv') for s in ('', '_s2') for x in ('_z', '_fz')}
                                 # 12-27: コンベアを吸盤で合格した形に固定して学ぶ 2 本（読み 91、queue_1227_conv91）。コンベアの補正なしの起動行を継ぎ、違うのは xml_name と seed だけ
                                 | {f'e2e_a1v_armA90_conv15r10_fl{s}_vp_nxag_fix79s0_fz' for s in ('', '_s2')}
                                 # 12-25 の監査: 12-22 以降の 9 本（仕切り 0.4 m の読み 83・88、こぼさずに運ぶの読み 84、読み 90 の試運転）と、起動前の読み 89 の 2 本・
                                 #   読み 90 の 8 本（1 段目は傾きの制約なし・2 段目は tilt30ft）。どれも読み 74 の 15 kg の起動行を継ぎ、違うのは仕切り・傾き・報酬の指定だけ
                                 # 12-30: コンベアの 2 段の学習 4 本（読み 93）・仕切り 0.4 m の触れたら終える報酬 2 本（読み 94）とその試運転。どれも上の系列の起動行を継ぐ
                                 | {f'e2e_a1v_armA90_conv15r10{t}_fl{s}_vp_nxag_z' for t in ('st', 'ft') for s in ('', '_s2')}
                                 | {f'e2e_a1v_armA90_p15_wall04endft_fl{s}_vp_nxag_z' for s in ('', '_s2')} | {'smoke_wall04end_s2'}
                                 | {f'e2e_a1v_armA90_p15_{t}_fl{s}_vp_nxag_z' for t in ('wall04', 'wall04top', 'wall04top10', 'wall04top10ft') for s in ('', '_s2')}  # wall04top10ft は 12-28 の読み 92（queue_1228_wall92）
                                 | {f'e2e_a1v_armA90_p15_{t}_fl{s}_vp_nxag{x}' for t in ('tilt30st', 'tilt30ft') for s in ('', '_s2') for x in ('_z', '_fz')}
                                 | {f'e2e_a1v_armA90_p15_fl_s2_vp_nxag{x}' for x in ('_z', '_fz')} | {'smoke_tilt30ft_p15'},
                                 '縦型の荷物の答え合わせ（系譜 9-370 読み 66、queue_1129_payload20.sh）は、可動域の書き戻しが荷重を受けないよう'
                                 '腕の main の run で可動域をトルクで掛けると 11-29 夜にユーザーが決めた。cfg の _pay10_fixlen は 9-366 の書き戻しの run と'
                                 '共用なので run 名で許す（12-01）。目標 z 0.8 の確かめ直しの 3 本（読み 67、queue_1202_payload_z08.sh）と、'
                                 '可動域 ±180° の取り直しの 3 本（読み 68、queue_1202_payload_wide.sh）も同じ理由（12-02）。'
                                 '後方延長を外した cfg（*_fixlen_nx）で取り直す _nx の 4 本（読み 67 の seed 1・読み 68 の 3 本）も同じ理由（12-04）'
                                 '。荷物の 3 段（系譜 9-373 の読み 70、queue_1209_payload_tiers.sh）の 8 本は読み 67 の seed 1 の _nx の起動行を継ぐので同じ理由（12-09）。読み 73 の延長 6 本（_e400）とその試運転は元の launch_env を継ぐので同じ理由（12-13）。最初から 400 epoch で取り直す 4 本（_e400s、読み 73b）も同じ（12-14）。形の学習を待たせる口の試運転 smoke_designstart_p0 は読み 72 の 0 kg の起動行を継ぐので同じ（12-14）。'
                                 '12-15 以降の運ぶ課題の変形・ホッケーの取り直し・その試運転とプローブの 29 本も、上の系列の起動行を継ぐので同じ（12-21 の棚卸し）'),
}
RA_HOOK_WORDS = ('軸6', 'ra15', 'RobotAssembler', 'robot_assembler')

bad, warn = [], []


def git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout


def code_files(lines):
    return [l for l in lines if l and not l.startswith('docs/') and not l.endswith('.md')]


def flat_keys(d):
    out = set()
    if isinstance(d, dict):
        for k, v in d.items():
            out.add(k)
            out |= flat_keys(v)
    return out


def check_run(run, cwd, cfg, le, ra_xml, ra_cfg, ra_keys):
    """1 本の run の B・C。（軸6 の run か, 見つけた問題）を返す。"""
    probs = []
    is_ra = cfg.get('xml_name') in ra_xml or cfg.get('cfg') in ra_cfg
    if is_ra:
        if cwd != RA_DIR:
            probs.append(f'B: 軸6 の run {run} が {cwd} で起動した（worktree {RA_DIR} のはず）')
        miss = REQUIRED_RA_ENV - set(le or {})
        if miss:
            probs.append(f'C: 軸6 の run {run} の launch_env に {sorted(miss)} が無い（書き戻しの可動域で学習・再生している）')
    else:
        if cwd != MAIN_DIR:
            probs.append(f'B: 軸6 でない run {run} が {cwd} で起動した（main {MAIN_DIR} のはず）')
        k = flat_keys(cfg) & ra_keys
        if k:
            probs.append(f'C: 軸6 でない run {run} の config に軸6 だけのキー {sorted(k)}')
        e = {v for v in set(le or {}) & set(RA_ENV)
             if cfg.get('cfg') not in MAIN_OK_ENV.get(v, (set(), ''))[0]
             and run not in MAIN_OK_RUNS.get(v, (set(), ''))[0]}
        if e:
            probs.append(f'C: 軸6 でない run {run} の launch_env に軸6 だけの環境変数 {sorted(e)}')
    return is_ra, probs


def reproduce():
    """既知の混ざり方を人工的に作り、check_run が全部 ⛔ を出すかを確かめる（出せない検査の ✅ は根拠にならない）。"""
    X, C, K = {'e2e_a1v_ra15'}, {'pusher_ra15'}, {'capsule_lateral', 'part_mass_file'}
    ra = {'xml_name': 'e2e_a1v_ra15', 'cfg': 'pusher_ra15'}
    mn = {'xml_name': 'e2e_b1_phys_arm171', 'cfg': 'pusher_gearonly_real'}
    qd = {'xml_name': 'quad_walk_ra235_rab2', 'cfg': 'quad_walk_ra'}
    p10 = {'xml_name': 'e2e_a1v_phys_arm171', 'cfg': 'pusher_tripo_v3_reallen_pay10_fixlen'}
    cases = [
        ('軸6 の run を main で起動した', ('r', MAIN_DIR, ra, {'CNOID_JOINT_LIMIT_TORQUE': '1'})),
        ('軸6 の run の可動域トルクが無い', ('r', RA_DIR, ra, {'CNOID_SELF_COLLISION': '1'})),
        ('main の run を worktree で起動した', ('m', RA_DIR, mn, {})),
        ('main の run に軸6 の cfg キー', ('m', MAIN_DIR, {**mn, 'robot': {'capsule_lateral': True}}, {})),
        ('main の run に軸6 の環境変数', ('m', MAIN_DIR, mn, {'CNOID_JOINT_LIMIT_TORQUE': '1'})),
        ('四脚の run に許していない軸6 の環境変数', ('m', MAIN_DIR, qd, {'CNOID_JOINT_LIMIT_TORQUE': '1', 'CNOID_ACT_DELAY': '1'})),
        ('run 名で許した 9-370 と同じ cfg の別の run に軸6 の環境変数', ('e2e_a1v_reach_vprox_p10_fl_vp', MAIN_DIR, p10, {'CNOID_JOINT_LIMIT_TORQUE': '1'})),
        ('run 名で許した 9-370 の run に許していない軸6 の環境変数', ('e2e_a1v_reach_p20_fl_z06_lt_vp', MAIN_DIR, p10, {'CNOID_JOINT_LIMIT_TORQUE': '1', 'CNOID_ACT_DELAY': '1'})),
    ]
    ok = True
    for name, (run, cwd, cfg, le) in cases:
        _, p = check_run(run, cwd, cfg, le, X, C, K)
        print(f'  {"✅ 検出" if p else "⛔ 見逃し"}: {name}  {p[:1]}')
        ok &= bool(p)
    for name, (run, cwd, cfg, le) in [('正しい軸6 の run', ('r', RA_DIR, ra, {'CNOID_JOINT_LIMIT_TORQUE': '1'})),
                                      ('正しい main の run', ('m', MAIN_DIR, mn, {'CNOID_SELF_COLLISION': '1'})),
                                      ('正しい四脚の run', ('m', MAIN_DIR, qd, {'CNOID_JOINT_LIMIT_TORQUE': '1'})),
                                      ('正しい 9-370 の run', ('e2e_a1v_reach_p10_fl_z06_lt_vp', MAIN_DIR, p10, {'CNOID_JOINT_LIMIT_TORQUE': '1'}))]:
        _, p = check_run(run, cwd, cfg, le, X, C, K)
        print(f'  {"✅ 通る" if not p else "⛔ 誤検出"}: {name}  {p[:1]}')
        ok &= not p
    print('✅ 既知の混ざり方をすべて検出した' if ok else '⛔ 検査が壊れている')
    sys.exit(0 if ok else 1)


def main():
    if '--reproduce' in sys.argv:
        reproduce()
    os.chdir(ROOT)
    if not git('rev-parse', '--verify', '--quiet', BRANCH).strip():
        print(f'⛔ ブランチ {BRANCH} が無い'); sys.exit(1)

    # ---- A. ファイル -------------------------------------------------------
    st = [l.split('\t') for l in git('diff', '--name-status', 'main', BRANCH).splitlines()]
    only_branch = code_files([p[-1] for p in st if p[0] == 'A'])
    only_main = code_files([p[-1] for p in st if p[0] == 'D'])
    differ = code_files([p[-1] for p in st if p[0].startswith('M')])
    print('【A】ファイルの境界')
    print(f'  ブランチだけ（① RobotAssembler の設定・道具）: {len(only_branch)} 本')
    for f in only_branch:
        print(f'    {f}')
    print(f'  両方にあって中身が違う: {len(differ)} 本')
    for f in differ:
        if f in KNOWN_DIFF:
            print(f'    ✅ {f} — {KNOWN_DIFF[f]}')
        else:
            print(f'    ⛔ {f} — 既知の一覧（KNOWN_DIFF）に無い。どちらが正かを決め、理由を書く')
            bad.append(f'A: 中身が違うファイルが増えた {f}')
    for f in only_main:
        if not f.startswith('scripts/check_branch_isolation'):
            warn.append(f'A: main だけにあり、ブランチへまだ取り込んでいない {f}')
    # ---- 軸6 だけの XML・cfg・cfg キー ---------------------------------------
    ra_xml = {os.path.splitext(os.path.basename(f))[0] for f in only_branch
              if f.startswith('assets/mujoco_envs/') and f.endswith('.xml')}
    ra_cfg = {os.path.splitext(os.path.basename(f))[0] for f in only_branch
              if f.startswith('design_opt/cfg/') and f.endswith('.yml')}
    main_keys = set()
    for f in glob.glob('design_opt/cfg/*.yml'):
        try:
            main_keys |= flat_keys(yaml.safe_load(open(f)))
        except Exception:
            pass
    ra_keys = set()
    for c in ra_cfg:
        ra_keys |= flat_keys(yaml.safe_load(git('show', f'{BRANCH}:design_opt/cfg/{c}.yml')))
    ra_keys -= main_keys
    print(f'\n  軸6 だけの XML {sorted(ra_xml)}・cfg {sorted(ra_cfg)}・cfg のキー {sorted(ra_keys)}')
    # 共用ファイルのうち、軸6 の語・軸6 だけの環境変数・軸6 だけの cfg キー（'キー' の形）を持つもの
    pat = '|'.join(list(RA_HOOK_WORDS) + sorted(RA_ENV) + [f"'{k}'" for k in sorted(ra_keys)])
    hooks = [f for f in code_files(git('grep', '-l', '-E', pat, 'main', '--', '*.py', '*.sh', '*.yml')
                                   .replace('main:', '').splitlines()) if not f.startswith('scripts/check_')]
    print(f'  main にあって軸6 の口を持つ共用ファイル（変えるとブランチの run にも効く）: {len(hooks)} 本')
    for f in hooks:
        print(f'    {f}')

    # ---- B・C. run ---------------------------------------------------------
    print('\n【B・C】run の境界（single_run/*/.hydra）')
    n_ra = n_main = 0
    allowed, allowed_runs = {}, {}
    for h in sorted(glob.glob('single_run/*/.hydra/hydra.yaml')):
        run = h.split('/')[1]
        try:
            cwd = yaml.safe_load(open(h))['hydra']['runtime']['cwd']
            cfg = yaml.safe_load(open(os.path.join(os.path.dirname(h), 'config.yaml'))) or {}
        except Exception as e:
            warn.append(f'B: {run} の hydra の記録が読めない（{type(e).__name__}）')
            continue
        le_p = os.path.join('single_run', run, 'launch_env.json')
        le = json.load(open(le_p)) if os.path.exists(le_p) else None
        is_ra, probs = check_run(run, cwd, cfg, le, ra_xml, ra_cfg, ra_keys)
        n_ra += is_ra
        n_main += not is_ra
        bad.extend(probs)
        for v, (cfgs, _) in MAIN_OK_ENV.items():
            if not is_ra and v in (le or {}) and cfg.get('cfg') in cfgs:
                allowed.setdefault(v, []).append(run)
        for v, (names, _) in MAIN_OK_RUNS.items():
            if not is_ra and v in (le or {}) and run in names:
                allowed_runs.setdefault(v, []).append(run)
    print(f'  軸6 の run {n_ra} 本（worktree で起動・launch_env に {sorted(REQUIRED_RA_ENV)}）・それ以外 {n_main} 本（main で起動・軸6 のキーと環境変数なし）')
    for v, runs in allowed.items():
        print(f'  ℹ️ 許した例外 {v}: main の run {len(runs)} 本（cfg {sorted(MAIN_OK_ENV[v][0])}。{MAIN_OK_ENV[v][1]}）{runs}')
    for v, runs in allowed_runs.items():
        print(f'  ℹ️ 許した例外 {v}: main の run {len(runs)} 本（run 名で。{MAIN_OK_RUNS[v][1]}）{runs}')

    # ---- D. 共用コードの取り込み ---------------------------------------------
    print('\n【D】ブランチが main の共用コードを取り込んでいるか')
    behind = code_files(git('diff', '--name-only', f'{BRANCH}...main').splitlines())
    if behind:
        print(f'  ⚠️ main で変わってブランチにまだ無い共用コード {len(behind)} 本（次の軸6 の run の前に worktree で git merge main）:')
        for f in behind:
            print(f'    {f}')
        warn.append(f'D: ブランチが main の共用コード {len(behind)} 本を取り込んでいない')
    else:
        print('  ✅ 取り込み済み（main の共用コードはブランチと同じ）')

    print('\n========================================================')
    for w in warn:
        print(f'⚠️ {w}')
    for b in bad:
        print(f'⛔ {b}')
    if bad:
        print(f'⛔ 混ざっている疑い {len(bad)} 件'); sys.exit(1)
    print('✅ main と軸6 のブランチは混ざっていない（A〜C）。' + ('⚠️ は上のとおり' if warn else ''))


if __name__ == '__main__':
    main()
