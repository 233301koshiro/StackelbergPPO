import os
import math
import pickle
import time
from khrylib.utils import *
from khrylib.utils.torch import *
from khrylib.rl.agents import AgentPPO
from torch.utils.tensorboard import SummaryWriter
from design_opt.utils.stackelberg import *
from design_opt.envs import env_dict
from design_opt.models.bodygen_policy import BodyGenPolicy
from design_opt.models.bodygen_critic import BodyGenValue
from design_opt.utils.logger import LoggerRLV1
from design_opt.utils.tools import TrajBatchDisc, EpisodeBatchPlanner
import multiprocessing
from khrylib.rl.core.running_norm import RunningNorm
from torch.optim.lr_scheduler import LambdaLR
from design_opt.models.parameter_manager import ParameterManager
try:
    import wandb
except Exception:
    wandb = None

        
def tensorfy(np_list, device=torch.device('cpu')):
    if isinstance(np_list[0], list):
        return [[torch.tensor(x).to(device) if i <= 1 or i == 4 or i >= 7 else x for i, x in enumerate(y)] for y in np_list]
    else:
        return [torch.tensor(y).to(device) for y in np_list]


def _state_to_cpu(obj):
    """オプティマイザの state_dict の中のテンソルを CPU へ写す（Bug 133。読み込みでは load_state_dict が重みの device へ戻す）"""
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_state_to_cpu(v) for v in obj)
    return obj


class BodyGenAgent(AgentPPO):

    def __init__(self, cfg, dtype, device, seed, num_threads, training=True, checkpoint=0):
        self.cfg = cfg
        self.training = training
        self.device = device
        self.loss_iter = 0
        self._adam_warmup_left = 0   # Bug 133: 学習率 0 で Adam の m・v だけをためる残りの epoch 数
        self._ret_norm_calib_pending = False   # Bug 133: 最初のバッチで収益の正規化の物差しを推定する
        # ⭐ 研究方針「形の補正は、制御が描いた形を使いこなしてから始める」（2026-12-14、系譜 9-373）:
        #   design_start_epoch（その epoch まで）・design_start_ctrl_std（制御の行動の標準偏差がその値以下になるまで）は
        #   形（Leader）の方策を更新しない。形の価値関数は更新する。どちらも 0（既定）なら最初から更新する＝今までと同じ
        self._design_started = not (int(getattr(self.cfg, 'design_start_epoch', 0)) > 0
                                    or float(getattr(self.cfg, 'design_start_ctrl_std', 0.0)) > 0.0)
        self._design_frozen = False
        self._resume_epoch = 0
        self.setup_env()
        self.env.seed(seed)
        self.setup_logger()
        self.setup_policy()
        self.setup_value()
        self.setup_optimizer()
        self.para_mgr = ParameterManager(self.cfg)
        if self.cfg.norm_return:
            self.design_ret_norm = RunningNorm(1, demean=self.cfg.planner_demean, clip=False)
            self.control_ret_norm = RunningNorm(1, demean=False, clip=False)
            self.ret_norm = RunningNorm(1, demean=False, clip=False)
        else:
            self.design_ret_norm = self.control_ret_norm = self.ret_norm = None
        if cfg.uni_obs_norm:
            self.obs_norm = RunningNorm(self.state_dim).to(self.device)
        else:
            self.obs_norm = None
        if checkpoint != 0:
            self.load_checkpoint(checkpoint)
        self.leader_step = self.cfg.skel_transform_nsteps + 1
        self.damping = self.cfg.lamda
        
        super().__init__(env=self.env, dtype=dtype, device=device, running_state=self.running_state,
                         custom_reward=None, logger_cls=LoggerRLV1, traj_cls=TrajBatchDisc, num_threads=num_threads,
                         policy_net=self.policy_net, value_net=self.value_net,
                         optimizer_policy=self.optimizer_policy, optimizer_value=self.optimizer_value, opt_num_epochs=cfg.num_optim_epoch,
                         gamma=cfg.gamma, tau=cfg.tau, clip_epsilon=cfg.clip_epsilon,
                         policy_grad_clip=[(self.policy_net.parameters(), 40)],
                         use_mini_batch=cfg.mini_batch_size < cfg.min_batch_size, mini_batch_size=cfg.mini_batch_size)

        # 永続ワーカープロセスによる並列サンプリング（Choreonoid / MuJoCo 共通）
        self._worker_pool = None
        if num_threads > 1 and training:
            project_path = cfg.project_path
            if os.environ.get('USE_CHOREONOID', '0') == '1':
                from design_opt.utils.worker_pool import ChoreonoidWorkerPool
                self._worker_pool = ChoreonoidWorkerPool(num_threads, cfg, project_path)
            else:
                from design_opt.utils.mujoco_worker_pool import MujocoWorkerPool
                self._worker_pool = MujocoWorkerPool(num_threads, cfg, project_path)

    ## Setting Ups        
    def setup_env(self):
        env_class = env_dict[self.cfg.env_name]
        self.env = env = env_class(self.cfg, self)
        self.attr_fixed_dim = env.attr_fixed_dim
        self.attr_design_dim = env.attr_design_dim
        self.sim_obs_dim = env.sim_obs_dim
        self.state_dim = self.attr_fixed_dim + self.sim_obs_dim + self.attr_design_dim
        self.control_action_dim = env.control_action_dim
        self.skel_num_action = env.skel_num_action
        self.action_dim = self.control_action_dim + self.attr_design_dim
        self.running_state = None
        
    def setup_logger(self):
        cfg = self.cfg
        self.tb_logger = SummaryWriter(cfg.tb_dir) if self.training else None
        self.logger = create_logger(os.path.join(cfg.log_dir, f'log_{"train" if self.training else "eval"}.txt'), file_handle=True)
        # ⭐ Bug 141（2027-01-02 に直した）: 始まりが −1000 だと、点が一度も −1000 を超えない学習で best.p が保存されない。
        #   −1000 を一度でも超えた run の最後の best は、この値によらず同じ
        self.best_rewards = float('-inf')
        self.save_best_flag = False
        
    def setup_policy(self):
        cfg = self.cfg
        self.policy_net = BodyGenPolicy(cfg.policy_specs, self)
        # ⭐ Bug 134（2026-12-14）: 学習前の形の方策は小さいが 0 でない平均を出し、属性変換の 5 段で積み上がって
        #   描いた形からずれた形で始まる（旋回 90° の 0 kg でギア比 93・125・133・132）。design_zero_init=1 で最後の層を 0 にし、
        #   最初の形の平均をちょうど描いた形にする（ゆらぎ attr_action_log_std は残る）。checkpoint を読むときは上書きされる。既定 0 で今までと同じ
        if int(getattr(cfg, 'design_zero_init', 0)):
            with torch.no_grad():
                self.policy_net.attr_action_mean.weight.zero_()
                self.policy_net.attr_action_mean.bias.zero_()
            print(f'[agent] ⭐ 形の方策の最後の層（attr_action_mean {tuple(self.policy_net.attr_action_mean.weight.shape)}）を 0 で初期化した: 最初の形の平均は描いた形（Bug 134）', flush=True)
        to_device(self.device, self.policy_net)
        self.ep_planner = EpisodeBatchPlanner(m=self.cfg.stack_follower_steps, n=self.cfg.num_optim_epoch, pad_value=-1, shuffle_episode=True)
        
    def setup_value(self):
        cfg = self.cfg
        self.value_net = BodyGenValue(cfg.value_specs, self)
        to_device(self.device, self.value_net)
        
    def setup_optimizer(self):
        cfg = self.cfg
        # policy optimizer
        if cfg.policy_optimizer == 'Adam':
            self.optimizer_policy = torch.optim.Adam(self.policy_net.parameters(), lr=cfg.policy_lr, weight_decay=cfg.policy_weightdecay)
        else:
            self.optimizer_policy = torch.optim.SGD(self.policy_net.parameters(), lr=cfg.policy_lr, momentum=cfg.policy_momentum, weight_decay=cfg.policy_weightdecay)
        # value optimizer
        if cfg.value_optimizer == 'Adam':
            self.optimizer_value = torch.optim.Adam(self.value_net.parameters(), lr=cfg.value_lr, weight_decay=cfg.value_weightdecay)
        else:
            self.optimizer_value = torch.optim.SGD(self.value_net.parameters(), lr=cfg.value_lr, momentum=cfg.value_momentum, weight_decay=cfg.value_weightdecay)
        # learning rate decay
        if self.cfg.lr_decay:
            self.scheduler_policy = LambdaLR(self.optimizer_policy, lr_lambda=lambda epoch: 1 - epoch / self.cfg.max_epoch_num)
            self.scheduler_value = LambdaLR(self.optimizer_value, lr_lambda=lambda epoch: 1 - epoch / self.cfg.max_epoch_num)
        else:
            self.scheduler_policy = None
            self.scheduler_value = None

    ## Sampling
    def sample(self, min_batch_size, mean_action=False, render=False, nthreads=None):
        if nthreads is None:
            nthreads = self.num_threads
        t_start = time.time()

        to_test(*self.sample_modules)
        if self.cfg.uni_obs_norm:
            self.obs_norm.eval()
            self.obs_norm.to('cpu')

        # Choreonoid マルチワーカー: spawn + 永続プロセス方式
        if self._worker_pool is not None and not render:
            with to_cpu(*self.sample_modules):
                with torch.no_grad():
                    traj_batch, logger = self._worker_pool.sample(
                        min_batch_size=min_batch_size,
                        mean_action=mean_action,
                        policy_net=self.policy_net,
                        obs_norm=self.obs_norm,
                        traj_cls=self.traj_cls,
                        logger_cls=self.logger_cls,
                        logger_kwargs=self.logger_kwargs,
                    )
            logger.sample_time = time.time() - t_start
            return traj_batch, logger

        # シングルスレッド or MuJoCo の従来パス
        with to_cpu(*self.sample_modules):
            with torch.no_grad():
                thread_batch_size = int(math.floor(min_batch_size / nthreads))
                queue = multiprocessing.Queue()
                memories = [None] * nthreads
                loggers  = [None] * nthreads
                for i in range(nthreads - 1):
                    worker_args = (i + 1, queue, thread_batch_size, mean_action, render)
                    worker = multiprocessing.Process(target=self.sample_worker, args=worker_args)
                    worker.start()
                memories[0], loggers[0] = self.sample_worker(0, None, thread_batch_size, mean_action, render)

                for i in range(nthreads - 1):
                    pid, worker_memory, worker_logger = queue.get()
                    memories[pid] = worker_memory
                    loggers[pid] = worker_logger
                traj_batch = self.traj_cls(memories)
                logger = self.logger_cls.merge(loggers, **self.logger_kwargs)

        logger.sample_time = time.time() - t_start
        return traj_batch, logger

    ## Per worker sampling
    def sample_worker(self, pid, queue, min_batch_size, mean_action, render):
        ## make seed for the worker
        if pid > 0:
            torch.manual_seed(torch.randint(0, 5000, (1,)) * pid)
            if hasattr(self.env, 'np_random'):
                self.env.np_random.seed(self.env.np_random.randint(5000) * pid)
        
        memory = Memory()
        logger = self.logger_cls(**self.logger_kwargs)

        while logger.num_steps < min_batch_size:
            state = self.env.reset()
            logger.start_episode(self.env)
            episode_reward = 0.0
            while True:
                state_var = tensorfy([state])
                
                ## do obs norm (none-updated)
                if self.cfg.uni_obs_norm:
                    state_var = self.normalize_observation(state_var)

                use_mean_action = mean_action or torch.bernoulli(torch.tensor([1 - self.noise_rate])).item()
                action = self.policy_net.select_action(state_var, use_mean_action).numpy().astype(np.float64)
                next_state, env_reward, termination, truncation, info = self.env.step(action)
                reward = env_reward
                c_reward = info.get('reward_ctrl', 0)
                # add end reward
                if self.end_reward and info.get('end', False):
                    reward += self.env.end_reward
                    
                if info['stage'] == 'execution':
                    reward += self.cfg.reward_shift 
                
                # logging
                logger.step(self.env, env_reward, c_reward, info.get('reward_breakdown', np.array([0.0, 0.0])), info)

                done = (termination or truncation)
                exp = 1 - use_mean_action
                
                memory.push(state, action, termination, done, next_state, reward, exp, c_reward)
                episode_reward += reward
                if done:
                    episode_reward = 0.0
                    break
                state = next_state
                
            logger.end_episode(self.env)
        logger.end_sampling()

        if queue is not None:
            queue.put([pid, memory, logger])
        else:
            return memory, logger

    def optimize(self, epoch):
        info = self.optimize_policy(epoch)
        if self.scheduler_policy is not None:
            self.scheduler_policy.step()
        if self.scheduler_value is not None:
            self.scheduler_value.step()
        self.log_optimize_policy(epoch, info)

    def optimize_policy(self, epoch):

        """generate multiple trajectories that reach the minimum batch_size"""
        t0 = time.time()
        batch, log = self.sample(self.cfg.min_batch_size)

        """update networks"""
        t1 = time.time()
        self._design_frozen = not self._update_design_started(epoch)

        if self._adam_warmup_left > 0:
            # ⭐ Bug 133: 空の Adam の最初の歩幅（学習率いっぱい）で終盤の方策が崩れるのを避ける。学習率 0 なら重みは動かず、m・v だけがたまる
            opts = [o for o in (self.optimizer_policy, self.optimizer_value) if isinstance(o, torch.optim.Adam)]
            saved_lr = [[g['lr'] for g in o.param_groups] for o in opts]
            for o in opts:
                for g in o.param_groups:
                    g['lr'] = 0.0
            self.logger.info(f'⭐ Adam の m・v だけをためる（学習率 0、重みは動かさない）: epoch {epoch}（残り {self._adam_warmup_left} epoch、Bug 133）')
            try:
                log_stackel = self.update_params(batch)
            finally:
                for o, lrs in zip(opts, saved_lr):
                    for g, lr in zip(o.param_groups, lrs):
                        g['lr'] = lr
            self._adam_warmup_left -= 1
        else:
            log_stackel = self.update_params(batch)
        t2 = time.time()

        """evaluate policy"""
        _, log_eval = self.sample(self.cfg.eval_batch_size, mean_action=True)
        print("Evaluation: ", [self.env.robot.bodies[i] for i in range(len(self.env.robot.bodies))])
        t3 = time.time()

        info = {
            'log': log, 'log_eval': log_eval, 'log_stackel': log_stackel, 'T_sample': t1 - t0, 'T_update': t2 - t1, 'T_eval': t3 - t2, 'T_total': t3 - t0
        }
        return info
        
    def _update_design_started(self, epoch):
        """形の学習を始めてよいか（一度始めたら戻さない）。始めていない epoch は理由をログに出す（Bug 37: 効いたことを出力に）"""
        if self._design_started:
            return True
        n0 = int(getattr(self.cfg, 'design_start_epoch', 0))
        s0 = float(getattr(self.cfg, 'design_start_ctrl_std', 0.0))
        std = float(self.policy_net.control_action_log_std.detach().exp().max().cpu())
        ok = (epoch >= n0) and (s0 <= 0.0 or std <= s0)
        if ok:
            self._design_started = True
            self.logger.info(f'⭐ 形の学習を始める: epoch {epoch}・制御の標準偏差 {std:.4f}（決まり: epoch ≥ {n0}・標準偏差 ≤ {s0:g}、研究方針 12-14）')
        else:
            self.logger.info(f'⭐ 形の学習を待つ（形の方策は更新しない、価値は更新する）: epoch {epoch}・制御の標準偏差 {std:.4f}（決まり: epoch ≥ {n0}・標準偏差 ≤ {s0:g}）')
        return ok

    def _calibrate_ret_norm(self, states, next_states, rewards, next_terminations, next_dones,
                            design_masks, control_masks, next_design_masks, next_control_masks):
        """Bug 133: 収益の正規化の統計を持たない checkpoint から再開したとき、物差し（std）を推定して入れる。

        価値関数は「収益 / std」の単位で値を出すよう学んでいる（norm_return、demean なし）。std が分からないので、
        このバッチで value_net の生の出力 v に対し、unscale した値 std・v が実際の目標（設計の段は undiscounted の収益、
        制御の段は GAE の λ-収益）に最小二乗で合う std を求める。λ-収益は std に依る（打ち切りの次の価値）ので固定点で回す。
        数は「読み込んだ epoch × このバッチの数」にして、元の run と同じく後の更新でほとんど動かないようにする。
        """
        with to_test(*self.update_modules), torch.no_grad():
            v = torch.cat([self.value_net(states[i:i + 10000]) for i in range(0, len(states), 10000)])
            idx = torch.where(next_dones)[0]
            nv_done = self.value_net([next_states[i] for i in idx]) if len(idx) > 0 else None
        v = v.detach().cpu().numpy().reshape(-1)
        dm = design_masks.cpu().numpy().reshape(-1); cm = control_masks.cpu().numpy().reshape(-1)   # マスクは (N, 1) で来る
        r = rewards.detach().cpu().numpy().reshape(-1)
        nt = next_terminations.detach().cpu().numpy().reshape(-1)
        nd = next_dones.detach().cpu().numpy().reshape(-1)
        idx = idx.cpu().numpy().reshape(-1)
        if nv_done is not None:
            nv_done = nv_done.detach().cpu().numpy().reshape(-1)
            ndm = next_design_masks.cpu().numpy().reshape(-1)[idx]

        assert v.shape == dm.shape == cm.shape == r.shape == nt.shape == nd.shape, (v.shape, dm.shape, r.shape)
        def targets(sd, sc):
            vals = np.where(dm, v * sd, v * sc)
            nvals = np.zeros_like(vals); nvals[:-1] = vals[1:]
            if nv_done is not None:
                nvals[idx] = np.where(ndm, nv_done * sd, nv_done * sc)
            adv = np.zeros_like(vals); dret = np.zeros_like(vals); na = 0.0; ndr = 0.0
            for i in range(len(vals) - 1, -1, -1):
                delta = r[i] + self.gamma * nvals[i] * (1 - nt[i]) - vals[i]
                adv[i] = na = delta + self.gamma * self.tau * na * (1 - nd[i])
                dret[i] = ndr = r[i] + ndr * (1 - nd[i])
            return vals + adv, dret

        def ls(x, y):
            den = float((x * x).sum())
            return float((x * y).sum()) / den if den > 0 else float('nan')

        sd, sc = 1.0, 1.0
        for _ in range(8):
            lam_ret, dret = targets(sd, sc)
            sd_new, sc_new = ls(v[dm], dret[dm]), ls(v[cm], lam_ret[cm])
            if not (np.isfinite(sd_new) and np.isfinite(sc_new) and sd_new > 0 and sc_new > 0):
                self.logger.info(f'⛔ 収益の正規化の物差しを推定できなかった（design {sd_new}・control {sc_new}）。空から測り直す（Bug 133）')
                return
            sd, sc = sd_new, sc_new
        lam_ret, dret = targets(sd, sc)
        r2 = lambda x, y, k: 1 - float(((y - k * x) ** 2).sum()) / max(float(((y - y.mean()) ** 2).sum()), 1e-12)
        n_hist = max(int(self._resume_epoch), 1)
        for norm, mask, y, k, name in ((self.design_ret_norm, dm, dret, sd, 'design'), (self.control_ret_norm, cm, lam_ret, sc, 'control')):
            fresh = float(np.std(y[mask]))
            norm.n.fill_(int(mask.sum()) * n_hist)
            norm.mean.fill_(float(y[mask].mean()))
            norm.var.fill_(k * k)
            norm.std.fill_(k)
            self.logger.info(f'⭐ 収益の正規化の物差しを推定して入れた（Bug 133）: {name} std {k:.4g}（このバッチだけで測ると {fresh:.4g}）'
                             f'・当てはまり R² {r2(v[mask], y[mask], k):.3f}・{int(mask.sum())} 段・数 n {int(norm.n)}')

    def estimate_advantages(self, states, next_states, rewards, next_terminations, next_dones, state_types, next_state_types, c_reward):
        design_masks = (state_types!=2).bool().to(self.device)
        control_masks = (state_types==2).bool().to(self.device)
        next_design_masks = (next_state_types!=2).bool().to(self.device)
        next_control_masks = (next_state_types==2).bool().to(self.device)
        if self._ret_norm_calib_pending and self.design_ret_norm is not None:
            self._calibrate_ret_norm(states, next_states, rewards, next_terminations, next_dones,
                                     design_masks, control_masks, next_design_masks, next_control_masks)
            self._ret_norm_calib_pending = False
        self.design_ret_norm.to(self.device)
        self.control_ret_norm.to(self.device)
        
        with to_test(*self.update_modules):
            with torch.no_grad():
                values = []
                chunk = 10000
                for i in range(0, len(states), chunk):
                    states_i = states[i:min(i + chunk, len(states))]
                    values_i = self.value_net(states_i)
                    current_range = np.arange(i, min(i + chunk, len(states)))
                    if self.design_ret_norm is not None:
                        local_design_masks = design_masks[current_range]
                        values_i[local_design_masks] = self.design_ret_norm.unscale(values_i[local_design_masks])
                    if self.control_ret_norm is not None:
                        local_control_masks = control_masks[current_range]
                        values_i[local_control_masks] = self.control_ret_norm.unscale(values_i[local_control_masks])
                        
                    values.append(values_i)
                values = torch.cat(values)
                
                next_values = torch.zeros_like(values)
                next_values[:-1] = values[1:]
                
                indices = torch.where(next_dones)[0]
                compute_next_states = [next_states[i] for i in indices]
                if compute_next_states:
                    computed_values = self.value_net(compute_next_states)
                    if self.design_ret_norm is not None:
                        local_next_design_masks = next_design_masks[indices]
                        computed_values[local_next_design_masks] = self.design_ret_norm.unscale(computed_values[local_next_design_masks])
                    if self.control_ret_norm is not None:
                        local_next_control_masks = next_control_masks[indices]
                        computed_values[local_next_control_masks] = self.control_ret_norm.unscale(computed_values[local_next_control_masks])
                        
                    next_values[indices] = computed_values
                        
        self.design_ret_norm.to('cpu')
        self.control_ret_norm.to('cpu')
        
        device = rewards.device
        rewards, next_terminations, next_dones, values, next_values = batch_to(torch.device('cpu'), rewards, next_terminations, next_dones, values, next_values)
        c_reward, = batch_to(torch.device('cpu'), c_reward)
        design_masks, control_masks = batch_to(torch.device('cpu'), design_masks, control_masks)
        
        tensor_type = type(rewards)
        deltas = tensor_type(rewards.size(0), 1)
        advantages = tensor_type(rewards.size(0), 1)
        design_returns = tensor_type(rewards.size(0), 1)

        next_advantage = 0
        next_design_return = 0
        for i in reversed(range(rewards.size(0))):
            deltas[i] = rewards[i] + self.gamma * next_values[i] * (1 - next_terminations[i]) - values[i]
            advantages[i] = next_advantage = deltas[i] + self.gamma * self.tau * next_advantage * (1 - next_dones[i])
            design_returns[i] = next_design_return = rewards[i] + next_design_return * (1 - next_dones[i])
            
        design_advantages = design_returns - values
        returns = values + advantages
        
        if self.design_ret_norm is not None:
            returns[design_masks] = self.design_ret_norm(design_returns[design_masks])
        else:
            returns[design_masks] = design_returns[design_masks]
            
        if self.control_ret_norm is not None:
            returns[control_masks] = self.control_ret_norm(returns[control_masks])
        
        if self.cfg.norm_advantage:
            advantages[design_masks] = (design_advantages[design_masks] - design_advantages[design_masks].mean()) / design_advantages[design_masks].std()
            advantages[control_masks] = (advantages[control_masks] - advantages[control_masks].mean()) / advantages[control_masks].std()

        advantages, returns = batch_to(device, advantages, returns)
        return advantages, returns

    def update_params(self, batch, update_list=None):
        t0 = time.time()
        
        to_train(*self.update_modules)
        
        states = tensorfy(batch.states, self.device)
        next_states = tensorfy(batch.next_states, self.device)
        actions = tensorfy(batch.actions, self.device)
        rewards = torch.from_numpy(batch.rewards).to(self.dtype).to(self.device)
        next_terminations = torch.from_numpy(batch.next_terminations).to(self.dtype).to(self.device)
        next_dones = torch.from_numpy(batch.next_dones).to(self.dtype).to(self.device)
        exps = torch.from_numpy(batch.exps).to(self.dtype).to(self.device)
        c_reward = torch.from_numpy(batch.c_reward).to(self.dtype).to(self.device)
        
        if self.cfg.uni_obs_norm:
            self.obs_norm.to(self.device)
            self.obs_norm.train()
            states = self.normalize_observation(states)
            self.obs_norm.eval()
            next_states = self.normalize_observation(next_states)

        log_stakel = self.update_policy(states, next_states, rewards, next_terminations, next_dones, actions, exps, c_reward, update_list)

        return log_stakel
    
    def normalize_observation(self, x):
        obs, edges, use_transform_action, num_nodes, body_ind, body_depths, body_heights, distances, lapPE = zip(*x)
        obs_cat = torch.cat(obs)
        # Guard: clamp extreme values before RunningNorm (prevents sum overflow → Inf mean → NaN)
        # Non-finite (Inf/NaN) → 0; very large finite values → clamped to ±1e6
        has_nonfinite = not torch.isfinite(obs_cat).all()
        has_extreme = (obs_cat.abs() > 1e6).any() if not has_nonfinite else False
        if has_nonfinite or has_extreme:
            import sys
            if has_nonfinite:
                n_bad = (~torch.isfinite(obs_cat).all(dim=-1)).sum().item()
                print(f"[normalize_obs] {n_bad}/{obs_cat.shape[0]} non-finite rows clamped", flush=True, file=sys.stderr)
            elif has_extreme:
                n_bad = (obs_cat.abs() > 1e6).any(dim=-1).sum().item()
                print(f"[normalize_obs] {n_bad}/{obs_cat.shape[0]} extreme-value rows clamped", flush=True, file=sys.stderr)
            obs_cat = torch.nan_to_num(obs_cat, nan=0.0, posinf=0.0, neginf=0.0)
            obs_cat = torch.clamp(obs_cat, -1e6, 1e6)
        obs_norm = self.obs_norm(obs_cat)
        # Guard: clamp any NaN that might emerge from normalization itself
        if not torch.isfinite(obs_norm).all():
            obs_norm = torch.nan_to_num(obs_norm, nan=0.0, posinf=0.0, neginf=0.0)
        indices = np.cumsum(num_nodes)
        obs_split = [obs_norm[start:end] for start, end in zip([0] + list(indices[:-1]), indices)]
        x = [list(item) for item in zip(obs_split, edges, use_transform_action, num_nodes, body_ind, body_depths, body_heights, distances, lapPE)]
        return x

    def get_perm_batch_design(self, states):
        inds = [[], [], []]
        for i, x in enumerate(states):
            use_transform_action = x[2]
            inds[use_transform_action.item()].append(i)
        perm = np.array(inds[0] + inds[1] + inds[2])
        return perm, LongTensor(perm).to(self.device)

    def get_perm_follower_design(self, states):
        inds = []
        for i, x in enumerate(states):
            use_transform_action = x[2]
            if use_transform_action == 2:
                inds.append(i)
        perm = np.array(inds)
        return perm, LongTensor(perm).to(self.device)
    
    def update_policy(self, states, next_states, rewards, next_terminations, next_dones, actions, exps, c_reward, update_list=None):
        """update policy"""
        with to_test(*self.update_modules):
            with torch.no_grad():
                fixed_log_probs = []
                chunk = 10000
                for i in range(0, len(states), chunk):
                    states_i = states[i:min(i + chunk, len(states))]
                    actions_i = actions[i:min(i + chunk, len(states))]
                    fixed_log_probs_i = self.policy_net.get_log_prob(states_i, actions_i)
                    fixed_log_probs.append(fixed_log_probs_i)
                fixed_log_probs = torch.cat(fixed_log_probs)
        num_state = len(states)
        
        state_types = torch.from_numpy(np.array([item[2] for item in states])).to(torch.int)
        next_state_types = torch.from_numpy(np.array([item[2] for item in next_states])).to(torch.int)
        
        advantages, returns = self.estimate_advantages(states, next_states, rewards, next_terminations, next_dones, state_types, next_state_types, c_reward)

        # Assign the corresponding first m follower steps to each leader
        episodes = self.split_episodes_from_dones(next_dones)  # List[np.ndarray]
        state_types_np = state_types.detach().cpu().numpy().reshape(-1).astype(np.int64)
        leader_idx_ep, follower_idx_ep = self.ep_planner.build_episode_indices(episodes, state_types_np)
        valid = [i for i, (L, F) in enumerate(zip(leader_idx_ep, follower_idx_ep)) if (len(L) >= self.leader_step) and (len(F) > 0)]

        dropped = len(episodes) - len(valid)
        if dropped > 0:
            episodes        = [episodes[i]        for i in valid]
            leader_idx_ep   = [leader_idx_ep[i]   for i in valid]
            follower_idx_ep = [follower_idx_ep[i] for i in valid]
            print(f"[EP-FILTER] dropped {dropped} episodes "
                f"(rule: leader_len >= {self.leader_step}, follower>0)")
            if len(episodes) == 0:
                # 旧: assert 即死（F4・L2・TP1 で再現）。全滅エポックは更新をスキップして
                # 続行し、連続で続く場合のみ異常終了する（設計分布の縮退が疑われるため）。
                self._all_filtered_epochs = getattr(self, '_all_filtered_epochs', 0) + 1
                print(f"[EP-FILTER] WARNING: all episodes filtered "
                      f"({self._all_filtered_epochs} consecutive) — skipping update")
                if self._all_filtered_epochs >= 10:
                    raise RuntimeError(
                        "All episodes filtered for 10 consecutive epochs — aborting. "
                        "design 分布が棄却領域に縮退している可能性（デバッグ戦記 Bug 9 参照）")
                return {"L_surr_loss": 0.0, "L_approx_kl": 0.0, "F_approx_kl": 0.0}
        self._all_filtered_epochs = 0

        Fmat = self.ep_planner.make_Fmat(follower_idx_ep)
        
        # Update epoch counts
        E = len(episodes)
        MB = self.mini_batch_size if self.use_mini_batch else self.cfg.min_batch_size
        m = self.ep_planner.m
        E_per_batch = int(np.ceil(MB / self.leader_step))
        leader_optim_num = int(np.ceil(E / E_per_batch))

        if update_list is not None and ('skel_trans' not in update_list) and ('attr_trans' not in update_list):
            leader_optim_num = 0
        
        use_all_follower_for_khv = False # todo: may use all follower samples for khv
        for k in range(self.opt_num_epochs):
            
            # ---------- Leader: preserve episode order and use Stackelberg gradient during update ----------
            fol_slice_all = Fmat[:, k*m:(k+1)*m]
            ep_order = np.random.permutation(E)

            for j in range(leader_optim_num):
                ep_sel = ep_order[j*E_per_batch : (j+1)*E_per_batch]
                li = [leader_idx_ep[e] for e in ep_sel if leader_idx_ep[e].size > 0]
                assert len(li) > 0, "No valid leader indices found"
                
                leader_idx_np = np.concatenate(li, axis=0)
                follower_idx_np = fol_slice_all[ep_sel, :].ravel()
                leader_idx = LongTensor(leader_idx_np).to(self.device)
                follower_idx = LongTensor(follower_idx_np).to(self.device)
                
                rndL_states, rndL_actions, rndL_adv, rndL_ret, rndL_fixlog, rndL_exps = \
                    index_select_list(states, leader_idx_np), index_select_list(actions, leader_idx_np), advantages[leader_idx].clone(), \
                    returns[leader_idx].clone(), fixed_log_probs[leader_idx].clone(), exps[leader_idx].clone()

                rndF_states, rndF_actions, rndF_adv, rndF_ret, rndF_fixlog, rndF_exps = \
                    index_select_list(states, follower_idx_np), index_select_list(actions, follower_idx_np), advantages[follower_idx].clone(), \
                    returns[follower_idx].clone(), fixed_log_probs[follower_idx].clone(), exps[follower_idx].clone()
                
                self.update_value(rndL_states, rndL_ret, update_list=['skel_trans', 'attr_trans'])
                surr_loss, Ja, Jc, log_stackel = self.ppo_loss_stackelberg(rndL_states, rndL_actions, rndL_adv, rndL_fixlog, rndF_states, rndF_actions, rndF_adv, rndF_fixlog, flag_log=(leader_optim_num-1==j))
                if self._design_frozen:
                    continue   # ⭐ 形の学習を待つ間: 形の価値だけ更新し、形の方策（間接の項を含む）は動かさない（研究方針 12-14）
                
                # ----------------- Implicit gradient computation -----------------
                theta1_params = self.para_mgr.get_param_tensors(self.policy_net, ['skel_trans', 'attr_trans'])
                theta2_params = self.para_mgr.get_param_tensors(self.policy_net, ['execution'])
                
                def policy_exec(states_batch):
                    out = self.policy_net(states_batch)
                    if isinstance(out, tuple):
                        out = out[0]
                    assert isinstance(out, torch.distributions.Distribution), f"policy_exec must return a Distribution, got {type(out)}"
                    return out
    
                J_delta = bilevel_leader_grad_correct(
                    J_a=Ja,     # K 
                    J_c=Jc,     # v 
                    theta1_list=theta1_params,
                    theta2_list=theta2_params,
                    policy_exec=policy_exec,
                    F_states=rndF_states,
                    damping=self.damping, cg_max_iter=20, cg_tol=1e-3, verbose=False, fisher_correct = self.cfg.fisher_correct
                )
                
                # print(f"Original surr_loss: {surr_loss:.6e}    delta J: {J_delta:.6e}")

                # --------- Gradient scaling and correction ---------
                # Compute gradients
                g_surr = torch.autograd.grad(surr_loss, theta1_params, retain_graph=True, allow_unused=True)
                g_surr = [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(g_surr, theta1_params)]

                g_delta = torch.autograd.grad(J_delta, theta1_params, retain_graph=False, allow_unused=True)
                g_delta = [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(g_delta, theta1_params)]
                
                def flat(vs): return torch.cat([v.reshape(-1) for v in vs])
                gs, gd = flat(g_surr), flat(g_delta)
                
                # Inspect and correct gradients
                cos = torch.dot(gs, gd) / (gs.norm() * gd.norm() + 1e-12)
                ratio = gd.norm() / (gs.norm() + 1e-12)
                # print(f"[Probe θ1] ||g_surr||={gs.norm():.3e}  ||g_delta||={gd.norm():.3e}  cos={cos:.3f}  ratio={ratio:.3f}")
                
                # method1
                ratio_limit = self.cfg.gradient_ratio_limit
                if ratio_limit > 0.0 and ratio > ratio_limit: # scale down g_delta if ratio exceeds limit
                    scale = ratio_limit / (ratio + 1e-12) 
                    g_delta = [gd * scale for gd in g_delta] 
                    # print(f" [Clamp] ratio > limit={ratio_limit:.3f}, scale g_delta by {scale:.3f}") 
                    
                # method2
                clip_val = self.cfg.s_gradient_limit  # 0.05~0.2
                if clip_val > 0.0:
                    g_delta = [torch.clamp(gd, min=-clip_val, max=clip_val) if gd is not None else None for gd in g_delta]
                    print(f"   [Clip] elementwise clamp g_delta to ±{clip_val:.3g}")
                
                g_corrected = [gs - gd for gs, gd in zip(g_surr, g_delta)]
                        
                # ---------- Update ----------
                self.optimizer_policy.zero_grad()
                
                for p, g in zip(theta1_params, g_corrected):  # Assign corrected gradients back; no backward needed
                    if g is not None:
                        p.grad = g.clone()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.cfg.max_grad_norm)
                if any(p.grad is not None and torch.isnan(p.grad).any() for p in self.policy_net.parameters()):
                    self.optimizer_policy.zero_grad()
                else:
                    self.optimizer_policy.step()

            # -------------------------- Follower: normal update ----------------------------
            if update_list is not None and ('execution' not in update_list):
                continue
            perm_np, _ = self.get_perm_follower_design(states) 
            perm_np = np.random.permutation(perm_np)
            perm = LongTensor(perm_np).to(self.device)

            rnd_states, rnd_actions, rnd_returns, rnd_advantages, rnd_fixed_log_probs, rnd_exps = \
                index_select_list(states, perm_np), index_select_list(actions, perm_np), returns[perm].clone(), advantages[perm].clone(), \
                fixed_log_probs[perm].clone(), exps[perm].clone()

            follower_optim_num = int(math.floor(len(perm_np) / MB)) if len(perm_np) > 0 else 0
            
            for i in range(follower_optim_num):
                ind = slice(i * self.mini_batch_size, min((i + 1) * self.mini_batch_size, num_state))
                states_b, actions_b, advantages_b, returns_b, fixed_log_probs_b, exps_b = \
                    rnd_states[ind], rnd_actions[ind], rnd_advantages[ind], rnd_returns[ind], rnd_fixed_log_probs[ind], rnd_exps[ind]
                
                self.update_value(states_b, returns_b, update_list=['execution'])
                surr_loss = self.ppo_loss(states_b, actions_b, advantages_b, fixed_log_probs_b)
                self.optimizer_policy.zero_grad()
                self.para_mgr.selective_backward(surr_loss, self.policy_net, update_list=['execution'])

                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.cfg.max_grad_norm)
                if any(p.grad is not None and torch.isnan(p.grad).any() for p in self.policy_net.parameters()):
                    self.optimizer_policy.zero_grad()
                else:
                    self.optimizer_policy.step()

        return log_stackel
    
    def split_episodes_from_dones(self, next_dones_t: torch.Tensor):
        dones = next_dones_t.detach().cpu().numpy().astype(bool).reshape(-1)
        ends = np.where(dones)[0]
        if len(ends) == 0:
            return [np.arange(0, len(dones), dtype=np.int64)]
        starts = np.r_[0, ends[:-1] + 1]
        return [np.arange(s, e + 1, dtype=np.int64) for s, e in zip(starts, ends)]
    
    def update_value(self, states, returns, update_list=None):
        """update critic"""
        for _ in range(self.value_opt_niter):
            values_pred = self.value_net(states)
            value_loss = (values_pred - returns).pow(2).mean()
            self.optimizer_value.zero_grad()
            if hasattr(self, "para_mgr"):
                self.para_mgr.selective_backward(value_loss, self.value_net, update_list)
            else:
                value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.cfg.max_grad_norm)
            # NaN guard: skip update if gradients are NaN (prevents corrupting value weights)
            if any(p.grad is not None and torch.isnan(p.grad).any()
                   for p in self.value_net.parameters()):
                self.optimizer_value.zero_grad()
                continue
            self.optimizer_value.step()

    def ppo_loss_stackelberg(self, L_states, L_actions, L_adv, L_fixlog, F_states, F_actions, F_adv, F_fixlog, flag_log=False):
        L_log_probs = self.policy_net.get_log_prob(L_states, L_actions)
        F_log_probs = self.policy_net.get_log_prob(F_states, F_actions)

        L_ratio = torch.exp(L_log_probs - L_fixlog) # pi/pi_old
        F_ratio = torch.exp(F_log_probs - F_fixlog) 

        # leader ppo loss
        L_surr1 = L_ratio * L_adv
        L_surr2 = torch.clamp(L_ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * L_adv
        L_surr_loss = - torch.min(L_surr1, L_surr2).mean()

        log = {}
        if flag_log:
            with torch.no_grad():
                L_log_ratio = L_log_probs - L_fixlog   # = log pi_new - log pi_old
                F_log_ratio = F_log_probs - F_fixlog
                
                # kl
                L_approx_kl = (-L_log_ratio).mean()
                F_approx_kl = (-F_log_ratio).mean()
                
                # kl3
                L_kl3 = (L_ratio - 1 - L_log_ratio).mean()
                F_kl3 = (F_ratio - 1 - F_log_ratio).mean()

                # fraction of PPO ratios outside clipping bounds
                L_clip_frac = ((L_ratio > 1 + self.clip_epsilon) | (L_ratio < 1 - self.clip_epsilon)).float().mean()
                F_clip_frac = ((F_ratio > 1 + self.clip_epsilon) | (F_ratio < 1 - self.clip_epsilon)).float().mean()

                
                log = {
                    'L_surr_loss': L_surr_loss.item(),
                    'L_approx_kl': L_approx_kl.item(),
                    'F_approx_kl': F_approx_kl.item(),
                    'L_kl3': L_kl3.item(),
                    'F_kl3': F_kl3.item(),
                    'L_clip_frac': L_clip_frac.item(),
                    'F_clip_frac': F_clip_frac.item(),
                }
        
        # Jc
        F_surr1 = F_ratio * F_adv
        F_surr2 = torch.clamp(F_ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * F_adv
        Jc = -torch.min(F_surr1, F_surr2).mean() 

        # Ja
        E = L_ratio.numel() // self.leader_step # number of episodes
        assert L_ratio.numel() % self.leader_step == 0, f"L_ratio size {L_ratio.numel()} not divisible by leader_step={self.leader_step}"
        
        m = self.ep_planner.m  # number of follower steps per episode
        assert F_ratio.numel() % m == 0 and F_adv.numel() % m == 0, f"Follower tensors not multiple of m={m}: F_ratio={F_ratio.numel()}, F_adv={F_adv.numel()}"

        L_ratio = L_ratio.view(E, self.leader_step)
        l_bar = L_ratio.mean(dim=1)                  # [E]
        F_ratio = F_ratio.view(E, m)
        F_adv   = F_adv.view(E, m)
        f_bar = (F_ratio * F_adv).mean(dim=1)        # [E]
        Ja = -(l_bar * f_bar).mean()

        return L_surr_loss, Ja, Jc, log

    def ppo_loss(self, states, actions, advantages, fixed_log_probs):
        log_probs = self.policy_net.get_log_prob(states, actions)
        ratio = torch.exp(log_probs - fixed_log_probs) # pi/pi_old
        advantages = advantages
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        surr_loss_step = - torch.min(surr1, surr2)
        surr_loss = surr_loss_step.mean()
        return surr_loss
                            
    def load_checkpoint(self, checkpoint):
        cfg = self.cfg
        if isinstance(checkpoint, int):
            cp_path = '%s/epoch_%04d.p' % (os.path.join(cfg.project_path,cfg.restore_dir,"models"), checkpoint)
            epoch = checkpoint
        else:
            assert isinstance(checkpoint, str)
            cp_path = '%s/%s.p' % (os.path.join(cfg.project_path,cfg.restore_dir,"models"), checkpoint)
        self.logger.info('loading model from checkpoint: %s' % cp_path)
        model_cp = pickle.load(open(cp_path, "rb"))
        
        new_policy_dict = {}
        for key, value in model_cp['policy_dict'].items():
            new_key = key
            if ".lin_r." in new_key:
                new_key = new_key.replace(".lin_r.", ".lin_root.")
            if  ".lin_l." in new_key:
                new_key = new_key.replace(".lin_l.", ".lin_rel.")
            new_policy_dict[new_key] = value

        new_value_dict = {}
        for key, value in model_cp['value_dict'].items():
            new_key = key
            if ".lin_r." in new_key:
                new_key = new_key.replace(".lin_r.", ".lin_root.")
            if  ".lin_l." in new_key:
                new_key = new_key.replace(".lin_l.", ".lin_rel.")
            new_value_dict[new_key] = value
        
        if_strict = True
        if cfg.morph_prior:
            # Leader のみ転用 (skel_ + attr_)
            prefix_include = ("skel_", "attr_")
            new_policy_dict = self.filter_keys(new_policy_dict, prefix_include=prefix_include)
            new_value_dict = self.filter_keys(new_value_dict,  prefix_include=prefix_include)
            if_strict = False
        elif cfg.control_prior:
            # Follower のみ転用 (control_)
            prefix_include = ("control_",)
            new_policy_dict = self.filter_keys(new_policy_dict, prefix_include=prefix_include)
            new_value_dict = self.filter_keys(new_value_dict,  prefix_include=prefix_include)
            if_strict = False

        self.policy_net.load_state_dict(new_policy_dict, strict=if_strict)
        self.value_net.load_state_dict(new_value_dict, strict=if_strict)

        self.loss_iter = model_cp['loss_iter']
        if getattr(cfg, 'resume_reset_best', 0):
            # ⭐ 系譜 9-380 の読み 90: 制約なしで学んだ方策に傾きの制約を足して続けるとき、前の報酬での best を持ち越すと、
            #   こぼす話の分だけ点が下がって best.p が更新されず、制約を知らない元の方策が判定に残る
            self.logger.info(f'⭐ best の報酬を引き継がない（resume_reset_best=1）: checkpoint の {float(model_cp.get("best_rewards", float("nan"))):.2f} を捨て、{self.best_rewards:.2f} から測り直す')
        else:
            self.best_rewards = model_cp.get('best_rewards', self.best_rewards)
        if model_cp['obs_norm'] is not None and cfg.uni_obs_norm and not cfg.morph_prior and not cfg.control_prior and not cfg.reset_obs_norm:
            self.obs_norm.load_state_dict(model_cp['obs_norm'])
        # ⭐ Bug 133: 収益の正規化の統計。転用では読まない（obs_norm と同じ条件）
        if not cfg.morph_prior and not cfg.control_prior and not getattr(cfg, 'reset_epoch', False):
            if model_cp.get('design_ret_norm') is not None and self.design_ret_norm is not None:
                self.design_ret_norm.load_state_dict(model_cp['design_ret_norm'])
                self.control_ret_norm.load_state_dict(model_cp['control_ret_norm'])
                self.logger.info(f'⭐ checkpoint から収益の正規化の統計を読んだ（Bug 133）: design std {self.design_ret_norm.std.item():.4g}・control std {self.control_ret_norm.std.item():.4g}')
            elif self.design_ret_norm is not None:
                self._ret_norm_calib_pending = bool(getattr(cfg, 'resume_ret_norm_calib', 0))
                self._resume_epoch = checkpoint if isinstance(checkpoint, int) else int(model_cp.get('epoch', 0)) + 1
                self.logger.info('⚠️ checkpoint に収益の正規化の統計が無い（Bug 133）。'
                                 + ('最初のバッチで価値の予測が実際の収益に合う物差しを推定して入れる（resume_ret_norm_calib=1）'
                                    if self._ret_norm_calib_pending else '空から測り直すので、終盤からの再開では価値の物差しがずれる'))
        # ⭐ 研究方針 12-14: 形の学習を始めていた checkpoint から再開したら、待ちに戻さない
        if model_cp.get('design_started') and not cfg.morph_prior and not cfg.control_prior and not getattr(cfg, 'reset_epoch', False):
            if not self._design_started:
                self.logger.info('⭐ checkpoint は形の学習を始めた後なので、待たずに続ける')
            self._design_started = True
        # ⭐ Bug 133: オプティマイザの状態。転用（morph_prior・control_prior・reset_epoch）では読まない
        if cfg.morph_prior or cfg.control_prior or getattr(cfg, 'reset_epoch', False):
            pass
        elif model_cp.get('optimizer_policy') is not None and model_cp.get('optimizer_value') is not None:
            self.optimizer_policy.load_state_dict(model_cp['optimizer_policy'])
            self.optimizer_value.load_state_dict(model_cp['optimizer_value'])
            self.logger.info('⭐ checkpoint からオプティマイザの状態を読んだ（Bug 133）')
            if getattr(cfg, 'resume_adam_warmup', 0) > 0:
                self.logger.info(f'⭐ resume_adam_warmup={cfg.resume_adam_warmup} は使わない（オプティマイザの状態が checkpoint にある）')
        else:
            self._adam_warmup_left = int(getattr(cfg, 'resume_adam_warmup', 0))
            self.logger.info(f'⚠️ checkpoint にオプティマイザの状態が無い（Bug 133）。resume_adam_warmup={self._adam_warmup_left}'
                             + ('（最初の epoch を学習率 0 で回して m・v をためる）' if self._adam_warmup_left > 0 else '（空の Adam で続ける）'))
    
    def filter_keys(self, sd, prefix_exclude=None, prefix_include=None):
        if prefix_exclude is not None:
            return {k: v for k, v in sd.items() if not k.startswith(prefix_exclude)}
        if prefix_include is not None:
            return {k: v for k, v in sd.items() if k.startswith(prefix_include)}
        return sd
    
    def save_checkpoint(self, epoch):

        def save(cp_path):
            with to_cpu(self.policy_net, self.value_net):
                model_cp = {
                            'obs_norm': self.obs_norm.state_dict() if self.obs_norm is not None else None,
                            'policy_dict': self.policy_net.state_dict(),
                            'value_dict': self.value_net.state_dict(),
                            'loss_iter': self.loss_iter,
                            'best_rewards': self.best_rewards,
                            'epoch': epoch,
                            # ⭐ Bug 133: 再開で空の Adam から始めないよう、オプティマイザの状態も CPU へ写して残す
                            'optimizer_policy': _state_to_cpu(self.optimizer_policy.state_dict()),
                            'optimizer_value': _state_to_cpu(self.optimizer_value.state_dict()),
                            # ⭐ Bug 133: 収益の正規化の統計（norm_return）。無いと再開で空から測り直し、価値の物差しがずれる
                            'design_ret_norm': _state_to_cpu(self.design_ret_norm.state_dict()) if self.design_ret_norm is not None else None,
                            'control_ret_norm': _state_to_cpu(self.control_ret_norm.state_dict()) if self.control_ret_norm is not None else None,
                            # ⭐ 研究方針 12-14: 形の学習を始めたか（再開で待ちに戻らないように）
                            'design_started': self._design_started}
                pickle.dump(model_cp, open(cp_path, 'wb'))

        cfg = self.cfg
        additional_saves = self.cfg.agent_specs.get('additional_saves', None)
        if (cfg.save_model_interval > 0 and (epoch+1) % cfg.save_model_interval == 0) or \
           (additional_saves is not None and (epoch+1) % additional_saves[0] == 0 and epoch+1 <= additional_saves[1]):
            self.tb_logger.flush()
            save('%s/epoch_%04d.p' % (cfg.model_dir, epoch + 1))
        if self.save_best_flag:
            self.tb_logger.flush()
            self.logger.info(f'save best checkpoint with rewards {self.best_rewards:.2f}!')
            save('%s/best.p' % cfg.model_dir)

    def log_optimize_policy(self, epoch, info):
        cfg = self.cfg
        log, log_eval,log_stackel = info['log'], info['log_eval'], info['log_stackel']
        logger, tb_logger = self.logger, self.tb_logger
        log_str = f'{epoch}\tT_sample {info["T_sample"]:.2f}\tT_update {info["T_update"]:.2f}\tT_eval {info["T_eval"]:.2f}\t'\
            f'ETA {get_eta_str(epoch, cfg.max_epoch_num, info["T_total"])}\ttrain_R {log.avg_reward:.2f}\ttrain_R_eps {log.avg_episode_reward:.2f}\t'\
            f'exec_R {log_eval.avg_exec_reward:.2f}\texec_R_eps {log_eval.avg_exec_episode_reward:.2f}\t{cfg.id}'
        # Diagnostic only: per-component reward breakdown (pusher.py's 'reward_breakdown'
        # info field, [reward_fwd_cube, reward_fwd_contact]). 0.00/0.00 for envs that
        # don't set this field.
        if log_eval.use_c_reward and hasattr(log_eval, 'avg_c_info'):
            fwd_cube, fwd_contact = np.asarray(log_eval.avg_c_info).reshape(-1)[:2]
            log_str += f'\tfwd_cube {fwd_cube:.4f}\tfwd_contact {fwd_contact:.4f}'
        logger.info(log_str)

        if log_eval.avg_exec_episode_reward > self.best_rewards:
            self.best_rewards = log_eval.avg_exec_episode_reward
            self.save_best_flag = True
        else:
            self.save_best_flag = False

        tb_logger.add_scalar('train_R_avg ', log.avg_reward, epoch)
        tb_logger.add_scalar('policy_learning_rate', self.optimizer_policy.param_groups[0]["lr"], epoch)
        tb_logger.add_scalar('value_learning_rate', self.optimizer_value.param_groups[0]["lr"], epoch)
        tb_logger.add_scalar('train_R_eps_avg', log.avg_episode_reward, epoch)
        tb_logger.add_scalar('eval_R_eps_avg', log_eval.avg_episode_reward, epoch)
        tb_logger.add_scalar('exec_R_avg', log_eval.avg_exec_reward, epoch)
        tb_logger.add_scalar('exec_R_eps_avg', log_eval.avg_exec_episode_reward, epoch)
        tb_logger.add_scalar('reward_shift', self.cfg.reward_shift, epoch)
        
        if self.cfg.enable_wandb:
            wandb.log({
                'train_R_avg': log.avg_reward,
                'policy_learning_rate': self.optimizer_policy.param_groups[0]["lr"],
                'value_learning_rate': self.optimizer_value.param_groups[0]["lr"],
                'train_R_eps_avg': log.avg_episode_reward,
                'eval_R_eps_avg': log_eval.avg_episode_reward,
                'exec_R_avg': log_eval.avg_exec_reward,
                'exec_R_eps_avg': log_eval.avg_exec_episode_reward,
                'reward_shift': self.cfg.reward_shift,
                'avg_episode_len': log_eval.avg_episode_len,
                'episode_c_reward': log_eval.avg_episode_c_reward,
                'stackelberg/L_surr_loss': log_stackel["L_surr_loss"],
                'stackelberg/L_approx_kl': log_stackel["L_approx_kl"],
                'stackelberg/F_approx_kl': log_stackel["F_approx_kl"],
                'stackelberg/L_kl3': log_stackel["L_kl3"],
                'stackelberg/F_kl3': log_stackel["F_kl3"],
                'stackelberg/L_clip_frac': log_stackel["L_clip_frac"],
                'stackelberg/F_clip_frac': log_stackel["F_clip_frac"],
                
            }, step = epoch * self.cfg.min_batch_size)

    def visualize_agent(self, num_episode=1, mean_action=True, save_video=False, pause_design=True, max_num_frames=1000):
        import datetime
        env = self.env
        env.model.opt.timestep = 0.001
        paused = not save_video and pause_design
        
        import subprocess, numpy as np
        from OpenGL import GL
        import glfw

        ffmpeg = None           
        video_path = None
        FPS = 45               
        RENDER_EVERY = 1       
        
        if self.cfg.uni_obs_norm:
            self.obs_norm.eval()
            self.obs_norm.to('cpu')
        for i in range(num_episode):
            state = env.reset()

            print(f"Episode {i+1}/{num_episode}")
            episode_reward = 0.0
            custom_reward = 0.0
            
            for t in range(10000):
                state_var = tensorfy([state])
                if t == 0:
                    print(f"initial bodies = {[self.env.robot.bodies[i] for i in range(len(self.env.robot.bodies))]}")

                if self.cfg.uni_obs_norm:
                    state_var = self.normalize_observation(state_var)

                with torch.no_grad():
                    action = self.policy_net.select_action(state_var, mean_action).numpy().astype(np.float64)

                next_state, env_reward, termination, truncation, info = env.step(action)
                done = (termination or truncation)
                episode_reward += env_reward
                custom_reward += info.get('reward_ctrl', 0.0)

                if t < 5:
                    print(f"Step {t}: skel action = {action[:, -1]}, bodies = {[self.env.robot.bodies[i] for i in range(len(self.env.robot.bodies))]}")

                if t == self.cfg.skel_transform_nsteps:
                    env._get_viewer('human')._paused = paused
                
                if t > self.cfg.skel_transform_nsteps:
                    if t == self.cfg.skel_transform_nsteps + 1:
                        viewer = env._get_viewer('human')
                        viewer._paused = paused
                        if save_video:
                            viewer._hide_overlay = True                    
                    else:
                        env._get_viewer('human')._paused = False
                    
                    env.render()
                    if save_video and (t % RENDER_EVERY == 0):
                        glfw.make_context_current(viewer.window)
                        fb_w, fb_h = glfw.get_framebuffer_size(viewer.window)
                        GL.glFinish()
                        data = GL.glReadPixels(0, 0, fb_w, fb_h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
                        frame = np.frombuffer(data, dtype=np.uint8).reshape(fb_h, fb_w, 3)
                        frame = frame[::-1]  

                        if ffmpeg is None:
                            import os
                            os.makedirs("out/videos", exist_ok=True)
                            video_path = f"out/videos/{self.cfg.id}_seed={self.cfg.seed}.mp4"
                            ffmpeg = subprocess.Popen([
                                "ffmpeg", "-y",
                                "-f", "rawvideo", "-vcodec", "rawvideo",
                                "-pix_fmt", "rgb24",
                                "-s", f"{fb_w}x{fb_h}",
                                "-r", str(FPS),
                                "-i", "-",
                                "-an",
                                "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                                "-preset", "slow", "-crf", "32",
                                video_path
                            ], stdin=subprocess.PIPE)

                        ffmpeg.stdin.write(frame.tobytes())
                if done:
                    print("    bodies sample:", [self.env.robot.bodies[i] for i in range(len(self.env.robot.bodies))], 
                        " episode reward:", f"{episode_reward:.2f}", 
                        " custom reward:", f"{custom_reward:.2f}",
                        " episode length:", t+1,
                        " execute reward:", f"{episode_reward-custom_reward:.2f}")
                    break

                state = next_state

        if ffmpeg is not None:
            ffmpeg.stdin.close()
            ffmpeg.wait()
            print(f"[OK] Video saved to: {video_path}")
            
