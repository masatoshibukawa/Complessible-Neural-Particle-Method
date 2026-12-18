import os
import copy
import time
import torch
import scipy.io
import numpy as np
from model.NPM import *
from tool.plot import plot, plot_loss_adam, plot_loss_lbfgs
from tool.updateWall import updateWall
from tool.freeSurface import detect_free_surface, off_wall, tank_walls

class Simulator:
    def __init__(self, path_dir, device, args, logger):
        '''Initial conditions'''
        self.args             = args
        self.eta              = args.eta 
        self.height           = args.H
        self.mu               = args.mu
        self.q                = args.q
        self.lbfgs_flg        = args.lbfgs_flg
        self.tl_flg           = args.tl_flg
        self.epoch            = args.epoch
        self.model_name       = args.model
        self.hidden_layers    = args.hidden_layers
        self.device           = device
        self.ic_bc_dir_path   = path_dir["ic_bc"]
        self.figure_dir_path  = path_dir["figure"]
        self.weights_dir_path = path_dir["weights"]
        self.loss_dir_path    = path_dir["loss"]
        self.IRK_dir_path     = path_dir["IRK"]
        self.this_dir_path    = os.path.dirname(os.path.abspath(__file__))
        self.logger           = logger
    
    def _applyRightWall(self, x, id_u1_x, id_u1_p_init, u0):
        '''右壁 x = W に到達した粒子の境界条件を切り替える（test_case=damBreak_wall）

        距離関数が x = W で 0 になるので vx は壁上で厳密に 0 であり、粒子が壁を
        通り抜けることは原理的にない。ただし2つの後処理が必要になる。

        (1) 座標の丸め
            Runge-Kutta の段の重ね合わせによる数値誤差でわずかに x > W となると、
            距離関数 D_x = -4x^2/W^2 + 4x/W が負に転じて vx の符号が反転し、
            粒子が壁の外へ弾き飛ばされて発散する。x > W の粒子を W に丸め、
            x 固定粒子として登録することでこれを防ぐ。

        (2) 自由表面拘束の解除
            id_u1_p_init は初期状態で自由表面（上面 y=H と水柱右端 x=L）にあった
            粒子の集合で、そこには p=0 が課される。水柱右端の粒子は崩壊後の先端と
            なり、やがて右壁に衝突する。壁に押し付けられた粒子はもはや自由表面では
            なく、そこに p=0 を課し続けると衝撃圧がゼロに固定されてしまう。壁から
            wall_contact_dist（既定値は粒子間隔 dl）以内に入った粒子を自由表面から
            外し、圧力を支配方程式に決めさせる。

            判定は毎ステップ「初期の自由表面集合」から作り直す。累積的に削除すると
            遡上した水塊が壁から離れて落下するときに自由表面へ戻せなくなるため。
            ※ 接触判定距離は本ケース唯一のモデル化上の任意パラメータなので、
              --wall_contact_dist で変更できるようにしてある。
        '''
        W        = float(self.args.tank_width)
        contact  = float(self.args.wall_contact_dist)

        # (1) 壁を越えた粒子を壁上に丸めて x 固定にする
        over = np.where(x[:, 0] > W)[0]
        if over.size:
            x[over, 0]  = W
            u0[over, 0] = 0.0
            id_u1_x     = np.unique(np.concatenate([id_u1_x, over]))
            self.logger.append(f'right wall: clamped {over.size} particles to x = {W:.5f}')

        # (2) 壁に接触している粒子を自由表面（p=0）から外す
        base     = id_u1_p_init.flatten()
        touching = np.where(x[:, 0] >= W - contact)[0]
        kept     = np.setdiff1d(base, touching)
        if kept.size != base.size:
            self.logger.append(
                f'right wall: {base.size - kept.size} of {base.size} free-surface particles '
                f'are in contact (within {contact:.5f} m of the wall); {kept.size} remain free')
        # 元の形状 (1, N) を保って保存側・読み込み側の想定を崩さない
        id_u1_p = kept.reshape(1, -1) if id_u1_p_init.ndim == 2 else kept

        return x, id_u1_x, id_u1_p, u0

    def _detectFreeSurface(self, x, y):
        '''alpha-shape で自由表面の粒子を求める（free_surface_mode=alpha のみ）

        全粒子の配置から判定する。学習点だけで判定すると、引き伸ばされた薄い層で
        間隔が広がり、内部の粒子まで表面と判定してしまうため。孤立粒子は飛沫として
        自由表面に含める。
        '''
        walls = tank_walls(self.args.tank_width)
        free, isolated = detect_free_surface(
            x, y, self.args.alpha_coef * self.args.dl, walls, self.args.wall_contact_dist)
        self.logger.append(f'alpha-shape: {free.sum()} surface, {isolated.sum()} isolated particles')
        if self.args.alpha_isolated == 'off_wall':
            isolated = off_wall(x, y, isolated, walls, self.args.wall_contact_dist)
            self.logger.append(f'alpha-shape: {isolated.sum()} isolated particles off the walls')
        return np.where(free | isolated)[0].reshape(1, -1)

    def runDamBreak(self):
        '''Read time step from file'''
        TempDisc   = scipy.io.loadmat(self.ic_bc_dir_path + '/timeStep.mat')
        dt         = TempDisc['dt'][0,0]
        idt        = TempDisc['idt'][0]
        t_step     = int(idt[0])
        idt        = np.delete(idt, 0)
        scipy.io.savemat(self.ic_bc_dir_path + '/timeStep.mat', {'dt': dt, 'idt': idt})

        for arg in vars(self.args):
            self.logger.append(f'{arg}: {getattr(self.args, arg)}')
        self.logger.append('tstep: %d' % t_step)

        '''Read model parameter from file'''
        IC = scipy.io.loadmat(self.ic_bc_dir_path + '/IC_t' + str(t_step-1) + '.mat')['IC']
        BC = scipy.io.loadmat(self.ic_bc_dir_path + '/BC_t' + str(t_step-1) + '.mat')

        '''Initial conditions'''
        x        = IC[:, 0].flatten()[:, None]
        y        = IC[:, 1].flatten()[:, None]
        u0       = IC[:, 2:5] # vx:2, vy:3, p:4
        rho0     = IC[:, 5].flatten()[:, None]

        '''Boundary conditions'''
        id_u1_x   = BC['id_u1_x'][0]
        id_u1_y   = BC['id_u1_y'][0]
        id_u1_p   = BC['id_u1_p']
        id_free_p = BC['id_free_p']
        id_free_x = BC['id_free_x'][0]
        id_free_y = BC['id_free_y'][0]
        id_same   = BC['id_same'][0]

        # 右壁ありダム崩壊では、壁との接触判定を毎ステップ「初期の自由表面集合」から
        # 作り直すため、削られていない集合を別に持ち回る（初回は id_u1_p 自身が初期集合）。
        id_u1_p_init = BC['id_u1_p_init'] if 'id_u1_p_init' in BC else id_u1_p

        free_surface_mode = getattr(self.args, 'free_surface_mode', 'static')
        if free_surface_mode == 'alpha':
            # BC に保存された集合を使わず、読み込んだ粒子位置から作り直す。
            # これにより静的タグの BC_tN から再開しても最初のステップから動的判定になる。
            id_u1_p = self._detectFreeSurface(x, y)

        sim_id_u1_p = np.intersect1d(id_same, id_u1_p) # (59) 自由表面に接している粒子のインデックス
        if free_surface_mode == 'alpha':
            if self.args.alpha_constrain == 'all':
                sim_id_u1_p = id_u1_p.flatten()
            self.logger.append(f'alpha-shape: p=0 on {sim_id_u1_p.size} points')

        '''Lower and upper bounds'''
        lb = np.array([np.min(x), np.min(y)])
        ub = np.array([np.max(x), np.max(y)])

        '''build model'''
        if self.model_name == "NPM":
            #layers = [2, 60, 60, (3*(self.q+1)-1)]
            layers = [2] + self.hidden_layers + [(3*(self.q+1)-1)]
            Model = NeuralParticleMethods(
                    id_same, sim_id_u1_p,
                    x, y, rho0[id_same], u0,
                    layers, dt, lb, ub,
                    self.q, self.mu, t_step, self.device,
                    self.IRK_dir_path, self.lbfgs_flg, self.args, self.logger
                    )
        elif self.model_name == "gNPM":
            #layers = [2, 50, 50, 50, 50, (2*(self.q+1)+1)]
            layers = [2] + self.hidden_layers + [(2*(self.q+1)+1)]
            Model = generalNeuralParticleMethods(
                    id_same, sim_id_u1_p,
                    x, y, rho0[id_same], u0,
                    layers, dt, lb, ub,
                    self.q, self.mu, t_step, self.device,
                    self.IRK_dir_path, self.lbfgs_flg, self.args, self.logger
                    )
        elif self.model_name == "gNPM_advance":
            #layers = [2, 50, 50, 50, 50, (2*(self.q+1)+1)]
            layers = [2] + self.hidden_layers + [(2*(self.q+1)+1)]
            Model = generalNeuralParticleMethods_advance(
                    id_same, sim_id_u1_p,
                    x, y, rho0[id_same], u0,
                    layers, dt, lb, ub,
                    self.q, self.mu, t_step, self.device,
                    self.IRK_dir_path, self.lbfgs_flg, self.args, self.logger
                    )
        elif self.model_name == "cNPM":
            layers = [2] + self.hidden_layers + [(2*(self.q+1)+1)]
            Model = complessibleNeuralParticleMethods(
                    id_same, sim_id_u1_p,
                    x, y, rho0[id_same], u0,
                    layers, dt, lb, ub,
                    self.q, self.mu, t_step, self.device,
                    self.IRK_dir_path, self.lbfgs_flg, self.args, self.logger,
                    self.eta, self.height)
        elif self.model_name == "cNPM_advance":
            layers = [2] + self.hidden_layers + [(3*(self.q+1))]
            Model = complessibleNeuralParticleMethods_advance(
                    id_same, sim_id_u1_p,
                    x, y, rho0[id_same], u0,
                    layers, dt, lb, ub,
                    self.q, self.mu, t_step, self.device,
                    self.IRK_dir_path, self.lbfgs_flg, self.args, self.logger,
                    self.eta, self.height)
        else:
            assert False, "Model name is not correct"

        collocation_resample = getattr(self.args, 'collocation_resample', 0)
        if collocation_resample > 0:
            Model.set_collocation_pool(x, y, u0, rho0, collocation_resample,
                                       self.args.random_seed + t_step)

        # 事前学習を行う
        init_weights_dir = getattr(self.args, 'init_weights_dir', '')
        if init_weights_dir and "cNPM" in self.model_name:
            # 再利用の検証: 別の run の同じステップの重みを初期値にする
            params_file_path = os.path.join(init_weights_dir, f"weights_t{t_step}.pth")
            weight_params    = torch.load(params_file_path, weights_only=True)
            Model.model.load_state_dict(weight_params)
            Model.best_parameters = copy.deepcopy(Model.model.state_dict())
            self.logger.append(f'Initial weights loaded from {params_file_path}')
        elif t_step > 1 and self.tl_flg and "cNPM" in self.model_name:
            params_file_name = f"weights_t{t_step - 1}.pth"
            params_file_path = os.path.join(self.weights_dir_path, params_file_name)
            weight_params    = torch.load(params_file_path, weights_only=True)
            Model.model.load_state_dict(weight_params)
            self.logger.append('Pre-trained model loaded')

        # 学習を行う
        start_time   = time.time()
        if getattr(self.args, 'predict_only', 0):
            losses_adam = []
            self.logger.append('predict_only: training skipped')
        else:
            losses_adam  =  Model.train(self.epoch)
        elapsed_time = time.time() - start_time
        self.logger.append('elapsed_time: %.2f' % elapsed_time)
        torch.cuda.empty_cache()

        # 重み、損失を保存
        Model.save_model(os.path.join(self.weights_dir_path, 'weights_t' + str(t_step) + '.pth'))
        np.save(os.path.join(self.loss_dir_path, 'losses_adam_t' + str(t_step) + '.npy'), losses_adam)
        #plot_loss_adam(losses_adam,   self.loss_dir_path, t_step)

        ''' valiables explanation
        U1_x        : 次のステップのx速度 (60543, 5)
        U1_y        : 次のステップのy速度 (60543, 5)
        divU_out    : div v              (60543, 1)
        detF        : det F              (60543, 1)
        x_out       : 次のステップのx座標 (60543, 1)
        y_out       : 次のステップのy座標 (60543, 1)
        P_hat      : 次のステップの圧力  (60543, 1)
        '''

        predicted_states = Model.predict(x, y)
        
        U1_x     = predicted_states[0].detach().to('cpu').numpy()
        U1_y     = predicted_states[1].detach().to('cpu').numpy()
        x_out    = predicted_states[4].detach().to('cpu').numpy()
        y_out    = predicted_states[5].detach().to('cpu').numpy()
        P_hat    = predicted_states[6].detach().to('cpu').numpy()
        
        if "cNPM" in self.model_name:
            rho_out  = predicted_states[7].detach().to('cpu').numpy()
        else:
            divU_out = predicted_states[2].detach().to('cpu').numpy()
            rho_out  = rho0.copy()
        
        """
        Shape of U1_x    : (6843, 5)
        Shape of U1_y    : (6843, 5)
        Shape of divU_out: (6843, 1)
        Shape of x_out   : (6843, 1)
        Shape of y_out   : (6843, 1)
        Shape of P_hat   : (6843, 5)
        Shape of rho_out : (6843, 5)
        """

        '''Update solution
        U_x_plot    : 次のステップのx速度, n+1のみ (60543, 1)
        U_y_plot    : 次のステップのy速度, n+1のみ (60543, 1)
        '''

        U_x_plot   = np.zeros((len(y), 1))
        U_y_plot   = np.zeros((len(y), 1))
        P_plot     = np.zeros((len(y), 1))  
        rho_plot   = np.zeros((len(y), 1))

        U_x_plot[:, 0] = np.transpose(U1_x[:, self.q]).copy()
        U_y_plot[:, 0] = np.transpose(U1_y[:, self.q]).copy()
        P_plot         = P_hat.copy()
        rho_plot       = rho_out.copy()

        u0[id_free_x, 0] = U_x_plot[id_free_x, 0].copy() # 境界条件に該当しない全ての粒子の速度を更新
        u0[id_free_y, 1] = U_y_plot[id_free_y, 0].copy() # 境界条件に該当しない全ての粒子の速度を更新
        u0[:, 2]         = P_hat[:, 0].copy()            # 全粒子の圧力を更新
        
        '''Update coordinates (x,y) and density'''
        x[id_free_x] = x_out[id_free_x].copy()# 自由粒子のx座標を更新
        y[id_free_y] = y_out[id_free_y].copy() # 自由粒子のy座標を更新

        '''Update index list'''
        # 壁に接している粒子のインデックスを更新,境界での反射やその他の挙動を管理する
        # 静水圧タンクでは流体が静止したままで、壁も自由表面も移動しないため、
        # ダム崩壊専用のコーナー処理（updateWall）と自由表面の除外処理は行わない。
        # これらを適用すると v=0 でも条件 u0[:,1]<=0 が成立して右下コーナー粒子が
        # x 固定から外れてしまい、右側壁が壊れる。
        test_case = getattr(self.args, 'test_case', 'damBreak')
        if test_case == 'damBreak_wall':
            # 左壁のコーナー処理はダム崩壊と共通なので適用する。
            x, y, id_u1_x, id_u1_y, u0 = updateWall(x, y, id_u1_x, id_u1_y, u0)
            # 右壁の接触判定はダム崩壊専用の id_u1_p 削除ループとは別物なので、
            # そちらは実行せずに専用処理を行う（あのループは左壁 x<1e-3 に到達した
            # 粒子を想定しており、id_u1_p の形状 (1, N) にも依存している）。
            x, id_u1_x, id_u1_p, u0 = self._applyRightWall(x, id_u1_x, id_u1_p_init, u0)
            if free_surface_mode == 'alpha':
                id_u1_p = self._detectFreeSurface(x, y)
        elif test_case != 'hydrostatic':
            x, y, id_u1_x, id_u1_y, u0 = updateWall(x, y, id_u1_x, id_u1_y, u0)

            for iter in range(0, id_u1_p.shape[0]):
                if(x[iter]<1e-3):
                    id_u1_p = np.delete(id_u1_p, iter)

        id_free_x = np.arange(0, len(x), 1)
        id_free_x = np.delete(id_free_x, id_u1_x)

        id_free_y = np.arange(0, len(y), 1)
        id_free_y = np.delete(id_free_y, id_u1_y)

        '''Plot field'''
        U_mag_plot = np.sqrt(np.square(U_x_plot) + np.square(U_y_plot))

        plot(x, y, P_plot, 'pressure_t', self.figure_dir_path, t_step, lb, ub, self.args)
        plot(x, y, U_x_plot, 'x-velocity_t', self.figure_dir_path, t_step, lb, ub, self.args)
        plot(x, y, U_y_plot, 'y-velocity_t', self.figure_dir_path, t_step, lb, ub, self.args)
        plot(x, y, U_mag_plot, 'velocity_magnitude_t', self.figure_dir_path, t_step, lb, ub, self.args)
        plot(x[id_u1_p], y[id_u1_p], P_plot[id_u1_p], 'p-boun_t', self.figure_dir_path, t_step, lb, ub, self.args)
        plot(x[id_u1_x], y[id_u1_x], U_y_plot[id_u1_x], 'x-boun_t', self.figure_dir_path, t_step, lb, ub, self.args)
        plot(x[id_u1_y], y[id_u1_y], U_x_plot[id_u1_y], 'y-boun_t', self.figure_dir_path, t_step, lb, ub, self.args)

        if "cNPM" in self.model_name:
            plot(x, y, rho_plot, 'density_t', self.figure_dir_path, t_step, lb, ub, self.args)
        else:
            plot(x, y, divU_out[:, -1], 'divergence_t', self.figure_dir_path, t_step, lb, ub, self.args)

        '''Save result to file'''
        if "cNPM" in self.model_name:
            if P_hat.shape[1] == 1:
                P_hat = P_hat.reshape(-1, 1)  # P_hatを2次元に変換

        IC = np.concatenate((x, y, u0, rho_out), axis=1)
        BC_out = {'id_same': id_same,
                  'id_u1_x': id_u1_x,
                  'id_u1_y': id_u1_y,
                  'id_u1_p': id_u1_p,
                  'id_free_x': id_free_x,
                  'id_free_y': id_free_y,
                  'id_free_p': id_free_p}
        if test_case == 'damBreak_wall':
            # 壁との接触判定の基準となる、削られていない初期の自由表面集合。
            # これが無いと次ステップで「一度接触した粒子」を自由表面に戻せない。
            BC_out['id_u1_p_init'] = id_u1_p_init
        scipy.io.savemat(os.path.join(self.ic_bc_dir_path, 'IC_t' + str(t_step) + '.mat'),
                        {'IC': IC})
        scipy.io.savemat(os.path.join(self.ic_bc_dir_path, 'BC_t' + str(t_step) + '.mat'), BC_out)

        return elapsed_time