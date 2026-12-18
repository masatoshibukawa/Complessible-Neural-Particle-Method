"""PySPH で、水柱 0.1 x 0.2 m の崩壊と右壁 x = 0.4 m への衝突を解く(wcNPM との比較用の参照解)。

pysph/examples/dam_break_2d.py の設定を、wcNPM の壁衝突ケース(test_case=damBreak_wall)に
合わせたもの。PySPH(https://github.com/pypr/pysph)が別に要る。

    python benchmark/pysph_dam_break_wall.py --openmp --scheme {wcsph,sisph} --dx 0.005 --tf 0.4 -d <出力先>

物性は wcNPM と同じ: rho0 = 997、mu = 0.001016、g = 9.81、音速 19.81 m/s(sqrt(2gH)/sqrt(eta)、eta = 0.01)。
t < 約0.2 s は壁に触れないので、1本の計算から開放の 0.2 s と衝突の 0.4 s の時間が取れる。
経過時間と診断値を <出力先>/timing.csv に 0.005 s ごとに書く。足元の圧力は
analysis/compare_runs.py の foot_mean と同じ定義(右壁の足元から半径 0.01 m の粒子の平均)。
形状を変えるときは、下の定数 W、HF、LF を書き換える。
"""
import csv
import os
import time

import numpy as np
from pysph.base.kernels import QuinticSpline, WendlandQuintic
from pysph.base.utils import get_particle_array
from pysph.solver.application import Application
from pysph.sph.integrator import PECIntegrator
from pysph.sph.isph.sisph import SISPHScheme
from pysph.sph.scheme import SchemeChooser, WCSPHScheme

G = 9.81
RHO0 = 997.0
NU = 0.001016 / RHO0
W, HF, LF = 0.4, 0.2, 0.1      # 右壁の位置、水柱の高さと幅
TANK_H = 1.6
CS = np.sqrt(2 * G * HF) / np.sqrt(0.01)
VREF = np.sqrt(2 * G * HF)
GAMMA = 7.0
HDX = 1.3
LAYERS = 4
FOOT_R = 0.01
SAMPLE = 0.005


class DamBreakWall(Application):
    def add_user_options(self, group):
        group.add_argument('--dx', type=float, default=0.005, dest='dx')
        group.add_argument('--fixed-dt', action='store_true', dest='fixed_dt',
                           help='WCSPH を dt = 0.125 h / c0 の固定にする')

    def consume_user_options(self):
        self.dx = self.options.dx
        self.h = HDX * self.dx
        self.next_sample = 0.0
        self.t_start = None
        self.rows = []

    def create_scheme(self):
        wcsph = WCSPHScheme(['fluid'], ['boundary'], dim=2, rho0=RHO0, c0=CS, h0=0.0065,
                            hdx=HDX, gy=-G, alpha=0.1, beta=0.0, gamma=GAMMA,
                            hg_correction=True, update_h=True)
        sisph = SISPHScheme(fluids=['fluid'], solids=['boundary'], dim=2, nu=NU, c0=CS,
                            rho0=RHO0, alpha=0.05, gy=-G, pref=RHO0 * CS ** 2,
                            internal_flow=False, hg_correction=True, gtvf=True, symmetric=True)
        return SchemeChooser(default='wcsph', wcsph=wcsph, sisph=sisph)

    def configure_scheme(self):
        tf = 0.4                 # コマンドの --tf で上書きできる
        if self.options.scheme == 'wcsph':
            self.scheme.configure(h0=self.h, hdx=HDX)
            self.scheme.configure_solver(
                integrator_cls=PECIntegrator, kernel=WendlandQuintic(dim=2),
                adaptive_timestep=not self.options.fixed_dt, n_damp=50, fixed_h=False,
                dt=0.125 * self.h / CS, tf=tf, pfreq=10 ** 8)
        else:
            self.scheme.configure_solver(
                kernel=QuinticSpline(dim=2), dt=0.125 * self.h / VREF, tf=tf,
                adaptive_timestep=False, pfreq=10 ** 8)

    def create_particles(self):
        dx = self.dx
        nx, ny = int(round(LF / dx)), int(round(HF / dx))
        xf, yf = np.meshgrid((np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dx)
        xf, yf = xf.ravel(), yf.ravel()
        layer = (np.arange(LAYERS) + 0.5) * dx
        ys = (np.arange(int(TANK_H / dx)) + 0.5) * dx
        xs = (np.arange(int(round(W / dx))) + 0.5) * dx
        xb, yb = [], []
        for d in layer:
            xb += [np.full_like(ys, -d), np.full_like(ys, W + d), xs]
            yb += [ys, ys, np.full_like(xs, -d)]
        cx = np.r_[-layer, W + layer]
        gx, gy = np.meshgrid(cx, -layer)
        xb, yb = np.concatenate(xb + [gx.ravel()]), np.concatenate(yb + [gy.ravel()])
        m = RHO0 * dx * dx
        fluid = get_particle_array(name='fluid', x=xf, y=yf, h=self.h, m=m, rho=RHO0)
        boundary = get_particle_array(name='boundary', x=xb, y=yb, h=self.h, m=m, rho=RHO0)
        self.scheme.setup_properties([fluid, boundary])
        print(f'fluid {fluid.get_number_of_particles()}, boundary {boundary.get_number_of_particles()}')
        return [fluid, boundary]

    def post_step(self, solver):
        t = solver.t
        if self.t_start is None:
            self.t_start = time.time()
        if t < self.next_sample:
            return
        self.next_sample += SAMPLE
        f = self.particles[0]
        x, y, p = f.get('x'), f.get('y'), f.get('p')
        v2 = f.get('u') ** 2 + f.get('v') ** 2
        foot = np.hypot(x - W, y) <= FOOT_R
        self.rows.append(dict(
            t=round(float(t), 6), wall_s=round(time.time() - self.t_start, 3), steps=solver.count,
            x_tip=float(x.max()), y_top=float(y.max()), p_max_kpa=float(p.max()) / 1e3,
            foot_kpa=float(p[foot].mean()) / 1e3 if foot.any() else '',
            v_max=float(np.sqrt(v2.max())),
            energy=float((0.5 * v2 + G * y).mean()), n=len(x)))
        with open(os.path.join(self.output_dir, 'timing.csv'), 'w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)


if __name__ == '__main__':
    DamBreakWall().run()
