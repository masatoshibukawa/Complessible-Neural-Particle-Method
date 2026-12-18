"""保存済みの重みで、支配方程式の残差を全粒子について評価する(学習はしない)。cNPM の run のみ。

使い方(src/ で):
    python3 -m analysis.residual <run のフォルダ> <出力先> --steps 40 44 48 [--x-min 0.3]
        [--device cpu] [--chunk 6000]

学習は学習点(BC_t0 の id_same)だけで損失を取る。この道具は、同じ損失の式を学習点以外の
全粒子でも評価し、学習点とそれ以外で残差がどれだけ違うかを調べる。

ステップ n の評価の入力は IC_t{n-1}(学習の入力)、重みは weights_t{n}.pth(学習の最後の重み)。
IC_t{n} は最良の重みの出力なので(simulator.py)、ネットワークの圧力と IC_t{n} の圧力の差
(p_rms_diff_kpa)が小さければ、最後の重みと最良の重みがほぼ同じだと分かる。
学習点の残差の和に学習と同じ倍率 (q+1) を掛けた値(eval_v、eval_rho。model/NPM.py の
compute_Loss)が、train_log.log の最後の損失(log_v、log_rho)と一致することで、この評価が
学習時と同じ式であることを確かめられる。

出力:
  residual_steps.csv     ステップごとの要約
  residual_t{n}.npz      粒子ごとの値。rv: 速度の残差(Runge-Kutta の全段の二乗和)、
                         rr: 密度の残差、grad_p: 圧力勾配の大きさ [kPa/m]、x, y: 入力の座標
"""
import argparse
import os
import sys
from types import SimpleNamespace

import numpy as np

from analysis.run_data import Run, write_csv

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if not hasattr(np, 'Inf'):      # NumPy 2 では np.Inf が無い。model/ は変更しない
    np.Inf = np.inf


class _Quiet:
    def append(self, *_):
        pass


def build_model(run, n, device='cpu'):
    """ステップ n の学習と同じ設定でモデルを作り、weights_t{n}.pth を読み込む。"""
    import torch
    from model.NPM import complessibleNeuralParticleMethods

    s = run.settings
    if s.get('model') != 'cNPM':
        raise ValueError(f'cNPM の run のみ使える(この run は {s.get("model")})')
    q = int(s.get('q', 4))
    id_same = run.bc(0)['id_same'].ravel()
    ic, bc = run.ic(n - 1), run.bc(n - 1)
    x, y = ic[:, 0:1].copy(), ic[:, 1:2].copy()
    u0, rho = ic[:, 2:5].copy(), ic[:, 5:6].copy()
    sim = np.intersect1d(id_same, bc['id_u1_p'])
    lb = np.array([x.min(), y.min()])
    ub = np.array([x.max(), y.max()])
    args = SimpleNamespace(**s)
    args.test_case = run.test_case
    if run.tank_width is not None:
        args.tank_width = run.tank_width
    layers = [2] + list(s['hidden_layers']) + [2 * (q + 1) + 1]
    model = complessibleNeuralParticleMethods(
        id_same, sim, x, y, rho[id_same], u0, layers, run.dt, lb, ub,
        q, float(s['mu']), n, device, os.path.join(SRC, 'IRK'), 0, args, _Quiet(), run.eta, run.H)
    state = torch.load(run.weights_path(n), map_location=device, weights_only=True)
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.model.load_state_dict(state)
    model.model.eval()
    return model, id_same, x, y, u0, rho


def residuals(model, x, y, u0, rho, chunk=6000, device='cpu'):
    """全粒子の残差と、ネットワークの圧力 p/rho0 とその勾配を返す。"""
    import torch

    def t(a, grad=False):
        return torch.tensor(a, dtype=torch.float32, device=device, requires_grad=grad)

    n = len(x)
    rv, rr = np.zeros(n), np.zeros(n)
    p, gx, gy = np.zeros(n), np.zeros(n), np.zeros(n)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        X, Y = t(x[s:e], True), t(y[s:e], True)
        Ux, Uy, R = model.balance_equations(X, Y)
        rv[s:e] = (((Ux - t(u0[s:e, 0:1])) ** 2).sum(1)
                   + ((Uy - t(u0[s:e, 1:2])) ** 2).sum(1)).detach().cpu().numpy()
        rr[s:e] = ((R - t(rho[s:e])) ** 2).sum(1).detach().cpu().numpy()
        X2, Y2 = t(x[s:e], True), t(y[s:e], True)
        ph = model.model(torch.cat([X2, Y2], 1))[:, -1]
        a, b = torch.autograd.grad(ph.sum(), [X2, Y2])
        p[s:e] = ph.detach().cpu().numpy()
        gx[s:e], gy[s:e] = a[:, 0].cpu().numpy(), b[:, 0].cpu().numpy()
    return rv, rr, p, gx, gy


def evaluate(run, n, out_dir, x_min=None, device='cpu', chunk=6000):
    """ステップ n を評価し、npz を書いて要約の1行を返す。"""
    model, id_same, x, y, u0, rho = build_model(run, n, device)
    rv, rr, p_hat, gx, gy = residuals(model, x, y, u0, rho, chunk, device)
    kpa = run.rho0 / 1000.0
    diff = (p_hat - run.ic(n)[:, 4]) * kpa
    grad = np.hypot(gx, gy) * kpa
    is_train = np.zeros(len(x), dtype=bool)
    is_train[id_same] = True
    region = np.ones(len(x), dtype=bool) if x_min is None else x[:, 0] >= x_min
    tr, ot = is_train & region, ~is_train & region
    np.savez_compressed(os.path.join(out_dir, f'residual_t{n}.npz'),
                        rv=rv, rr=rr, grad_p=grad, x=x[:, 0], y=y[:, 0], is_train=is_train)
    parts = run.losses().get(n, {}).get('parts', {})
    q = int(run.settings.get('q', 4))
    q1 = 2 * (q + 1)

    def ratio(a, b):
        return round(float(a / b), 2) if b > 0 else ''

    return dict(
        step=n, t=f'{run.time(n):.3f}',
        log_v=f"{parts['vx'] + parts['vy']:.3e}" if {'vx', 'vy'} <= set(parts) else '',
        eval_v=f'{rv[id_same].sum() * (q + 1):.3e}',
        log_rho=f"{parts['rho']:.3e}" if 'rho' in parts else '',
        eval_rho=f'{rr[id_same].sum() * (q + 1):.3e}',
        p_rms_diff_kpa=round(float(np.sqrt(np.mean(diff ** 2))), 4),
        p_max_diff_kpa=round(float(np.abs(diff).max()), 3),
        n_train=int(tr.sum()), n_other=int(ot.sum()),
        rv_train_mean=f'{rv[tr].mean():.3e}', rv_other_mean=f'{rv[ot].mean():.3e}',
        rv_mean_ratio=ratio(rv[ot].mean(), rv[tr].mean()),
        rv_train_median=f'{np.median(rv[tr]):.3e}', rv_other_median=f'{np.median(rv[ot]):.3e}',
        rv_median_ratio=ratio(np.median(rv[ot]), np.median(rv[tr])),
        rv_train_p99=f'{np.percentile(rv[tr], 99):.3e}', rv_other_p99=f'{np.percentile(rv[ot], 99):.3e}',
        rr_train_mean=f'{rr[tr].mean():.3e}', rr_other_mean=f'{rr[ot].mean():.3e}',
        rr_mean_ratio=ratio(rr[ot].mean(), rr[tr].mean()),
        # 速度の残差を1成分あたりの RMS [m/s] に直した値(中央値の粒子)
        rms_v_train=round(float(np.sqrt(np.median(rv[tr]) / q1)), 4),
        rms_v_other=round(float(np.sqrt(np.median(rv[ot]) / q1)), 4),
        grad_p_max_kpa_per_m=round(float(grad.max()), 1),
        grad_over_rhog=round(float(grad.max() / (run.rho0 * 9.81 / 1000)), 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run')
    ap.add_argument('out_dir')
    ap.add_argument('--steps', type=int, nargs='+', required=True, help='評価するステップ(1 以上)')
    ap.add_argument('--x-min', type=float, help='要約の統計をこの x [m] 以上の粒子に限る')
    ap.add_argument('--device', default='cpu', help='cpu か cuda')
    ap.add_argument('--chunk', type=int, default=6000, help='一度に評価する粒子の数')
    a = ap.parse_args(argv)
    import torch
    if a.device == 'cpu':
        torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
    run = Run(a.run)
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for n in a.steps:
        if n < 1:
            ap.error('ステップは 1 以上(ステップ n の入力に IC_t{n-1} を使う)')
        rows.append(evaluate(run, n, a.out_dir, a.x_min, a.device, a.chunk))
        print(rows[-1], flush=True)
    write_csv(os.path.join(a.out_dir, 'residual_steps.csv'), rows)


if __name__ == '__main__':
    main()
