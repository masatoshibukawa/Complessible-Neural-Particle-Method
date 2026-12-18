"""複数の run を同じ指標で比べる。参照の run を与えると、粒子ごとの差も測る。

使い方(src/ で):
    python3 -m analysis.compare_runs <出力先> <名前>=<run のフォルダ> ... [--ref <run のフォルダ>]
        [--steps 1 40] [--foot-radius 0.01]

出力:
  compare_steps.csv    run とステップごとの指標
  compare_summary.csv  run ごとの計算時間、最後のステップの指標、損失の中央値

ステップごとの指標:
  loss_first, loss_last  そのステップの学習の最初と最後の損失(train_log.log から)
  p_max, p_min [kPa]、x_pmax [m]  圧力の最大・最小と、最大の位置
  foot_mean [kPa]   右壁の足元 (tank_width, 0) から foot-radius 以内の粒子の平均圧力(壁衝突の run のみ)
  rho_dev_pct       密度 rho/rho0 の最大の、1 からのずれ [%]
  x_front, y_top [m]  粒子の x の最大(先端)と y の最大
  v_max [m/s]       速さの最大
  energy_ratio      粒子あたりの (運動 + 位置 + 弾性) エネルギーの平均を、t = 0 の位置エネルギーで割った値。
                    弾性エネルギーは (p/rho0)^2 / (2 c_s^2)
--ref を与えたときの粒子ごとの差(同じ初期配置から同じ順に粒子が並ぶ run どうしに限る):
  pos_rms_H   粒子位置の差の RMS を水柱の高さ H で割った値
  p_rel       圧力の相対 L2 誤差 ||p - p_ref|| / ||p_ref||
  v_rel       速度の相対 L2 誤差
  front_err, top_err [m]  x_front と y_top の、参照との差
"""
import argparse
import os

import numpy as np

from analysis.run_data import G, Run, write_csv


def step_metrics(run, n, ic, e0, foot_radius):
    x, y = ic[:, 0], ic[:, 1]
    p = run.pressure_kpa(ic)
    v2 = ic[:, 2] ** 2 + ic[:, 3] ** 2
    row = dict(p_max=round(float(p.max()), 3), x_pmax=round(float(x[p.argmax()]), 4),
               p_min=round(float(p.min()), 3))
    if run.tank_width is not None:
        foot = np.hypot(x - run.tank_width, y) <= foot_radius
        row['foot_mean'] = round(float(p[foot].mean()), 3) if foot.any() else ''
    energy = (0.5 * v2 + G * y + 0.5 * ic[:, 4] ** 2 / run.cs ** 2).mean()
    row.update(rho_dev_pct=round(float(ic[:, 5].max() - 1) * 100, 3),
               x_front=round(float(x.max()), 5), y_top=round(float(y.max()), 5),
               v_max=round(float(np.sqrt(v2.max())), 3),
               energy_ratio=round(float(energy / e0), 4) if e0 else '')
    return row


def particle_errors(run, a, b):
    """同じ順に並んだ粒子どうしの差。粒子の数が違えば空の辞書を返す。"""
    if a.shape != b.shape:
        return {}
    d = a[:, :2] - b[:, :2]
    dv = a[:, 2:4] - b[:, 2:4]
    return dict(
        pos_rms_H=round(float(np.sqrt((d ** 2).sum(1).mean()) / run.H), 6),
        p_rel=round(float(np.linalg.norm(a[:, 4] - b[:, 4]) / np.linalg.norm(b[:, 4])), 5),
        v_rel=round(float(np.linalg.norm(dv) / max(np.linalg.norm(b[:, 2:4]), 1e-12)), 5),
        front_err=round(float(a[:, 0].max() - b[:, 0].max()), 5),
        top_err=round(float(a[:, 1].max() - b[:, 1].max()), 5))


def compare(runs, ref=None, steps=None, foot_radius=0.01):
    """runs: [(名前, Run)]、ref: Run か None。戻り値: (ステップごとの行, run ごとの行)"""
    series, summary = [], []
    for name, run in runs:
        # 途中から再開した run には IC_t0 が無いので、参照があれば参照の t = 0 を使う
        e0_run = ref if ref is not None else run
        e0 = (G * e0_run.ic(0)[:, 1]).mean() if e0_run.has_ic(0) else None
        losses = run.losses()
        rows = []
        for n in run.steps():
            if n == 0 or (steps and not steps[0] <= n <= steps[1]):
                continue
            ic = run.ic(n)
            loss = losses.get(n, {})
            row = dict(run=name, step=n, t=f'{run.time(n):.3f}',
                       loss_first=loss.get('first', ''), loss_last=loss.get('last', ''))
            row.update(step_metrics(run, n, ic, e0, foot_radius))
            if ref is not None and ref.has_ic(n):
                row.update(particle_errors(run, ic, ref.ic(n)))
            rows.append(row)
        series += rows
        sec = run.seconds()
        ref_sec = ref.seconds() if ref is not None else None
        s = dict(run=name, steps=len(rows), seconds=round(sec, 1) if sec else '',
                 speedup=round(ref_sec / sec, 2) if (sec and ref_sec) else '')
        if rows:
            end = rows[-1]
            s['t_end'] = end['t']
            for k in ('p_max', 'foot_mean', 'x_front', 'y_top', 'energy_ratio',
                      'pos_rms_H', 'p_rel', 'v_rel', 'front_err', 'top_err'):
                if k in end:
                    s[f'{k}_end'] = end[k]
            first = [r['loss_first'] for r in rows if r['loss_first'] != '']
            last = [r['loss_last'] for r in rows if r['loss_last'] != '']
            s['median_loss_first'] = float(np.median(first)) if first else ''
            s['median_loss_last'] = float(np.median(last)) if last else ''
        summary.append(s)
    return series, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out_dir')
    ap.add_argument('runs', nargs='+', metavar='NAME=RUN')
    ap.add_argument('--ref', help='参照の run のフォルダ(粒子ごとの差と計算時間の比の基準)')
    ap.add_argument('--steps', type=int, nargs=2, metavar=('FIRST', 'LAST'))
    ap.add_argument('--foot-radius', type=float, default=0.01, help='足元の圧力を取る半径 [m]')
    a = ap.parse_args(argv)
    runs = []
    for item in a.runs:
        if '=' not in item:
            ap.error(f'"{item}" は 名前=フォルダ の形で書く')
        name, path = item.split('=', 1)
        runs.append((name, Run(path)))
    ref = Run(a.ref) if a.ref else None
    series, summary = compare(runs, ref, a.steps, a.foot_radius)
    os.makedirs(a.out_dir, exist_ok=True)
    write_csv(os.path.join(a.out_dir, 'compare_steps.csv'), series)
    write_csv(os.path.join(a.out_dir, 'compare_summary.csv'), summary)
    print(f'{len(runs)} runs, {len(series)} rows -> {a.out_dir}')


if __name__ == '__main__':
    main()
