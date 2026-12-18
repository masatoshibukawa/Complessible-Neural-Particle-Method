"""圧力の急変の線(前線)を初期格子の上で追跡し、物理的な衝撃波と比べる。

使い方(src/ で):
    python3 -m analysis.pressure_front <run のフォルダ> <出力 CSV> [--steps 41 52]
        [--rows 6 60] [--col-min 100] [--margin 3]

推論点が格子状(particle_distribution=grid)の run だけに使える。
初期格子の各行について、隣の列との圧力差が最大の位置を前線とする。線は行ごとに1点ずつ
取れるので、粒子の描画順にも空間の近傍探索にも依存しない。

物理的な衝撃波との比較:
  運動量の保存(ランキン・ユゴニオ条件)から、前線が流体に対して速さ s で動くとき
  圧力の跳びと速度の跳びは |dp| = rho0 * s * |dv| を満たす(speed_from_momentum)。
  状態方程式の音速 c_s より遅い前線は、圧縮性流体の波としては存在できない(speed_over_cs)。
  前線が通り過ぎた側の圧力が通り過ぎる前の側より低い割合が behind_lower_share で、
  1 に近ければ膨張衝撃波の向きであり、p(rho) が下に凸の流体では物理的に現れない。

--rows と --col-min の既定値は、水柱 0.1 x 0.2 m、dl = 0.005、refine_times = 10 の
壁衝突の run(推論点 172 列 x 352 行)で、前線が途切れず追える範囲に合わせたもの。
別の形状では図で前線の位置を見てから決める。
"""
import argparse

import numpy as np

from analysis.run_data import Run, write_csv


def front_columns(P, col_min):
    """各行で隣の列との圧力差が最大の列と、その差を返す(その列と次の列の間に前線がある)。"""
    d = np.abs(np.diff(P[:, col_min:], axis=1))
    return d.argmax(axis=1) + col_min, d.max(axis=1)


def trace(run, steps, rows, col_min=100, margin=3):
    """ステップごとの前線の位置、両側の圧力、動く速さを1行ずつの辞書で返す。"""
    nx = run.grid()[1]
    out, prev = [], None
    for n in steps:
        ic = run.ic(n)
        P = run.to_grid(run.pressure_kpa(ic))
        x, y = run.to_grid(ic[:, 0]), run.to_grid(ic[:, 1])
        vx, vy = run.to_grid(ic[:, 2]), run.to_grid(ic[:, 3])
        cols, size = front_columns(P, col_min)
        r = rows
        c = cols[r]
        ok = (c - margin >= col_min) & (c + 1 + margin <= nx - 1)
        r, c = r[ok], c[ok]
        if r.size == 0:          # 線が右端の列に張り付いていて両側を読めない時刻
            out.append(dict(t=f'{run.time(n):.3f}', rows=0))
            prev = cols
            continue
        p_ahead = P[r, c - margin]           # 前線がこれから通る側
        p_behind = P[r, c + 1 + margin]      # 前線が通り過ぎた側
        gap = np.hypot(x[r, c + 1] - x[r, c], y[r, c + 1] - y[r, c])
        spacing = np.hypot(x[r, c - margin] - x[r, c - margin - 1],
                           y[r, c - margin] - y[r, c - margin - 1])
        dv = np.hypot(vx[r, c + 1 + margin] - vx[r, c - margin],
                      vy[r, c + 1 + margin] - vy[r, c - margin])
        row = dict(
            t=f'{run.time(n):.3f}', rows=len(r), col_median=int(np.median(c)),
            col_min=int(c.min()), col_max=int(c.max()),
            jump_median_kpa=round(float(np.median(size[r])), 3),
            jump_max_kpa=round(float(size[r].max()), 3),
            p_ahead=round(float(np.median(p_ahead)), 3),
            p_behind=round(float(np.median(p_behind)), 3),
            behind_lower_share=round(float((p_behind < p_ahead).mean()), 3),
            gap_mm=round(float(np.median(gap)) * 1e3, 3),
            spacing_ahead_mm=round(float(np.median(spacing)) * 1e3, 3),
            dv_median=round(float(np.median(dv)), 3))
        if prev is not None:
            shift = prev[r] - c                    # 1ステップで前線が通過した列の数
            s_fluid = shift * spacing / run.dt     # 流体に対する前線の速さ [m/s]
            s_rh = np.abs(p_behind - p_ahead) * 1000 / (run.rho0 * np.maximum(dv, 1e-6))
            row.update(cols_per_step=round(float(np.median(shift)), 2),
                       speed_vs_fluid=round(float(np.median(s_fluid)), 3),
                       speed_from_momentum=round(float(np.median(s_rh)), 3),
                       speed_over_cs=round(float(np.median(s_fluid)) / run.cs, 4))
        else:
            row.update(cols_per_step='', speed_vs_fluid='', speed_from_momentum='', speed_over_cs='')
        prev = cols
        out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run')
    ap.add_argument('out_csv')
    ap.add_argument('--steps', type=int, nargs=2, metavar=('FIRST', 'LAST'),
                    help='追跡するステップの範囲(両端を含む)。既定は IC のある全ステップ')
    ap.add_argument('--rows', type=int, nargs=2, default=(6, 60), metavar=('FIRST', 'LAST'),
                    help='追跡する格子の行(下から数える、両端を含む)')
    ap.add_argument('--col-min', type=int, default=100, help='これより左の列は見ない')
    ap.add_argument('--margin', type=int, default=3, help='前線の両側の値を読むときに離す列数')
    a = ap.parse_args(argv)
    run = Run(a.run)
    if run.grid() is None:
        ap.error('推論点が格子状でない(または IC_t0.mat が無い)run には使えない')
    steps = [n for n in run.steps() if n > 0]
    if a.steps:
        steps = [n for n in steps if a.steps[0] <= n <= a.steps[1]]
    rows = np.arange(a.rows[0], a.rows[1] + 1)
    write_csv(a.out_csv, trace(run, steps, rows, a.col_min, a.margin))
    print(f'{len(steps)} steps -> {a.out_csv}')


if __name__ == '__main__':
    main()
