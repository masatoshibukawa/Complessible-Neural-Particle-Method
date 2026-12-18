"""src/analysis/ の解析の道具のテスト。小さな人工の run を作って確かめる。"""
import csv
import os

import numpy as np
import pytest
import scipy.io
from conftest import DATABASE, requires_database

from analysis import compare_runs, inventory, pressure_front
from analysis.run_data import Run, read_losses, read_settings

DT, H, RHO0 = 0.005, 0.2, 997.0

LOG_HEAD = """model: cNPM
hidden_layers: [50, 50, 50, 50]
test_case: damBreak_wall
tank_width: 0.4
L: 0.1
H: 0.2
dl: 0.005
rho_init: 997.0
mu: 0.001016
eta: 0.01
q: 4
dt: 0.005
debug: False
database_path: /tmp/db
"""


def step_log(n, first, last):
    return (f'tstep: {n}\ndevice : cpu\n'
            f'Adam : Epoch 0, Loss {first:.3e}, Loss_p 1.0e+00, Loss_rho 1.0e+00, Loss_vx 1.0e+00, Loss_vy 1.0e+00\n'
            f'Adam : Epoch 100, Loss {last:.3e}, Loss_p 1.0e-01, Loss_rho 2.0e-01, Loss_vx 3.0e-01, Loss_vy 4.0e-01\n'
            'elapsed_time: 1.0\n')


def make_run(root, name, ics, skip_origin=True, seconds=100.0, head=LOG_HEAD):
    """ics: ステップごとの IC 配列のリスト。ステップ 0 から順に保存する。"""
    run = root / name
    (run / 'ic_bc').mkdir(parents=True)
    log = head + ''.join(step_log(n, 10.0 * n, 0.1 * n) for n in range(1, len(ics)))
    (run / 'train_log.log').write_text(log)
    (run / 'total_time.txt').write_text(f'{seconds} s\n')
    for n, ic in enumerate(ics):
        scipy.io.savemat(run / 'ic_bc' / f'IC_t{n}.mat', {'IC': ic})
    scipy.io.savemat(run / 'ic_bc' / 'BC_t0.mat', {'id_same': np.arange(0, len(ics[0]), 3)})
    return str(run)


def grid_ic(nx, ny, dx=0.01, skip_origin=True):
    """格子状の IC(列: x, y, vx, vy, p/rho0, rho/rho0)。原点を除くこともできる。"""
    x, y = np.meshgrid(dx * np.arange(nx), dx * np.arange(ny))
    ic = np.zeros((nx * ny, 6))
    ic[:, 0], ic[:, 1], ic[:, 5] = x.ravel(), y.ravel(), 1.0
    return ic[1:] if skip_origin else ic


# ---- 設定とログを読む ----------------------------------------------------

def test_settings_are_read_with_types_and_stop_at_first_step(tmp_path):
    path = make_run(tmp_path, 'r', [grid_ic(4, 3)] * 2)
    s = read_settings(os.path.join(path, 'train_log.log'))
    assert s['hidden_layers'] == [50, 50, 50, 50] and s['dt'] == 0.005 and s['q'] == 4
    assert s['debug'] is False and s['database_path'] == '/tmp/db'
    assert 'device' not in s                 # tstep: より後の行は設定ではない


def test_losses_keep_first_last_and_parts_and_prefer_the_later_record(tmp_path):
    log = tmp_path / 'train_log.log'
    log.write_text(LOG_HEAD + step_log(1, 5.0, 0.5) + step_log(2, 6.0, 0.6) + step_log(2, 7.0, 0.7))
    out = read_losses(str(log))
    assert out[1]['first'] == 5.0 and out[1]['last'] == 0.5 and out[1]['last_epoch'] == 100
    assert out[1]['parts'] == {'p': 0.1, 'rho': 0.2, 'vx': 0.3, 'vy': 0.4}
    assert out[2]['first'] == 7.0             # 再開して同じステップを2回解いたときは後の記録


def test_run_derives_sound_speed_and_default_tank_width(tmp_path):
    run = Run(make_run(tmp_path, 'r', [grid_ic(4, 3)] * 2))
    assert run.cs == pytest.approx(np.sqrt(2 * 9.81 * 0.2) / np.sqrt(0.01))
    assert run.tank_width == 0.4
    head = LOG_HEAD.replace('tank_width: 0.4', 'tank_width: 0.0')
    run = Run(make_run(tmp_path, 'r0', [grid_ic(4, 3)] * 2, head=head))
    assert run.tank_width == pytest.approx(0.4)          # 0 以下なら 4L(main.py と同じ)


@pytest.mark.parametrize('skip', [True, False])
def test_grid_is_detected_with_or_without_the_origin(tmp_path, skip):
    ic = grid_ic(7, 5, skip_origin=skip)
    run = Run(make_run(tmp_path, 'r', [ic, ic]))
    assert run.grid() == (5, 7, 1 if skip else 0)
    g = run.to_grid(ic[:, 0])
    assert np.isnan(g[0, 0]) == skip
    assert np.allclose(g[2, :], 0.01 * np.arange(7))     # 各行は左から並ぶ


# ---- 前線の追跡 ----------------------------------------------------------

def test_front_columns_finds_the_largest_jump():
    P = np.zeros((3, 10))
    P[:, 6:] = 2.0
    P[1, 8:] = 5.0
    cols, size = pressure_front.front_columns(P, col_min=2)
    assert list(cols) == [5, 7, 5] and list(size) == [2.0, 3.0, 2.0]


def test_front_moving_one_column_per_step_into_low_pressure(tmp_path):
    nx, ny = 30, 6
    ics = []
    for n in range(3):
        ic = grid_ic(nx, ny)
        col = np.arange(1, nx * ny) % nx
        ic[:, 4] = np.where(col >= 20 - n, 2.0, 0.0)      # 右側が高圧、前線は毎ステップ1列ずつ左へ
        ics.append(ic)
    run = Run(make_run(tmp_path, 'r', ics))
    rows = pressure_front.trace(run, [1, 2], np.arange(1, ny), col_min=2, margin=2)
    assert rows[0]['col_median'] == 18 and rows[1]['col_median'] == 17
    assert rows[1]['cols_per_step'] == 1.0
    assert rows[1]['speed_vs_fluid'] == pytest.approx(0.01 / DT)
    assert rows[1]['behind_lower_share'] == 0.0           # 通り過ぎた側(右)が高い = 圧縮の向き
    assert rows[1]['jump_median_kpa'] == pytest.approx(2.0 * RHO0 / 1000, abs=1e-3)


# ---- run の比較 ----------------------------------------------------------

def moving_run(tmp_path, name, shift, seconds):
    ics = []
    for n in range(3):
        ic = grid_ic(10, 8)
        ic[:, 0] += shift * n
        ic[:, 4] = 1.0 + 0.1 * n + ic[:, 1]
        ics.append(ic)
    return make_run(tmp_path, name, ics, seconds=seconds)


def test_identical_run_has_zero_error_and_shifted_run_has_the_shift(tmp_path):
    ref = Run(moving_run(tmp_path, 'ref', 0.0, 400.0))
    same = Run(moving_run(tmp_path, 'same', 0.0, 100.0))
    moved = Run(moving_run(tmp_path, 'moved', 0.004, 200.0))
    series, summary = compare_runs.compare([('same', same), ('moved', moved)], ref)
    s = {r['run']: r for r in summary}
    assert s['same']['pos_rms_H_end'] == 0 and s['same']['p_rel_end'] == 0
    assert s['moved']['pos_rms_H_end'] == pytest.approx(0.008 / H, rel=1e-4)   # ステップ 2 で 2 x 0.004
    assert s['moved']['front_err_end'] == pytest.approx(0.008)
    assert s['same']['speedup'] == 4.0 and s['moved']['speedup'] == 2.0
    row = [r for r in series if r['run'] == 'same' and r['step'] == 2][0]
    assert row['loss_first'] == 20.0 and row['loss_last'] == pytest.approx(0.2)
    assert 'foot_mean' in row                    # 壁衝突の run には足元の圧力がある


def test_energy_ratio_is_one_for_a_resting_column_without_pressure(tmp_path):
    ic = grid_ic(10, 8)
    run = Run(make_run(tmp_path, 'r', [ic, ic]))
    series, _ = compare_runs.compare([('r', run)])
    assert series[0]['energy_ratio'] == 1.0


def test_compare_cli_writes_both_tables(tmp_path):
    a = moving_run(tmp_path, 'a', 0.0, 10.0)
    out = tmp_path / 'out'
    compare_runs.main([str(out), f'a={a}', '--ref', a])
    assert (out / 'compare_steps.csv').exists() and (out / 'compare_summary.csv').exists()


# ---- 一覧表 --------------------------------------------------------------

def test_inventory_lists_each_run_with_its_settings(tmp_path):
    db = tmp_path / 'db'
    make_run(db, 'p/a', [grid_ic(4, 3)] * 3)
    make_run(db, 'p/b', [grid_ic(4, 3)] * 2)
    out = tmp_path / 'inv.csv'
    inventory.main(str(db), str(out))
    rows = {r['run']: r for r in csv.DictReader(open(out))}
    assert set(rows) == {'p/a', 'p/b'}
    assert rows['p/a']['ic'] == 't0-t2' and rows['p/a']['log_steps'] == '2'
    assert rows['p/a']['tank_width'] == '0.4' and rows['p/a']['model'] == 'cNPM'


# ---- 残差(既存の run と重みが要る) ----------------------------------------

@requires_database
def test_residual_on_training_points_matches_the_logged_loss(tmp_path):
    pytest.importorskip('torch')
    from analysis import residual
    run = Run(os.path.join(DATABASE, 'cNPM_damBreak_wall'))
    row = residual.evaluate(run, 10, str(tmp_path))
    assert float(row['eval_v']) == pytest.approx(float(row['log_v']), rel=1e-2)
    assert float(row['eval_rho']) == pytest.approx(float(row['log_rho']), rel=1e-2)
    assert (tmp_path / 'residual_t10.npz').exists()
