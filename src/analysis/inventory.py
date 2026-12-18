"""database の中の run を一覧表にする(run のフォルダは読むだけ)。

使い方(src/ で):
    python3 -m analysis.inventory <database のパス> <出力 CSV>

train_log.log を持つフォルダを1つの run とみなす。設定値はログから読み、途中から再開して
値が変わっている場合は "a|b" のように全部書く。IC と重みが何ステップ分あるか、
学習時間の合計(train_time_log.csv)、全体の時間(total_time*.txt)も書く。
"""
import csv
import glob
import os
import re
import sys

import numpy as np
import scipy.io as sio

KEYS = ['model', 'test_case', 'particle_distribution', 'L', 'H', 'dl', 'refine_times', 'eta', 'mu',
        'q', 'dt', 'epoch', 'learning_rate', 'hidden_layers', 'tl_flg', 'early_stopping_flg',
        'tank_width', 'wall_contact_dist', 'free_surface_mode', 'collocation_resample',
        'init_weights_dir', 'predict_only']


def read_log(path):
    vals = {k: [] for k in KEYS}
    steps = 0
    with open(path, errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line.startswith('tstep:'):
                steps += 1
                continue
            for k in KEYS:
                if line.startswith(k + ': '):
                    v = line[len(k) + 2:]
                    if v not in vals[k]:
                        vals[k].append(v)
    return {k: '|'.join(v) if v else 'not found' for k, v in vals.items()}, steps


def indices(folder, pattern):
    out = []
    for p in glob.glob(os.path.join(folder, pattern)):
        m = re.search(r'_t(\d+)\.', os.path.basename(p))
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def span(idx):
    if not idx:
        return 'none'
    gaps = sorted(set(range(idx[0], idx[-1] + 1)) - set(idx))
    return f't{idx[0]}-t{idx[-1]}' + (f' (gaps {len(gaps)})' if gaps else '')


def main(db, out_csv):
    rows = []
    for log in sorted(glob.glob(os.path.join(db, '**', 'train_log.log'), recursive=True)):
        run = os.path.dirname(log)
        vals, steps = read_log(log)
        ic = indices(os.path.join(run, 'ic_bc'), 'IC_t*.mat')
        wt = indices(os.path.join(run, 'weights'), 'weights_t*.pth')
        n_train = n_infer = 'not found'
        try:
            n_infer = sio.loadmat(os.path.join(run, 'ic_bc', 'IC_t0.mat'))['IC'].shape[0]
            n_train = sio.loadmat(os.path.join(run, 'ic_bc', 'BC_t0.mat'))['id_same'].size
        except Exception:
            pass
        csv_path = os.path.join(run, 'train_time_log.csv')
        train_sum = n_csv = ''
        if os.path.exists(csv_path):
            try:
                t = np.loadtxt(csv_path, delimiter=',', ndmin=2)
                train_sum, n_csv = round(float(t[:, 1].sum())), t.shape[0]
            except Exception:
                pass
        totals = {}
        for p in sorted(glob.glob(os.path.join(run, 'total_time*.txt'))):
            with open(p) as f:
                totals[os.path.basename(p)] = f.readline().split()[0]
        row = {'run': os.path.relpath(run, db), 'n_train': n_train, 'n_infer': n_infer,
               'log_steps': steps, 'ic': span(ic), 'weights': span(wt),
               'train_time_sum_s': train_sum, 'train_time_rows': n_csv,
               'total_time_files': '; '.join(f'{k}={v}' for k, v in totals.items()) or 'none'}
        row.update(vals)
        rows.append(row)
    if not rows:
        sys.exit(f'train_log.log が見つからない: {db}')
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'runs ->', out_csv)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
