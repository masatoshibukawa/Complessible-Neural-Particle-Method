"""1つの run の出力フォルダを読む。設定値はコードに書かず、train_log.log から読む。

run のフォルダの中身(simulator.py が書くもの):
    train_log.log        先頭に main.py の引数が "名前: 値" で並び、続いてステップごとの学習の記録
    ic_bc/IC_t{n}.mat    ステップ n の全粒子の値。列は x, y, vx, vy, p/rho0, rho/rho0
    ic_bc/BC_t{n}.mat    学習点(id_same)と境界の粒子番号
    weights/weights_t{n}.pth  ステップ n の学習の最後の重み
    total_time.txt       計算全体の時間 [s]
"""
import ast
import csv
import glob
import os
import re

import numpy as np
import scipy.io as sio

G = 9.81


def _value(text):
    """"0.005" や "[50, 50]" を数やリストに直す。直せなければ文字列のまま返す。"""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def read_settings(log_path):
    """train_log.log の先頭(最初の "tstep:" より前)の設定を辞書で返す。"""
    settings = {}
    with open(log_path, errors='ignore') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('tstep:'):
                break
            m = re.match(r'^(\w+): (.*)$', line)
            if m:
                settings[m.group(1)] = _value(m.group(2))
    return settings


def read_losses(log_path):
    """ステップごとの Adam の損失を返す。

    戻り値: {ステップ: {'first': 最初の損失, 'last': 最後の損失, 'last_epoch': そのエポック,
                        'parts': 最後の損失の内訳 {'p', 'rho', 'vx', 'vy'}}}
    同じステップが2回記録されている(再開した)ときは、後の記録を使う。
    """
    out, step = {}, None
    pat = re.compile(r'Adam : Epoch (\d+), Loss (\S+?),(.*)$')
    with open(log_path, errors='ignore') as f:
        for line in f:
            m = re.match(r'tstep: (\d+)', line)
            if m:
                step = int(m.group(1))
                out[step] = {}
                continue
            m = pat.search(line)
            if m and step is not None:
                rec = out[step]
                loss = float(m.group(2))
                rec.setdefault('first', loss)
                rec['last'] = loss
                rec['last_epoch'] = int(m.group(1))
                rec['parts'] = {k.lower(): float(v) for k, v in
                                re.findall(r'Loss_(\w+) (\S+?)(?:,|$)', m.group(3))}
    return {k: v for k, v in out.items() if v}


def write_csv(path, rows):
    """辞書のリストを CSV に書く。列は全行の鍵を初めて出た順に並べる。"""
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='')
        w.writeheader()
        w.writerows(rows)


class Run:
    """1つの run。物理量の換算に要る値は設定から計算する。"""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.log_path = os.path.join(self.path, 'train_log.log')
        self.settings = read_settings(self.log_path)
        s = self.settings
        self.model = s.get('model', '')
        self.test_case = s.get('test_case', 'damBreak')
        self.L, self.H, self.dl = float(s['L']), float(s['H']), float(s['dl'])
        self.dt = float(s['dt'])
        self.rho0 = float(s.get('rho_init', 997.0))
        self.eta = float(s.get('eta', 0.01))
        # 状態方程式の音速(model/NPM.py と同じ式): c_s = sqrt(2 g H) / sqrt(eta)
        self.cs = np.sqrt(2 * G * self.H) / np.sqrt(self.eta)
        self.tank_width = None
        if self.test_case == 'damBreak_wall':
            w = float(s.get('tank_width', 0.0))
            self.tank_width = w if w > 0 else 4.0 * self.L   # main.py と同じ既定値
        self._grid = 'unknown'

    # ---- ファイルを読む ------------------------------------------------
    def steps(self):
        """IC_t{n}.mat があるステップ番号を小さい順に返す。"""
        out = []
        for p in glob.glob(os.path.join(self.path, 'ic_bc', 'IC_t*.mat')):
            m = re.search(r'IC_t(\d+)\.mat$', p)
            if m:
                out.append(int(m.group(1)))
        return sorted(out)

    def has_ic(self, n):
        return os.path.exists(os.path.join(self.path, 'ic_bc', f'IC_t{n}.mat'))

    def ic(self, n):
        return sio.loadmat(os.path.join(self.path, 'ic_bc', f'IC_t{n}.mat'))['IC']

    def bc(self, n):
        return sio.loadmat(os.path.join(self.path, 'ic_bc', f'BC_t{n}.mat'))

    def weights_path(self, n):
        return os.path.join(self.path, 'weights', f'weights_t{n}.pth')

    def losses(self):
        return read_losses(self.log_path)

    def seconds(self):
        """total_time.txt の計算時間 [s]。無ければ None。"""
        p = os.path.join(self.path, 'total_time.txt')
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return float(f.readline().split()[0])

    def time(self, n):
        return n * self.dt

    # ---- 換算 ----------------------------------------------------------
    def pressure_kpa(self, ic):
        """IC の第5列 p/rho0 を kPa に直す。"""
        return ic[:, 4] * self.rho0 / 1000.0

    # ---- 推論点の格子 --------------------------------------------------
    def grid(self):
        """推論点が格子状(particle_distribution=grid)なら (行数, 列数, 先頭の欠け) を返す。

        粒子は下の行から順に、各行は左から並ぶ。init.py は原点の1点を除くことがあり、
        そのとき先頭の欠けは 1 になる。格子でなければ None を返す。
        """
        if self._grid == 'unknown':
            self._grid = None
            if self.has_ic(0):
                ic0 = self.ic(0)
                n = len(ic0)
                row0 = int(np.sum(ic0[:, 1] == ic0[:, 1].min()))
                if n % row0 == 0:
                    self._grid = (n // row0, row0, 0)
                elif (n + 1) % (row0 + 1) == 0:
                    self._grid = ((n + 1) // (row0 + 1), row0 + 1, 1)
        return self._grid

    def to_grid(self, values):
        """粒子ごとの値を初期格子 (行, 列) の配列に並べ直す。欠けた点は NaN にする。"""
        g = self.grid()
        if g is None:
            raise ValueError('推論点が格子状でない run には使えない')
        ny, nx, skip = g
        out = np.full(nx * ny, np.nan)
        out[skip:] = values
        return out.reshape(ny, nx)
