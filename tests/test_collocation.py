"""学習点の入れ替え(案B)のテスト。既定では従来どおり何も起きないことも確かめる。"""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model.NPM import complessibleNeuralParticleMethods

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')


class Quiet:
    def append(self, *_):
        pass


def build(n=400, m=40):
    rng = np.random.default_rng(1)
    x = rng.random((n, 1)) * 0.1 + 0.01
    y = rng.random((n, 1)) * 0.1 + 0.01
    u0 = np.c_[x, 2 * y, np.zeros(n)]        # 速度を座標の関数にして対応のずれを検出する
    rho = 1 + y * 0.01
    id_same = np.arange(0, n, n // m)
    args = SimpleNamespace(test_case='damBreak_wall', tank_width=0.4, learning_rate=1e-3,
                           early_stopping_patience=100, early_stopping_flg=0, rho_init=997.0)
    torch.manual_seed(0)
    model = complessibleNeuralParticleMethods(
        id_same, id_same[:3], x, y, rho[id_same], u0, [2, 8, 8, 11], 0.005,
        np.array([0.0, 0.0]), np.array([0.2, 0.2]), 4, 0.001, 2, 'cpu',
        os.path.join(SRC, 'IRK'), 0, args, Quiet(), 0.01, 0.2)
    return model, x, y, u0, rho, id_same


def test_default_keeps_the_training_points_fixed():
    model, *_ = build()
    before = model.x0_t.detach().clone()
    model.train(3)
    assert torch.equal(model.x0_t.detach(), before)


def test_resampling_changes_points_but_keeps_their_number_and_data():
    model, x, y, u0, rho, id_same = build()
    model.set_collocation_pool(x, y, u0, rho, interval=1, seed=7)
    before = model.x0_t.detach().clone()
    model.train(2)
    xs = model.x0_t.detach().numpy().ravel()
    assert xs.shape[0] == len(id_same)
    assert not torch.equal(model.x0_t.detach(), before)
    ys = model.y0_t.detach().numpy().ravel()
    ux = model.u0_x_t.detach().numpy().ravel()
    uy = model.u0_y_t.detach().numpy().ravel()
    r = model.rho0_t.detach().numpy().ravel()
    assert np.allclose(ux, xs, atol=1e-6)            # 速度の値が同じ粒子のものか
    assert np.allclose(uy, 2 * ys, atol=1e-6)
    assert np.allclose(r, 1 + ys * 0.01, atol=1e-6)
    assert len(np.unique(xs)) == len(xs)             # 同じ粒子を重複して選ばない


def test_resampling_uses_the_final_weights_for_prediction():
    # 入れ替えると損失の値を比べられないので、最良の重みの選択は使わない
    model, x, y, u0, rho, _ = build()
    model.set_collocation_pool(x, y, u0, rho, interval=1, seed=7)
    model.train(5)
    for k, v in model.model.state_dict().items():
        assert torch.equal(v, model.best_parameters[k]), k


def test_pressure_constraint_points_are_not_resampled():
    model, x, y, u0, rho, _ = build()
    model.set_collocation_pool(x, y, u0, rho, interval=1, seed=7)
    before = model.x1_p_t.detach().clone()
    model.train(2)
    assert torch.equal(model.x1_p_t.detach(), before)
