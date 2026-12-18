"""フラグが既定のとき、初期条件が既存の run と完全に一致することを確かめる。"""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.io
from conftest import DATABASE, requires_database

import tool.init as init

KEYS = ('id_same', 'id_u1_x', 'id_u1_y', 'id_u1_p', 'id_free_x', 'id_free_y', 'id_free_p')


@requires_database
@pytest.mark.parametrize('run,test_case', [('cNPM_damBreak_wall', 'damBreak_wall'),
                                           ('cNPM_grid_rev', 'damBreak')])
def test_initial_condition_matches_existing_run(tmp_path, run, test_case):
    args = SimpleNamespace(L=0.1, H=0.2, dl=0.005, t_max=1, t_start=0, dt=0.005, refine_times=10,
                           particle_distribution='grid', random_seed=42, test_case=test_case)
    (tmp_path / 'ic').mkdir()
    (tmp_path / 'fig').mkdir()
    out = init.dam_break_initialize(str(tmp_path / 'ic'), str(tmp_path / 'fig'), args)
    id_same, id_free_x, id_u1_x, id_free_y, id_u1_y, id_free_p, id_u1_p, x, y, _ = out
    new = dict(id_same=id_same, id_u1_x=id_u1_x, id_u1_y=id_u1_y, id_u1_p=id_u1_p,
               id_free_x=id_free_x, id_free_y=id_free_y, id_free_p=id_free_p)
    ic = scipy.io.loadmat(f'{DATABASE}/{run}/ic_bc/IC_t0.mat')['IC']
    bc = scipy.io.loadmat(f'{DATABASE}/{run}/ic_bc/BC_t0.mat')
    assert np.array_equal(ic[:, 0:1], x) and np.array_equal(ic[:, 1:2], y)
    for k in KEYS:
        assert np.array_equal(bc[k].ravel(), np.asarray(new[k]).ravel()), k


def test_new_flags_default_to_previous_behaviour(monkeypatch):
    import main
    monkeypatch.setattr(sys, 'argv', ['main.py'])
    args = main.arg_parser()
    assert args.free_surface_mode == 'static'
    assert args.collocation_resample == 0
    assert args.alpha_constrain == 'training'


def test_alpha_mode_is_only_for_the_wall_case(monkeypatch):
    import main
    monkeypatch.setattr(sys, 'argv', ['main.py', '--free_surface_mode', 'alpha'])
    with pytest.raises(SystemExit):
        main.arg_parser()
