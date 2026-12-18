"""テストの共通設定。src/ は変更せず、読み込み先と描画の設定だけをここで行う。"""
import os
import sys

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
if not hasattr(np, 'Inf'):      # ログインノードの NumPy 2 向け(コンテナの NumPy では不要)
    np.Inf = np.inf

# 既存の run と比べるテストが読む database。環境変数 WCNPM_DATABASE で変えられる。
# 無ければ、そのテストは飛ばす(他の環境でも残りのテストは動く)。
DATABASE = os.environ.get(
    'WCNPM_DATABASE',
    os.path.expanduser('~/1_NPM/database/Complessible-Neural-Particle-Method_develop'))
requires_database = pytest.mark.skipif(not os.path.isdir(DATABASE),
                                       reason=f'既存の run が無い: {DATABASE}')
