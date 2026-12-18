#!/bin/bash
#SBATCH --partition=ga80-1gpu
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --job-name=cNPM_hydro
#
# 追加の検証ケース: 静水圧タンク (hydrostatic tank)
#
# ダム崩壊と同一の計算領域・粒子配置・物性値・RK次数のまま、右側面 x=L を
# 自由表面ではなく壁とすることで流体を静止状態に保つ。得られた圧力場を
# 解析解 p(y) = rho_0 * g * (H - y) と直接比較できる。
#
# ダム崩壊ケースとの差分は --test_case / --init_hydrostatic のみ。他のパラメータは
# ダム崩壊 run（cNPM_grid の実行ログ）と一致させてある。
#
# --init_hydrostatic 1 … 初期状態を静水圧平衡に置き、それを維持できるか
#                        （＝非物理的な圧力振動を出さないか）を検証する。
#                        p=0 から始めると閉じた容器に重力を突然かけた形になり、
#                        c_s = 19.8 m/s の音響過渡が励起されて評価が濁るため。
# 想定所要時間: 1ステップあたり約 1500 s × 20 ステップ ≒ 8 時間（GV100 実測から外挿）

singularity exec --nv --bind /cfca-work \
    "$HOME/1_NPM/pytorch_22.01-py3.sif" \
    python main.py \
    --test_case hydrostatic \
    --init_hydrostatic 1 \
    --eta 0.01 \
    --dt 0.005 \
    --t_max 20 \
    --L 0.1 \
    --H 0.2 \
    --dl 0.005 \
    --epoch 12000 \
    --refine_times 4 \
    --hidden_layers 50 50 50 50 \
    --result_directory_name cNPM_hydrostatic \
    --model cNPM \
    --database_path "$HOME/1_NPM/database" \
    --tl_flg 1 \
    --early_stopping_flg 0 \
    --early_stopping_patience 10000
