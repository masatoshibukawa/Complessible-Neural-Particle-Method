"""学習済みネットワークの順伝播だけの時間を測る(学習はしない)。

使い方(src/ で):
    python3 benchmark/inference_time.py [--layers 2 50 50 50 50 11] [--n 799 60543]
        [--repeat 200] [--device cuda cpu]

同じ構造で乱数の重みのネットワークを使う。時間は重みの値に依らない。ネットワークの出力を
得る時間だけで、粒子の移動やファイルの保存は含まない。GPU は同期してから時間を読む。
--layers の既定値は cNPM(隠れ層 50 x 4、q = 4)の構造で、出力は 2(q+1)+1 = 11。
--n の既定値は、水柱 0.1 x 0.2 m、dl = 0.005 の学習点(799)と推論点(60,543)の数。
"""
import argparse
import time

import torch
import torch.nn as nn


def network(layers):
    mods = []
    for a, b in zip(layers[:-1], layers[1:]):
        mods += [nn.Linear(a, b), nn.Tanh()]
    return nn.Sequential(*mods[:-1])


def bench(layers, device, n, repeat=200, warmup=20):
    """1回の順伝播の平均時間 [s] を返す。"""
    m = network(layers).to(device).eval()
    x = torch.rand(n, layers[0], device=device)
    with torch.no_grad():
        for _ in range(warmup):
            m(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        a = time.perf_counter()
        for _ in range(repeat):
            m(x)
        if device == 'cuda':
            torch.cuda.synchronize()
    return (time.perf_counter() - a) / repeat


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--layers', type=int, nargs='+', default=[2, 50, 50, 50, 50, 11])
    ap.add_argument('--n', type=int, nargs='+', default=[799, 60543], help='一度に入力する点の数')
    ap.add_argument('--repeat', type=int, default=200)
    ap.add_argument('--device', nargs='+', help='既定は使える cuda と cpu の両方')
    a = ap.parse_args(argv)
    devices = a.device or (['cuda'] if torch.cuda.is_available() else []) + ['cpu']
    for d in devices:
        name = torch.cuda.get_device_name(0) if d == 'cuda' else 'cpu'
        for n in a.n:
            print(f'{d} {name} n={n}: {bench(a.layers, d, n, a.repeat) * 1e3:.3f} ms/forward', flush=True)


if __name__ == '__main__':
    main()
