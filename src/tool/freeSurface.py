"""alpha-shape による自由表面の動的判定(Shao, Wu, Jia 2023, Mathematics 11, 1805 の INPM)。

粒子の集合から流体の外形を求め、壁に面していない境界の粒子を自由表面とする。

手順:
  1. 全粒子を Delaunay 三角形分割する。
  2. 外接円半径 R = abc / (4A) が alpha_r 未満の三角形だけ残す。
     粒子間隔より大きな三角形は、流体の外の空間をまたいだものとして捨てる。
  3. 残った三角形のうち、1つの三角形にしか属さない辺を境界の辺とする。
  4. 辺の外向き法線を求め、壁から contact 以内にあって壁のほうを向いた辺を「壁の辺」
     として除く。残りの辺の両端が自由表面の粒子である。

壁の判定に法線を使う理由:
  壁からの距離だけで判定すると、壁に沿って上る薄い噴流の面も壁の辺になってしまう。
  噴流の左の面は壁の近くにあっても壁に背を向けているので、本当の自由表面である。
"""
import numpy as np
from scipy.spatial import Delaunay

# 辺の外向き法線と壁の向きの内積がこの値以上なら「壁のほうを向いている」とする(60度以内)
WALL_FACING = 0.5


def tank_walls(width):
    """水槽の壁 (軸, 位置, 壁へ向かう符号) を返す。左 x=0、底 y=0、右 x=width。"""
    return ((0, 0.0, -1), (1, 0.0, -1), (0, float(width), 1))


def detect_free_surface(x, y, alpha_r, walls, contact, facing=WALL_FACING):
    """自由表面の粒子と孤立粒子を真偽配列で返す。

    x, y    : 粒子の座標
    alpha_r : 外接円半径の上限 [m]
    walls   : tank_walls() の形式の壁の一覧
    contact : 壁の辺とみなす壁からの距離 [m]
    facing  : 壁のほうを向いているとみなす内積の下限
    孤立粒子はどの三角形にも属さない粒子(飛沫)で、free には含めず別に返す。
    """
    pts = np.column_stack([np.ravel(x), np.ravel(y)]).astype(np.float64)
    n = len(pts)
    tri = Delaunay(pts).simplices

    p0, p1, p2 = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    a = np.linalg.norm(p1 - p2, axis=1)
    b = np.linalg.norm(p0 - p2, axis=1)
    c = np.linalg.norm(p0 - p1, axis=1)
    area = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                        - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    keep = area > 0
    radius = np.full(len(tri), np.inf)
    radius[keep] = a[keep] * b[keep] * c[keep] / (4.0 * area[keep])
    kept = tri[radius < alpha_r]

    # 各三角形の3辺と、その辺の向かいにある頂点
    edges = np.vstack([kept[:, [0, 1]], kept[:, [1, 2]], kept[:, [2, 0]]])
    opposite = np.concatenate([kept[:, 2], kept[:, 0], kept[:, 1]])
    edges = np.sort(edges, axis=1)
    key = edges[:, 0].astype(np.int64) * n + edges[:, 1]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    border = first[count == 1]
    i, j, k = edges[border, 0], edges[border, 1], opposite[border]

    # 外向き法線: 辺に垂直で、向かいの頂点と反対を向く
    tangent = pts[j] - pts[i]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    inward = np.sum(normal * (pts[k] - pts[i]), axis=1) > 0
    normal[inward] *= -1.0

    on_wall = np.zeros(len(border), dtype=bool)
    for axis, position, sign in walls:
        near = ((np.abs(pts[i, axis] - position) <= contact)
                & (np.abs(pts[j, axis] - position) <= contact))
        on_wall |= near & (sign * normal[:, axis] >= facing)

    free = np.zeros(n, dtype=bool)
    free[i[~on_wall]] = True
    free[j[~on_wall]] = True

    used = np.zeros(n, dtype=bool)
    used[kept.ravel()] = True
    return free, ~used


def off_wall(x, y, isolated, walls, contact):
    """孤立粒子から壁の contact 以内の粒子を除いた真偽配列を返す。

    壁に丸められた粒子は一直線に並ぶので三角形を作れず、孤立粒子に数えられる。
    これらは飛沫ではなく壁の上の粒子である。
    """
    pts = (np.ravel(x), np.ravel(y))
    near = np.zeros(len(pts[0]), dtype=bool)
    for axis, position, _ in walls:
        near |= np.abs(pts[axis] - position) <= contact
    return isolated & ~near
