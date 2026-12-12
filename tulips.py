import math
import os
import shutil
import sys
import time
import numpy as np

FPS = 30
SPEED = 0.7
TILT = 0.25
CAM = 10.0
YC = -0.4
RAMP = " .:-=+*#%@"
PINKS = [(255, 92, 162), (255, 130, 185), (240, 70, 140),
         (255, 160, 200), (255, 105, 150)]
LIGHT = np.array([-0.45, 0.55, -0.7])
LIGHT /= np.linalg.norm(LIGHT)
rng = np.random.default_rng(7)


def rotation_from_y(d):
    d = d / np.linalg.norm(d)
    y = np.array([0.0, 1.0, 0.0])
    v = np.cross(y, d)
    c = float(y @ d)
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def make_head(base, spin):
    nt, nth = 60, 150
    t = np.linspace(0, 1, nt)[:, None]
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)[None, :] + spin
    H, R = 1.7, 0.62

    prof = np.clip(np.sin(np.pi * t ** 0.72), 0, None) ** 0.85
    r = R * prof * (1 + 0.14 * np.cos(3 * th) * t)

    x = r * np.cos(th)
    z = r * np.sin(th)
    y = np.broadcast_to(H * t, (nt, nth))

    drdy = np.gradient(r, axis=0) / (H / (nt - 1))
    n = np.stack([np.broadcast_to(np.cos(th), (nt, nth)),
                  -drdy,
                  np.broadcast_to(np.sin(th), (nt, nth))], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)

    seam = 0.6 + 0.4 * np.sqrt(0.5 + 0.5 * np.cos(3 * th))
    shade = (0.78 + 0.22 * t) * seam
    col = np.array(base, float) * shade[..., None]
    lift = (0.4 * t ** 2)[..., None]
    col = col + (np.array([255, 225, 240]) - col) * lift

    pts = np.stack([x, y, z], -1).reshape(-1, 3)
    return pts, n.reshape(-1, 3), col.reshape(-1, 3)


def make_stem(p0, d):
    bottom = np.array([0.0, -3.7, 0.0])
    c1 = p0 - d * 1.0
    c2 = bottom + np.array([p0[0] * 0.25, 1.6, p0[2] * 0.25])
    u = np.linspace(0, 1, 110)[:, None]
    curve = ((1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * c1
             + 3 * (1 - u) * u ** 2 * c2 + u ** 3 * bottom)
    T = np.gradient(curve, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N1 = np.cross(T, np.array([0.577, 0.577, 0.577]))
    N1 /= np.linalg.norm(N1, axis=1, keepdims=True)
    N2 = np.cross(T, N1)
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = (np.cos(a)[None, :, None] * N1[:, None, :]
            + np.sin(a)[None, :, None] * N2[:, None, :])
    pts = curve[:, None, :] + 0.07 * ring
    col = np.broadcast_to(np.array([60.0, 160.0, 75.0]), pts.shape) \
        * (0.8 + 0.3 * (1 - u))[:, :, None]
    return pts.reshape(-1, 3), ring.reshape(-1, 3), col.reshape(-1, 3)


def make_leaf(gamma, length):
    s = np.linspace(0, 1, 70)[:, None]
    v = np.linspace(-1, 1, 16)[None, :]
    rho = 0.15 + 1.25 * s ** 1.7
    w = 0.36 * np.clip(np.sin(np.pi * s ** 0.75), 0, None) ** 0.7
    et = np.array([-math.sin(gamma), 0.0, math.cos(gamma)])

    x = rho * math.cos(gamma) + v * w * et[0]
    z = rho * math.sin(gamma) + v * w * et[2]
    y = -3.6 + length * s + 0.25 * np.abs(v) * w
    P = np.stack(np.broadcast_arrays(x, y, z), -1)

    dps = np.gradient(P, axis=0)
    dpv = np.gradient(P, axis=1)
    n = np.cross(dps, dpv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9

    mid = (1 - np.abs(v)) ** 2
    dark, light = np.array([35.0, 125.0, 65.0]), np.array([110.0, 205.0, 100.0])
    k = np.clip(0.2 + 0.5 * s + 0.3 * mid, 0, 1)[..., None]
    col = dark * (1 - k) + light * k
    return P.reshape(-1, 3), n.reshape(-1, 3), col.reshape(-1, 3)


def build():
    P, N, C = [], [], []
    for i in range(5):
        if i == 0:
            ph, alpha, beta = np.array([0.0, 1.2, 0.0]), 0.05, 0.0
        else:
            beta = 2 * np.pi * (i - 1) / 4 + 0.4
            alpha = 0.35 + 0.1 * (i % 2)
            ph = np.array([0.95 * math.cos(beta), 0.4 + 0.5 * (i % 2),
                           0.95 * math.sin(beta)])
        d = np.array([math.sin(alpha) * math.cos(beta), math.cos(alpha),
                      math.sin(alpha) * math.sin(beta)])
        Rm = rotation_from_y(d)
        p, n, c = make_head(PINKS[i % len(PINKS)], rng.uniform(0, 6.28))
        P.append(p @ Rm.T + ph)
        N.append(n @ Rm.T)
        C.append(c)
        p, n, c = make_stem(ph, d)
        P.append(p); N.append(n); C.append(c)

    for k in range(6):
        p, n, c = make_leaf(2 * np.pi * k / 6 + 0.3, 2.8 + 0.8 * (k % 2))
        P.append(p); N.append(n); C.append(c)

    return np.concatenate(P), np.concatenate(N), np.concatenate(C)


def make_stars(W, H):
    count = max(1, W * H // 90)
    keys = rng.integers(0, W * H, count)
    phases = rng.uniform(0, 6.28, count)
    return list(zip(keys.tolist(), phases.tolist()))


def render(P, N, C, ang, W, H, tm, stars):
    ca, sa = math.cos(ang), math.sin(ang)
    ct, st = math.cos(TILT), math.sin(TILT)
    Ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    M = Rx @ Ry
    p = P @ M.T
    n = N @ M.T

    f = CAM / (CAM + p[:, 2])
    sy = min(H / 7.4, W / 10.5)
    sx = 2 * sy
    col = np.round(W / 2 + p[:, 0] * f * sx).astype(int)
    row = np.round(H / 2 - (p[:, 1] * f - YC) * sy).astype(int)

    idx = np.nonzero((col >= 0) & (col < W) & (row >= 0) & (row < H))[0]
    key = row[idx] * W + col[idx]
    order = np.lexsort((p[idx, 2], key))
    ks = key[order]
    first = np.ones(len(ks), bool)
    first[1:] = ks[1:] != ks[:-1]
    sel = idx[order[first]]
    keys = ks[first]

    b = 0.3 + 0.7 * np.abs(n[sel] @ LIGHT)
    ci = np.clip((1 + b * (len(RAMP) - 2)).astype(int), 1, len(RAMP) - 1)
    rgb = np.clip(C[sel] * (0.45 + 0.55 * b)[:, None] * 1.15, 0, 255)
    rgb = (rgb.astype(int) // 6) * 6

    chars = [RAMP[i] for i in ci.tolist()]
    cells = dict(zip(keys.tolist(), zip(chars, map(tuple, rgb.tolist()))))

    for k, ph in stars:
        if k in cells:
            continue
        v = 0.5 + 0.5 * math.sin(tm * 2.2 + ph)
        if v > 0.35:
            g = int(90 + 150 * v)
            cells[k] = ("+" if v > 0.9 else ".", (g, g, min(255, g + 30)))

    out = ["\x1b[H"]
    for y in range(H):
        last = None
        base = y * W
        for x in range(W):
            c = cells.get(base + x)
            if c is None:
                out.append(" ")
            else:
                ch, rgbt = c
                if rgbt != last:
                    out.append("\x1b[38;2;%d;%d;%dm" % rgbt)
                    last = rgbt
                out.append(ch)
        out.append("\x1b[0m\n" if y < H - 1 else "\x1b[0m")
    return "".join(out)


def main():
    os.system("")
    P, N, C = build()
    sys.stdout.write("\x1b[?25l\x1b[2J")
    last_size, stars = None, []
    start = time.time()
    try:
        while True:
            t0 = time.time()
            size = shutil.get_terminal_size((100, 40))
            W, H = size.columns, max(10, size.lines - 1)
            if size != last_size:
                sys.stdout.write("\x1b[2J")
                stars = make_stars(W, H)
                last_size = size
            tm = t0 - start
            sys.stdout.write(render(P, N, C, tm * SPEED, W, H, tm, stars))
            sys.stdout.flush()
            time.sleep(max(0.0, 1.0 / FPS - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[2J\x1b[H")
        sys.stdout.flush()


if __name__ == "__main__":
    main()