#!/usr/bin/env python3
"""LUT17 调参器：载入灰片/样张 + .S5L，实时预览套用效果，调好后导出新 .S5L。

参数与相机菜单一致：强度 / 暗部阈值 / 暗部输入色度门槛 / 高光阈值。
只在 PC 上改 17^3/33^3 色度表，导出时重算 CRC32，可直接放回 D:\\LUT 使用。
"""
import os
import struct
import sys
import zlib

import numpy as np
from PIL import Image, ImageFile, ImageOps, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ImageFile.LOAD_TRUNCATED_IMAGES = True   # 允许打开被截断的 JPEG（早期 bug 留下的样张）

S5L_MAGIC = 0x314C3553
S5L_HDR = 64
BEEF_BYTES = 1472 * 2
PREVIEW_W = 760


def load_s5l(path):
    """读取 S5L1 文件，返回头部、9^3 取景表(beef)与 3D 色度节点。"""
    with open(path, "rb") as f:
        blob = f.read()
    magic, _ver, flags, _crc = struct.unpack_from("<IIII", blob, 0)
    if magic != S5L_MAGIC:
        raise ValueError("不是 S5L1 文件")
    grid = 33 if (flags & 4) else 17
    count = grid ** 3
    nodes = np.frombuffer(blob, dtype="<u4", count=count, offset=S5L_HDR + BEEF_BYTES).astype(np.uint32)
    return {
        "blob": blob,
        "flags": flags,
        "grid": grid,
        "nodes": nodes.copy(),
        "beef": blob[S5L_HDR:S5L_HDR + BEEF_BYTES],
        "name": path,
    }


def parse_cube(path):
    """解析 Adobe .cube（3D 或 1D），返回 RGB 表 [b][g][r][3]（0..1）与域名。"""
    title, size, one = "", 0, 0
    dmin, dmax = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    vals = []
    with open(path, "r", errors="ignore") as f:
        for raw in f:
            s = raw.strip()
            if not s or s[0] == "#":
                continue
            u = s.upper()
            if u.startswith("TITLE"):
                title = s.split('"')[1] if '"' in s else s[6:].strip()
            elif u.startswith("LUT_3D_SIZE"):
                size = int(s.split()[1])
            elif u.startswith("LUT_1D_SIZE"):
                one = int(s.split()[1])
            elif u.startswith("DOMAIN_MIN"):
                dmin = [float(x) for x in s.split()[1:4]]
            elif u.startswith("DOMAIN_MAX"):
                dmax = [float(x) for x in s.split()[1:4]]
            else:
                p = s.split()
                if len(p) >= 3:
                    try:
                        vals.append((float(p[0]), float(p[1]), float(p[2])))
                    except ValueError:
                        pass
    arr = np.array(vals, np.float64)
    if one and not size:
        g = np.linspace(0.0, 1.0, one)
        grid = np.linspace(0.0, 1.0, 33)
        r = np.interp(grid, g, arr[:, 0])
        gg = np.interp(grid, g, arr[:, 1])
        b = np.interp(grid, g, arr[:, 2])
        rgb = np.stack(np.meshgrid(b, gg, r, indexing="ij"), -1)
        return rgb, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), title
    if size <= 1:
        raise ValueError("cube 缺少 LUT_3D_SIZE")
    rgb = arr.reshape(size, size, size, 3)     # r 变化最快
    return rgb, tuple(dmin), tuple(dmax), title


def parse_vlt(path):
    """解析松下 .vlt（文本，# 注释，LUT_3D_SIZE n，整数 0..4095，r 变化最快）。"""
    size, title, vals = 0, "", []
    with open(path, "r", errors="ignore") as f:
        for raw in f:
            s = raw.strip()
            if not s or s[0] == "#":
                continue
            u = s.upper()
            if u.startswith("LUT_3D_SIZE"):
                size = int(s.split()[1])
                continue
            p = s.split()
            if len(p) >= 3:
                try:
                    vals.append((float(p[0]) / 4095.0, float(p[1]) / 4095.0, float(p[2]) / 4095.0))
                except ValueError:
                    pass
    if size <= 1:
        raise ValueError("vlt 缺少 LUT_3D_SIZE")
    return np.array(vals, np.float64).reshape(size, size, size, 3), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), title


def sample_rgb(lut, r, g, b):
    """三线性采样 RGB 表，lut 索引 [b][g][r]，输入 0..1。"""
    n = lut.shape[0]

    def idx(v):
        f = np.clip(v, 0.0, 1.0) * (n - 1)
        i0 = np.clip(f.astype(np.int32), 0, n - 2)
        return i0, f - i0

    ri, tr = idx(r)
    gi, tg = idx(g)
    bi, tb = idx(b)
    out = np.zeros(r.shape + (3,), np.float64)
    for db in (0, 1):
        for dg in (0, 1):
            for dr in (0, 1):
                w = (tr if dr else 1 - tr) * (tg if dg else 1 - tg) * (tb if db else 1 - tb)
                out += lut[bi + db, gi + dg, ri + dr] * w[..., None]
    return out


def rgb_lut_to_table(rgb, dmin, dmax, grid=33):
    """把 RGB LUT 转成相机的 YCbCr→YCbCr 节点表（33^3，索引 [cr][cb][y]）。"""
    c = np.linspace(0.0, 255.0, grid)
    cb = c.reshape(1, -1, 1)
    cr = c.reshape(-1, 1, 1)
    y = c.reshape(1, 1, -1)
    y = np.broadcast_to(y, (grid, grid, grid))
    cb = np.broadcast_to(cb, (grid, grid, grid))
    cr = np.broadcast_to(cr, (grid, grid, grid))
    r = y + 1.402 * (cr - 128.0)
    g = y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0)
    b = y + 1.772 * (cb - 128.0)

    def nrm(v, lo, hi):
        return np.clip((v / 255.0 - lo) / max(hi - lo, 1e-9), 0.0, 1.0)

    out = sample_rgb(rgb, nrm(r, dmin[0], dmax[0]), nrm(g, dmin[1], dmax[1]), nrm(b, dmin[2], dmax[2])) * 255.0
    oy = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    ocb = -0.168736 * out[..., 0] - 0.331264 * out[..., 1] + 0.5 * out[..., 2] + 128.0
    ocr = 0.5 * out[..., 0] - 0.418688 * out[..., 1] - 0.081312 * out[..., 2] + 128.0
    return np.stack([np.clip(oy, 0, 255), np.clip(ocb, 0, 255), np.clip(ocr, 0, 255)], -1)


def nodes_to_lut(nodes, grid):
    """节点顺序 [cr][cb][y]，每节点 4B = Y | Cb<<8 | Cr<<16。"""
    y = (nodes & 0xFF).astype(np.float32)
    cb = ((nodes >> 8) & 0xFF).astype(np.float32)
    cr = ((nodes >> 16) & 0xFF).astype(np.float32)
    return np.stack([y, cb, cr], axis=1).reshape(grid, grid, grid, 3)


def pchip_lut(points):
    """单调三次 Hermite 插值，把控制点转成 256 项查表（类似 PS 曲线，无过冲）。"""
    pts = sorted(points)
    x = np.array([p[0] for p in pts], np.float64)
    y = np.array([p[1] for p in pts], np.float64)
    xs = np.arange(256.0)
    if len(x) < 2:
        return xs
    if len(x) == 2:
        return np.interp(xs, x, y)
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros_like(y)
    for i in range(1, len(y) - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0], m[-1] = d[0], d[-1]
    idx = np.clip(np.searchsorted(x, xs) - 1, 0, len(x) - 2)
    t = (xs - x[idx]) / h[idx]
    t2, t3 = t * t, t * t * t
    out = ((2 * t3 - 3 * t2 + 1) * y[idx] + (t3 - 2 * t2 + t) * h[idx] * m[idx]
           + (-2 * t3 + 3 * t2) * y[idx + 1] + (t3 - t2) * h[idx] * m[idx + 1])
    return np.clip(out, 0.0, 255.0)


def _curve_map(v, lut):
    return np.interp(np.clip(v, 0, 255), np.arange(256.0), lut)


def apply_curves(table, curves):
    """把 RGB 曲线烘焙进 3D 表：节点输出 YCbCr→RGB→曲线→YCbCr。"""
    if not curves:
        return table
    luts = {k: pchip_lut(v) for k, v in curves.items() if v and len(v) >= 2}
    if not luts:
        return table
    y = table[..., 0]
    cb = table[..., 1] - 128.0
    cr = table[..., 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    if "rgb" in luts:
        r, g, b = _curve_map(r, luts["rgb"]), _curve_map(g, luts["rgb"]), _curve_map(b, luts["rgb"])
    if "r" in luts:
        r = _curve_map(r, luts["r"])
    if "g" in luts:
        g = _curve_map(g, luts["g"])
    if "b" in luts:
        b = _curve_map(b, luts["b"])
    ny = 0.299 * r + 0.587 * g + 0.114 * b
    ncb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    ncr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack([ny, np.clip(ncb, 0, 255), np.clip(ncr, 0, 255)], -1)


def build_table(lut, pct, lo, hi, guard, curves=None):
    """按当前参数重建色度表：强度回掺 → RGB 曲线 → 暗部/高光中性保护。"""
    g = lut.shape[0]
    step = 256.0 / (g - 1)
    coords = np.arange(g, dtype=np.float32) * step
    coords[-1] = 255.0
    icb = coords.reshape(1, g, 1)
    icr = coords.reshape(g, 1, 1)
    idy = coords.reshape(1, 1, g)

    a = pct / 100.0
    out = lut * a
    out[..., 0] += (1.0 - a) * idy
    out[..., 1] += (1.0 - a) * icb
    out[..., 2] += (1.0 - a) * icr

    out = apply_curves(out, curves)

    oy = out[..., 0]
    t = np.zeros_like(oy)
    if lo > 0:
        x = np.clip((lo - oy) * 256.0 / lo, 0.0, 256.0)
        t_lo = 16.0 * np.sqrt(x)                      # 平方根曲线，与插件一致
        near = (np.abs(icb - 128.0) <= guard) & (np.abs(icr - 128.0) <= guard)
        t = np.where(near, t_lo, 0.0)
    if hi < 255:
        xh = np.clip((oy - hi) * 256.0 / max(255 - hi, 1), 0.0, 256.0)
        t = np.maximum(t, xh)

    w = (t / 256.0)[..., None]
    out[..., 1:] = out[..., 1:] * (1.0 - w) + 128.0 * w
    return np.clip(out, 0.0, 255.0)


def apply_table(rgb, table):
    """三线性插值套表（用于预览），输入输出均为 0..255 RGB。"""
    g = table.shape[0]
    step = 256.0 / (g - 1)
    arr = rgb.astype(np.float32)
    r, gg, b = arr[..., 0], arr[..., 1], arr[..., 2]
    yy = 0.299 * r + 0.587 * gg + 0.114 * b
    cb = -0.168736 * r - 0.331264 * gg + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * gg - 0.081312 * b + 128.0

    def idx(v):
        f = np.clip(v / step, 0.0, g - 1.001)
        i0 = f.astype(np.int32)
        return i0, np.minimum(i0 + 1, g - 1), f - i0

    iy, iy1, ty = idx(yy)
    icb, icb1, tcb = idx(cb)
    icr, icr1, tcr = idx(cr)
    out = np.zeros(yy.shape + (3,), np.float32)
    for dy in (0, 1):
        for dc in (0, 1):
            for dr in (0, 1):
                w = (ty if dy else 1 - ty) * (tcb if dc else 1 - tcb) * (tcr if dr else 1 - tcr)
                v = table[icr1 if dr else icr, icb1 if dc else icb, iy1 if dy else iy]
                out += v * w[..., None]
    oy, ocb, ocr = out[..., 0], out[..., 1] - 128.0, out[..., 2] - 128.0
    rr = oy + 1.402 * ocr
    g2 = oy - 0.344136 * ocb - 0.714136 * ocr
    bb = oy + 1.772 * ocb
    return np.clip(np.stack([rr, g2, bb], -1), 0, 255).astype(np.uint8)


def _slot_off():
    """从插件源码读取 9^3 取景表槽位映射，避免在工具里复制 729 个常量。"""
    import re
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "plugins", "lut17.c")
    with open(p, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    m = re.search(r"BEEF9_SLOT_OFF\[729\]\s*=\s*\{(.*?)\};", txt, re.S)
    if not m:
        raise RuntimeError("无法从 lut17.c 解析 BEEF9_SLOT_OFF")
    vals = [int(x) for x in re.findall(r"\d+", m.group(1))]
    if len(vals) != 729:
        raise RuntimeError("BEEF9_SLOT_OFF 长度异常: %d" % len(vals))
    return vals


def make_beef(table):
    """由最终 3D 表生成取景用 9^3 0xBEEF 表（1:1 复刻插件 rebuild_beef9_active）。"""
    g = table.shape[0]
    t = np.rint(table).astype(np.int64)
    pad = np.pad(t, ((0, 1), (0, 1), (0, 1), (0, 0)), mode="edge")
    sh = 3 if g == 33 else 4
    msk = (1 << sh) - 1
    thr = 255 - msk
    scl, rnd = (1 << sh), (1 << sh) >> 1
    slots = _slot_off()
    words = [0] * (1472)

    def cl8(v):
        return 0 if v < 0 else (255 if v > 255 else v)

    def node(cr, cb, y):
        p = pad[cr, cb, y]
        return int(p[0]) | (int(p[1]) << 8) | (int(p[2]) << 16)

    for bi in range(9):
        b = 255 if bi == 8 else bi * 32
        for gi in range(9):
            gg = 255 if gi == 8 else gi * 32
            for ri in range(9):
                r = 255 if ri == 8 else ri * 32
                y_u = cl8((77 * r + 150 * gg + 29 * b + 128) >> 8)
                cb_u = cl8(((-43 * r - 85 * gg + 128 * b + 128) >> 8) + 128)
                cr_u = cl8(((128 * r - 107 * gg - 21 * b + 128) >> 8) + 128)
                cr0, cb0, y0 = cr_u >> sh, cb_u >> sh, y_u >> sh
                v0 = node(cr0, cb0, y0)
                v3 = node(cr0 + 1, cb0 + 1, y0 + 1)
                wy = (y_u & msk) + (1 if y_u >= thr else 0)
                wb = (cb_u & msk) + (1 if cb_u >= thr else 0)
                wr = (cr_u & msk) + (1 if cr_u >= thr else 0)
                if wb >= wr:
                    if wy >= wb:
                        v1, v2, w1, w2, w3 = node(cr0, cb0, y0 + 1), node(cr0, cb0 + 1, y0 + 1), wy, wb, wr
                    elif wy >= wr:
                        v1, v2, w1, w2, w3 = node(cr0, cb0 + 1, y0), node(cr0, cb0 + 1, y0 + 1), wb, wy, wr
                    else:
                        v1, v2, w1, w2, w3 = node(cr0, cb0 + 1, y0), node(cr0 + 1, cb0 + 1, y0), wb, wr, wy
                else:
                    if wy >= wr:
                        v1, v2, w1, w2, w3 = node(cr0, cb0, y0 + 1), node(cr0 + 1, cb0, y0 + 1), wy, wr, wb
                    elif wy >= wb:
                        v1, v2, w1, w2, w3 = node(cr0 + 1, cb0, y0), node(cr0 + 1, cb0, y0 + 1), wr, wy, wb
                    else:
                        v1, v2, w1, w2, w3 = node(cr0 + 1, cb0, y0), node(cr0 + 1, cb0 + 1, y0), wr, wb, wy
                k0, k1, k2, k3 = scl - w1, w1 - w2, w2 - w3, w3
                ycr = ((v0 & 0x00FF00FF) * k0 + (v1 & 0x00FF00FF) * k1
                       + (v2 & 0x00FF00FF) * k2 + (v3 & 0x00FF00FF) * k3 + (rnd | (rnd << 16)))
                cbv = (((v0 >> 8) & 0xFF) * k0 + ((v1 >> 8) & 0xFF) * k1
                       + ((v2 >> 8) & 0xFF) * k2 + ((v3 >> 8) & 0xFF) * k3 + rnd)
                yo = (ycr >> sh) & 0xFF
                cbo = ((cbv >> sh) & 0xFF) - 128
                cro = ((ycr >> (16 + sh)) & 0xFF) - 128
                ro = cl8(yo + ((359 * cro + 128) >> 8))
                go = cl8(yo - ((88 * cbo + 183 * cro + 128) >> 8))
                bo = cl8(yo + ((454 * cbo + 128) >> 8))
                ro = (ro * 85 + r * 15 + 50) // 100
                go = (go * 85 + gg * 15 + 50) // 100
                bo = (bo * 85 + b * 15 + 50) // 100
                r6, g6, b6 = (ro * 63 + 127) // 255, (go * 63 + 127) // 255, (bo * 63 + 127) // 255
                ph = (ri + gi * 2 + bi) % 3
                if ph != 0:
                    off = 1 if ph == 1 else -1
                    r6, g6, b6 = (min(63, max(0, r6 + off)), min(63, max(0, g6 + off)),
                                  min(63, max(0, b6 + off)))
                slot = slots[bi * 81 + gi * 9 + ri]
                words[2 + slot * 2] = (r6 & 63) | ((b6 & 63) << 6) | ((g6 & 15) << 12)
                words[2 + slot * 2 + 1] = (g6 >> 4) & 3
    words[0], words[1] = 0xBEEF, 1
    return struct.pack("<1472H", *words)


def _load_cap(path, cap=2400):
    """按 EXIF 方向读图并限制处理分辨率。"""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    if w > cap:
        im = im.resize((cap, max(1, int(h * cap / w))), Image.LANCZOS)
    return im


def srgb_to_lab(rgb):
    """sRGB(0..255) → CIELab(D65)，用于计算 ΔE。"""
    c = np.asarray(rgb, np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0,
                     500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], -1)


def compare_stats(pred, cam):
    """逐亮度段比较 PC 预测与相机直出：ΔE、R-G、Cr 偏移。"""
    lab_p, lab_c = srgb_to_lab(pred), srgb_to_lab(cam)
    de = np.linalg.norm(lab_p - lab_c, axis=-1)
    a_p, a_c = pred.astype(np.float64), cam.astype(np.float64)
    y = 0.299 * a_c[..., 0] + 0.587 * a_c[..., 1] + 0.114 * a_c[..., 2]
    cr_p = 0.5 * a_p[..., 0] - 0.418688 * a_p[..., 1] - 0.081312 * a_p[..., 2]
    cr_c = 0.5 * a_c[..., 0] - 0.418688 * a_c[..., 1] - 0.081312 * a_c[..., 2]
    rows = []
    for lo in range(0, 256, 32):
        m = (y >= lo) & (y < lo + 32)
        if m.sum() < 200:
            continue
        rows.append({
            "band": "%d-%d" % (lo, lo + 31),
            "n": int(m.sum()),
            "dE": float(de[m].mean()),
            "rg_cam": float((a_c[..., 0] - a_c[..., 1])[m].mean()),
            "rg_pred": float((a_p[..., 0] - a_p[..., 1])[m].mean()),
            "dcr": float((cr_p[m] - cr_c[m]).mean()),
        })
    return {
        "rows": rows,
        "dE_mean": float(de.mean()),
        "dE_p95": float(np.percentile(de, 95)),
        "pct5": float((de > 5).mean() * 100.0),
        "pct10": float((de > 10).mean() * 100.0),
    }


def shadow_stats(rgb):
    """统计暗部（输出 Y 60~100）的 R-G 均值与强红像素占比，用于量化去红效果。"""
    a = rgb.astype(np.float32)
    yy = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    m = (yy >= 60) & (yy < 100)
    if m.sum() < 100:
        return 0.0, 0.0
    d = a[..., 0] - a[..., 1]
    return float(d[m].mean()), float(((d[m] > 25) & (a[..., 0][m] > a[..., 2][m] + 25)).mean())


class CurvesEditor(ttk.Frame):
    """RGB / R / G / B 曲线编辑器：单击加点、拖动调点、右键删点。"""
    S = 300
    PAD = 12
    COLORS = {"rgb": "#e8e8e8", "r": "#ff5555", "g": "#55ff55", "b": "#5599ff"}

    def __init__(self, parent, on_change):
        super().__init__(parent)
        self.on_change = on_change
        self.curves = {k: [(0.0, 0.0), (255.0, 255.0)] for k in ("rgb", "r", "g", "b")}
        self.ch = "rgb"
        self.drag = -1
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=6, pady=4)
        ttk.Label(bar, text="通道：").pack(side="left")
        self.btns = {}
        for k, name in (("rgb", "RGB"), ("r", "R"), ("g", "G"), ("b", "B")):
            b = ttk.Button(bar, text=name, width=4, command=lambda kk=k: self.set_ch(kk))
            b.pack(side="left", padx=2)
            self.btns[k] = b
        ttk.Button(bar, text="重置当前通道", command=self.reset).pack(side="left", padx=12)
        ttk.Label(bar, text="单击加点 / 拖动 / 右键删点", foreground="#888").pack(side="left")
        self.cv = tk.Canvas(self, width=self.S, height=self.S, bg="#1b1b1b", highlightthickness=0)
        self.cv.pack(padx=6, pady=6)
        self.cv.bind("<ButtonPress-1>", self.on_press)
        self.cv.bind("<B1-Motion>", self.on_drag)
        self.cv.bind("<ButtonRelease-1>", self.on_release)
        self.cv.bind("<ButtonPress-3>", self.on_del)
        self.draw()

    def set_ch(self, k):
        self.ch = k
        self.draw()

    def reset(self):
        self.curves[self.ch] = [(0.0, 0.0), (255.0, 255.0)]
        self.draw()
        self.on_change()

    def _px(self, v):
        return self.PAD + v / 255.0 * (self.S - 2 * self.PAD)

    def _py(self, v):
        return self.S - self.PAD - v / 255.0 * (self.S - 2 * self.PAD)

    def _val(self, px, py):
        v = (px - self.PAD) / (self.S - 2 * self.PAD) * 255.0
        u = (self.S - self.PAD - py) / (self.S - 2 * self.PAD) * 255.0
        return max(0.0, min(255.0, v)), max(0.0, min(255.0, u))

    def draw(self):
        c = self.cv
        c.delete("all")
        for i in range(1, 4):
            g = self.PAD + i / 4.0 * (self.S - 2 * self.PAD)
            c.create_line(g, self.PAD, g, self.S - self.PAD, fill="#333")
            c.create_line(self.PAD, g, self.S - self.PAD, g, fill="#333")
        c.create_line(self.PAD, self.S - self.PAD, self.S - self.PAD, self.PAD, fill="#444")
        lut = pchip_lut(self.curves[self.ch])
        pts = [(self._px(i), self._py(lut[i])) for i in range(0, 256, 2)]
        c.create_line([p for xy in pts for p in xy], fill=self.COLORS[self.ch], width=2)
        for x, y in self.curves[self.ch]:
            px, py = self._px(x), self._py(y)
            c.create_oval(px - 4, py - 4, px + 4, py + 4, fill=self.COLORS[self.ch], outline="")
        for k, b in self.btns.items():
            b.state(["pressed"] if k == self.ch else ["!pressed"])

    def _find(self, px, py):
        best, bd = -1, 12.0
        for i, (x, y) in enumerate(self.curves[self.ch]):
            d = ((self._px(x) - px) ** 2 + (self._py(y) - py) ** 2) ** 0.5
            if d < bd:
                best, bd = i, d
        return best

    def on_press(self, ev):
        i = self._find(ev.x, ev.y)
        if i < 0:
            x, y = self._val(ev.x, ev.y)
            pts = self.curves[self.ch]
            pts.append((x, y))
            pts.sort()
            i = pts.index((x, y))
        self.drag = i

    def on_drag(self, ev):
        if self.drag < 0:
            return
        pts = self.curves[self.ch]
        x, y = self._val(ev.x, ev.y)
        lo = pts[self.drag - 1][0] + 2 if self.drag > 0 else 0.0
        hi = pts[self.drag + 1][0] - 2 if self.drag < len(pts) - 1 else 255.0
        pts[self.drag] = (max(lo, min(hi, x)), y)
        self.draw()

    def on_release(self, _ev):
        if self.drag >= 0:
            self.drag = -1
            self.on_change()

    def on_del(self, ev):
        i = self._find(ev.x, ev.y)
        pts = self.curves[self.ch]
        if 0 < i < len(pts) - 1:
            pts.pop(i)
            self.draw()
            self.on_change()


class App:
    def __init__(self, root):
        self.root = root
        root.title("LUT17 调参器")
        self.s5l = None
        self.lut = None
        self.kind = "s5l"
        self.src_title = ""
        self.lut_path = ""
        self.compare = None
        self.report = None
        self.photo = None
        self.tk_img = None
        self.pending = None

        bar = ttk.Frame(root, padding=6)
        bar.pack(fill="x")
        ttk.Button(bar, text="打开样张", command=self.open_photo).pack(side="left")
        ttk.Button(bar, text="打开 S5L", command=self.open_lut).pack(side="left", padx=6)
        ttk.Button(bar, text="导出新 S5L", command=self.export_lut).pack(side="left")
        ttk.Button(bar, text="相机对比", command=self.camera_compare).pack(side="left", padx=6)
        ttk.Button(bar, text="导出对比报告", command=self.export_report).pack(side="left")

        nb = ttk.Notebook(root)
        nb.pack(fill="x")
        tab1 = ttk.Frame(nb)
        tab2 = ttk.Frame(nb)
        nb.add(tab1, text=" 参数 ")
        nb.add(tab2, text=" 曲线 ")

        self.sl = {}
        self._slider(tab1, "强度%", "pct", 0, 100, 100)
        self._slider(tab1, "暗部阈值", "lo", 0, 220, 200)
        self._slider(tab1, "暗部输入色度门槛", "guard", 0, 64, 32)
        self._slider(tab1, "高光阈值(255=关)", "hi", 128, 255, 255)
        self.curves_ui = CurvesEditor(tab2, self.schedule)
        self.curves_ui.pack()

        zoom = ttk.Frame(root, padding=(8, 0))
        zoom.pack(fill="x")
        ttk.Label(zoom, text="缩放：").pack(side="left")
        ttk.Button(zoom, text="适应窗口", command=lambda: self.set_zoom("fit")).pack(side="left")
        ttk.Button(zoom, text="100%", command=lambda: self.set_zoom(1.0)).pack(side="left", padx=4)
        ttk.Button(zoom, text="200%", command=lambda: self.set_zoom(2.0)).pack(side="left")
        ttk.Button(zoom, text="400%", command=lambda: self.set_zoom(4.0)).pack(side="left", padx=4)
        ttk.Label(zoom, text="（滚轮缩放 / 按住左键拖动平移）").pack(side="left", padx=8)

        self.canvas = tk.Canvas(root, width=PREVIEW_W, height=460, bg="#222",
                                xscrollincrement=1, yscrollincrement=1)
        self.canvas.pack(padx=6, pady=6, fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.draw())
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<ButtonPress-1>", lambda e: self.canvas.scan_mark(e.x, e.y))
        self.canvas.bind("<B1-Motion>", lambda e: self.canvas.scan_dragto(e.x, e.y, gain=1))
        self.info = ttk.Label(root, text="请先打开样张与 .S5L", padding=4)
        self.info.pack(fill="x")
        self.zoom_mode = "fit"

    def _slider(self, parent, label, key, lo, hi, val):
        row = ttk.Frame(parent, padding=(8, 2))
        row.pack(fill="x")
        ttk.Label(row, text=label, width=18).pack(side="left")
        var = tk.IntVar(value=val)
        ttk.Scale(row, from_=lo, to=hi, variable=var, command=lambda _v: self.schedule()).pack(
            side="left", fill="x", expand=True, padx=6)
        num = ttk.Label(row, text=str(val), width=5)
        num.pack(side="left")
        var.trace_add("write", lambda *_: num.config(text=str(var.get())))
        self.sl[key] = var

    def open_photo(self):
        p = filedialog.askopenfilename(filetypes=[("图片", "*.jpg *.jpeg *.png")])
        if not p:
            return
        im = Image.open(p).convert("RGB")
        w, h = im.size
        cap = 2400                                   # 处理分辨率上限，保证拖动滑杆实时
        if w > cap:
            im = im.resize((cap, max(1, int(h * cap / w))), Image.LANCZOS)
        self.photo = np.asarray(im)
        self.zoom_mode = "fit"
        self.refresh()

    def open_lut(self):
        p = filedialog.askopenfilename(initialdir="D:\\LUT",
                                       filetypes=[("LUT", "*.S5L *.cube *.CUBE *.vlt *.VLT"),
                                                  ("所有文件", "*.*")])
        if not p:
            return
        try:
            ext = p.lower().rsplit(".", 1)[-1]
            if ext == "s5l":
                self.s5l = load_s5l(p)
                self.lut = nodes_to_lut(self.s5l["nodes"], self.s5l["grid"])
                self.kind = "s5l"
                self.src_title = ""
            else:
                rgb, dmin, dmax, title = parse_cube(p) if ext == "cube" else parse_vlt(p)
                self.s5l = None
                self.lut = rgb_lut_to_table(rgb, dmin, dmax)
                self.kind = ext
                self.src_title = title
            self.lut_path = p
        except Exception as e:
            messagebox.showerror("读取失败", str(e))
            return
        self.refresh()

    def active_curves(self):
        """只提交被改动过的通道曲线，恒等曲线直接跳过。"""
        out = {}
        for k, v in self.curves_ui.curves.items():
            if len(v) > 2 or (v and v[0] != (0.0, 0.0)) or (v and v[-1] != (255.0, 255.0)):
                out[k] = v
        return out

    def schedule(self):
        if self.pending:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(150, self.refresh)

    def refresh(self):
        self.pending = None
        if self.photo is None:
            return
        if self.lut is None:
            self.out = self.photo
            self.draw()
            return
        table = build_table(self.lut, self.sl["pct"].get(), self.sl["lo"].get(),
                            self.sl["hi"].get(), self.sl["guard"].get(), self.active_curves())
        self.out = apply_table(self.photo, table)
        rg0, red0 = shadow_stats(self.photo)
        rg1, red1 = shadow_stats(self.out)
        self.info.config(text="暗部 R-G：原图 %.1f → 预览 %.1f；强红占比：%.2f%% → %.2f%%"
                              % (rg0, rg1, red0 * 100, red1 * 100))
        self.draw()

    def set_zoom(self, mode):
        self.zoom_mode = mode
        self.draw()

    def _scale(self):
        """计算显示缩放：适应窗口时按画布尺寸算，否则用固定倍率。"""
        if self.photo is None:
            return 1.0
        h, w = self.photo.shape[:2]
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.zoom_mode == "fit":
            if cw < 50:
                return 1.0
            return max(0.02, min((cw - 8) / (w * 2 + 6), (ch - 8) / h))
        return float(self.zoom_mode)

    def draw(self):
        if self.photo is None:
            return
        s = self._scale()
        if self.compare is not None:
            panels = [self.compare["vlog"], self.compare["cam"], self.compare["pred"]]
            names = ["V-Log 原片", "相机直出", "PC 预测"]
        else:
            panels = [self.photo, self.out if hasattr(self, "out") else self.photo]
            names = ["原图", "预览"]
        h, w = panels[0].shape[:2]
        tw, th = max(1, int(w * s)), max(1, int(h * s))
        gap = max(2, int(6 * min(1.0, s)))
        total = Image.new("RGB", (tw * len(panels) + gap * (len(panels) - 1), th), (34, 34, 34))
        for i, p in enumerate(panels):
            total.paste(Image.fromarray(p).resize((tw, th), Image.BILINEAR), (i * (tw + gap), 0))
        self.tk_img = ImageTk.PhotoImage(total)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        for i, name in enumerate(names):
            self.canvas.create_text(i * (tw + gap) + 8, 8, anchor="nw", text=name, fill="#7CFC00")
        self.canvas.config(scrollregion=(0, 0, tw * len(panels) + gap * (len(panels) - 1), th))

    def on_wheel(self, ev):
        if self.photo is None:
            return
        old = self._scale()
        new = old * (1.25 if ev.delta > 0 else 0.8)
        new = max(0.05, min(6.0, new))
        if abs(new - old) < 1e-4:
            return
        # 以鼠标位置为锚点缩放
        cx = self.canvas.canvasx(ev.x)
        cy = self.canvas.canvasy(ev.y)
        self.zoom_mode = new
        self.draw()
        self.canvas.update_idletasks()
        box = self.canvas.bbox("all")
        if box:
            self.canvas.xview_moveto(max(0.0, cx * new / old - ev.x) / max(1.0, box[2] - box[0]))
            self.canvas.yview_moveto(max(0.0, cy * new / old - ev.y) / max(1.0, box[3] - box[1]))

    def camera_compare(self):
        """对比：V-Log 原片 + 当前 LUT 的 PC 渲染 vs 相机内套同一 LUT 的直出片。"""
        if self.lut is None:
            messagebox.showinfo("提示", "请先打开 .S5L / .cube / .vlt")
            return
        p1 = filedialog.askopenfilename(title="选择 V-Log 原片（拍摄时关闭直出LUT）",
                                        filetypes=[("图片", "*.jpg *.jpeg *.png")])
        if not p1:
            return
        p2 = filedialog.askopenfilename(title="选择相机直出片（同场景，启用该 LUT）",
                                        filetypes=[("图片", "*.jpg *.jpeg *.png")])
        if not p2:
            return
        try:
            a = _load_cap(p1)
            b = _load_cap(p2).resize(a.size, Image.LANCZOS)
            va, ca = np.asarray(a), np.asarray(b)
            table = build_table(self.lut, self.sl["pct"].get(), self.sl["lo"].get(),
                                self.sl["hi"].get(), self.sl["guard"].get(), self.active_curves())
            pred = apply_table(va.astype(np.float32), table)
        except Exception as e:
            messagebox.showerror("对比失败", str(e))
            return
        self.compare = {"vlog": va, "cam": ca, "pred": pred}
        self.photo, self.out = va, pred
        self.report = compare_stats(pred, ca)
        r = self.report
        self.info.config(text="ΔE 均值 %.2f｜P95 %.2f｜ΔE>5 占 %.1f%%｜ΔE>10 占 %.1f%%"
                              % (r["dE_mean"], r["dE_p95"], r["pct5"], r["pct10"]))
        self.zoom_mode = "fit"
        self.draw()

    def export_report(self):
        """把对比指标、当前参数与逐亮度段数据导出为 Markdown 文档。"""
        if not self.report:
            messagebox.showinfo("提示", "请先做一次「相机对比」")
            return
        r = self.report
        import datetime
        lines = [
            "# LUT 相机直出对比报告", "",
            "- 时间：%s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "- LUT 文件：`%s`（来源类型：%s）" % (self.lut_path or "(未记录)", self.kind),
            "- 参数：强度 %d%%｜暗部阈值 %d｜暗部输入色度门槛 %d｜高光阈值 %d"
            % (self.sl["pct"].get(), self.sl["lo"].get(), self.sl["guard"].get(), self.sl["hi"].get()),
            "- 曲线控制点：" + ("; ".join("%s=%s" % (k, v) for k, v in self.active_curves().items()) or "无"),
            "", "## 总体", "",
            "| 指标 | 数值 |", "| --- | --- |",
            "| ΔE 均值 | %.2f |" % r["dE_mean"],
            "| ΔE P95 | %.2f |" % r["dE_p95"],
            "| ΔE>5 像素占比 | %.1f%% |" % r["pct5"],
            "| ΔE>10 像素占比 | %.1f%% |" % r["pct10"],
            "", "## 逐亮度段（按相机直出亮度分组）", "",
            "| 亮度段 | 像素数 | ΔE 均值 | 相机 R-G | 预测 R-G | ΔCr(预测−相机) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for row in r["rows"]:
            lines.append("| %s | %d | %.2f | %.1f | %.1f | %.1f |"
                         % (row["band"], row["n"], row["dE"], row["rg_cam"], row["rg_pred"], row["dcr"]))
        dark = [x for x in r["rows"] if x["band"].startswith("0-") or x["band"].startswith("32-")]
        hdr = ["", "## 判读提示", ""]
        if dark and max(x["dE"] for x in dark) > 8:
            hdr.append("- 暗部 ΔE 明显偏高：优先怀疑 LUT 转换精度（33³ 网格量化）或相机色度子采样。")
        if abs(r["dE_mean"]) > 0 and r["dE_mean"] > 6:
            hdr.append("- 整体 ΔE 偏高：可能存在曝光/白平衡差异，建议用同参数同场景重拍。")
        hdr.append("- 若暗部 R-G（预测）明显大于相机，说明 PC 侧暗部提饱和更多，需要加大暗部保护。")
        lines += hdr
        path = filedialog.asksaveasfilename(initialdir=os.path.expanduser("~/Desktop"),
                                            defaultextension=".md",
                                            initialfile="LUT对比报告.md",
                                            filetypes=[("Markdown", "*.md")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        messagebox.showinfo("完成", "报告已导出：%s" % path)

    def export_lut(self):
        if self.lut is None:
            messagebox.showinfo("提示", "请先打开 .S5L")
            return
        table = build_table(self.lut, self.sl["pct"].get(), self.sl["lo"].get(),
                            self.sl["hi"].get(), self.sl["guard"].get(), self.active_curves())
        t8 = np.rint(table).astype(np.uint32)
        nodes = (t8[..., 0] | (t8[..., 1] << 8) | (t8[..., 2] << 16)).reshape(-1).astype("<u4")
        if self.s5l is not None:
            beef = bytes(self.s5l["beef"])           # S5L 源：沿用原取景表
            hdr = bytearray(self.s5l["blob"][:S5L_HDR])
        else:
            beef = make_beef(table)                  # cube/vlt 源：按最终表重建取景表
            hdr = bytearray(S5L_HDR)
            struct.pack_into("<II", hdr, 0, S5L_MAGIC, 1)
            struct.pack_into("<I", hdr, 8, 0x05)     # BEEF9 + YCBCR33
            t = (self.src_title or "tuned").encode("ascii", "ignore")[:23]
            hdr[16:16 + len(t)] = t
        body = beef + nodes.tobytes()
        struct.pack_into("<I", hdr, 12, zlib.crc32(body) & 0xFFFFFFFF)
        path = filedialog.asksaveasfilename(initialdir="D:\\LUT", defaultextension=".S5L",
                                            filetypes=[("S5L", "*.S5L")])
        if not path:
            return
        with open(path, "wb") as f:
            f.write(bytes(hdr) + body)
        messagebox.showinfo("完成", "已导出：%s\n取景表(beef)沿用原文件，照片路径使用新色度表。" % path)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
