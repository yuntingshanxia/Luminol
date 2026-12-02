/* 皮肤像素级磨皮 + 美白插件（faceskin.s5p）
 *
 * 方案（无外部 TTF / 无 NAND 写入 / 纯整数 / 默认零 FPU）：
 *   1. 在 CDU JPEG 编码调用点（0x0677A6E6 / 0x06890D38）与 lut17 链式共存，
 *      按 LIST.TXT 顺序排在 lut17 之后，即“先 LUT 后美肤”。
 *   2. 不做“人脸框”定位：画面切成 32x32 粗网格，逐格采样肤色，
 *      命中率 >=2/9 采样点的格子记为肤色格，再 3x3 膨胀一圈得到肤色掩膜。
 *      小脸、多人、宽景自然覆盖，也不存在框错区域的问题。
 *   3. 只在掩膜格子内逐像素再判一次肤色（严格 YCbCr 阈值），
 *      非肤色像素读 3 个字节即跳过；肤色像素按色域余量做软权重。
 *   4. 磨皮：肤色像素 Y 通道 3x3 保边均值（差值门限随档位放大），0..5 档。
 *   5. 美白：肤色像素向白点提亮 + CbCr 轻微向 128 收缩（降饱和），0..5 档。
 *   6. 处理格数上限 48（约 4.7% 画面），按从上到下顺序取，耗时封顶；
 *      仅处理 >= 3000 像素宽的主 JPEG，同一帧第二遍按“同址同尺寸”去重。
 */
#include "s5_plugin_abi.h"

/* 默认零 FPU 构建（-mcpu=cortex-a7+nofp）下仍可能被自动向量化出 NEON 指令，
 * 会触发构建门禁 Zero-FPU Gate；本插件全部用标量整数实现，直接关闭向量化。 */
#pragma GCC optimize("no-tree-vectorize")

/* 已实测的 DC-S5（MC801 V2.90）CDU 硬件 JPEG 编码首遍调用点 */
#define VA_CDU_ENC_CALL_A      0x0677A6E6u
#define VA_CDU_ENC_CALL_B      0x06890D38u
/* 实测 1 kHz 单调毫秒计数（用于同帧第二遍率控去重） */
#define ADDR_RTOS_SYSTIM_MS    0x08AB6394u

#define FOURCC_FSKN            0x4E4B5346u /* 'FSKN' */

#define FS_GRID                32
#define FS_MIN_W               3000u       /* 只处理主图（6K / 4K 照片），跳过预览与缩略图 */
#define FS_MIN_H               1500u
#define FS_CELL_CAP            48          /* 最多处理 48 格（约 4.7% 画面），封顶耗时 */

typedef uint32_t (*cdu_enc_fn)(void *param);

static const S5CoreApi *s_api;
static cdu_enc_fn       s_next_a;
static cdu_enc_fn       s_next_b;
static S5HookId         s_id_a = S5_HOOK_INVALID_ID;
static S5HookId         s_id_b = S5_HOOK_INVALID_ID;
static volatile int     s_busy;

/* 两档强度：0=关，1..5 */
static int32_t s_sm_lv;
static int32_t s_wh_lv;

/* 上一次检测结果（供菜单 INFO 行显示） */
static uint16_t s_det_w;
static uint16_t s_det_h;
static uint16_t s_det_bx;
static uint16_t s_det_by;
static uint16_t s_det_bw;
static uint16_t s_det_bh;
static uint32_t s_det_frames;
static uint32_t s_det_cost_ms;

/* 同帧第二遍率控去重 */
static uint32_t s_prev_y_va;
static uint32_t s_prev_c_va;
static uint32_t s_prev_w;
static uint32_t s_prev_h;
static uint32_t s_fake_ms;

/* 肤色网格掩膜：s_mask 为原始命中，s_dil 为 3x3 膨胀后的处理掩膜
 * （静态分配，严守 1 KiB 栈上限；不需要积分图） */
static uint8_t  s_mask[FS_GRID * FS_GRID];
static uint8_t  s_dil[FS_GRID * FS_GRID];

/* 导出日志用环形记录 */
#define FS_REC_MAX 16u
typedef struct {
    uint16_t w, h;
    uint16_t bx, by, bw, bh;
    uint8_t  sm, wh;
    uint8_t  skin_pct;   /* 全网格肤色命中率 0..100，用于调阈值 */
    uint8_t  cy, ccb, ccr; /* 画面中心 3x3 采样均值，用于确认平面/色彩格式 */
    uint8_t  cells;      /* 本次实际处理的肤色格数（0=未处理） */
    uint32_t ms;
} FsRec;
static FsRec    s_ring[FS_REC_MAX];
static uint32_t s_ring_wr;

/* 本次检测的肤色统计（诊断用） */
static uint32_t s_skin_hits;
static uint32_t s_skin_tot;
static uint8_t  s_ctr_y, s_ctr_cb, s_ctr_cr;
/* 最近一帧的步长/格式（诊断用） */
static uint16_t s_det_ys, s_det_cs;
static uint8_t  s_det_fmt;

static inline uint32_t fs_get32_le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* CDU 硬件地址 -> CPU 可访问 VA（与 lut17 相同的实测 MMU 映射规则） */
static uint32_t fs_addr_to_va(uint32_t addr, uint32_t bytes, int *out_cached) {
    if (bytes == 0u || bytes > 64u * 1024u * 1024u || (addr & 31u))
        return 0u;
    if (addr >= 0x06000000u && addr < 0x40000000u && addr <= 0x40000000u - bytes) {
        *out_cached = 1;
        return addr;
    }
    if (addr >= 0x40000000u && addr < 0x80000000u && addr <= 0x80000000u - bytes) {
        *out_cached = 0;
        return addr + 0x80000000u;
    }
    if (addr >= 0x86000000u && addr < 0xC0000000u && addr <= 0xC0000000u - bytes) {
        *out_cached = 1;
        return addr - 0x80000000u;
    }
    if (addr >= 0xC0000000u && addr <= 0xFFFFFFFFu - bytes) {
        *out_cached = 0;
        return addr;
    }
    return 0u;
}

/* CDU 输入的色度是 Milbeaut 有符号 int8_t（相对 128 的偏移，0xC0 表示 Cb=112）。
 * 必须按有符号读成 0..255 的 Cb/Cr，否则 240 会被当成超范围的高饱和蓝。 */
static inline int fs_chroma_u8(uint8_t raw) {
    return 128 + (int)(int8_t)raw;
}

/* 反向：把 0..255 的 Cb/Cr 写回有符号偏移字节 */
static inline uint8_t fs_chroma_byte(int v) {
    if (v < 0) v = 0;
    if (v > 255) v = 255;
    return (uint8_t)(int8_t)(v - 128);
}

/* 肤色判定：YCbCr 中心色域 + Cr-Cb 差值，排除灰墙/白纸等低饱和背景 */
static inline int fs_is_skin(int y, int cb, int cr) {
    if (y < 50 || y > 250) return 0;
    if (cb < 77 || cb > 127) return 0;
    if (cr < 133 || cr > 173) return 0;
    return (cr - cb) >= 8;
}

/* 色度采样偏移：NV12(4:2:0) 行号 y>>1，NV16(4:2:2) 行号 y；两者均为 CbCr 交错对 */
static inline uint32_t fs_chroma_row(uint32_t y, uint32_t cs, uint32_t fmt48) {
    return ((fmt48 != 0u) ? y : (y >> 1)) * cs;
}

/* 在 32x32 粗网格上采样肤色并生成肤色掩膜。
 * 返回需要处理的格子数（0 表示画面里肤色太少），同时回填掩膜外接框。 */
static int fs_detect(uint32_t y_va, uint32_t c_va, uint32_t w, uint32_t h,
                     uint32_t ys, uint32_t cs, uint32_t fmt48,
                     int *obx, int *oby, int *obw, int *obh) {
    uint32_t cw = w / FS_GRID;
    uint32_t ch = h / FS_GRID;
    if (cw == 0u) cw = 1u;
    if (ch == 0u) ch = 1u;

    /* 诊断：画面中心 3x3 采样，记录 Y/Cb/Cr 均值，确认平面地址与色彩格式是否正确 */
    {
        int ay = 0, acb = 0, acr = 0, an = 0;
        for (int gy = 0; gy < 3; ++gy) {
            uint32_t py = h * (uint32_t)(4 + gy) / 10u;
            if (py >= h) py = h - 1u;
            const uint8_t *yr = (const uint8_t *)(uintptr_t)(y_va + py * ys);
            const uint8_t *crr = (const uint8_t *)(uintptr_t)(c_va + fs_chroma_row(py, cs, fmt48));
            for (int gx = 0; gx < 3; ++gx) {
                uint32_t px = w * (uint32_t)(4 + gx) / 10u;
                if (px >= w) px = w - 1u;
                uint32_t co = px & ~1u;
                ay += yr[px];
                acb += fs_chroma_u8(crr[co]);
                acr += fs_chroma_u8(crr[co + 1u]);
                an++;
            }
        }
        s_ctr_y  = (uint8_t)(ay / an);
        s_ctr_cb = (uint8_t)(acb / an);
        s_ctr_cr = (uint8_t)(acr / an);
    }
    s_skin_hits = 0u;
    s_skin_tot = 0u;

    for (int gy = 0; gy < FS_GRID; ++gy) {
        for (int gx = 0; gx < FS_GRID; ++gx) {
            int hit = 0;
            int tot = 0;
            for (int sy = 1; sy <= 3; ++sy) {
                uint32_t py = (uint32_t)gy * ch + ch * (uint32_t)sy / 4u;
                if (py >= h) continue;
                const uint8_t *yrow = (const uint8_t *)(uintptr_t)(y_va + py * ys);
                const uint8_t *crow = (const uint8_t *)(uintptr_t)(c_va + fs_chroma_row(py, cs, fmt48));
                for (int sx = 1; sx <= 3; ++sx) {
                    uint32_t px = (uint32_t)gx * cw + cw * (uint32_t)sx / 4u;
                    if (px >= w) continue;
                    uint32_t co = px & ~1u;
                    tot++;
                    s_skin_tot++;
                    int sk = fs_is_skin((int)yrow[px],
                                        fs_chroma_u8(crow[co]),
                                        fs_chroma_u8(crow[co + 1u]));
                    if (sk) {
                        hit++;
                        s_skin_hits++;
                    }
                }
            }
            /* 每格 3x3 采样，>=2/9 命中即记为肤色格（小脸常只覆盖半格，
             * 阈值取 25% 会整张漏检，故降到 2/9；误检格由逐像素严格肤色二次判定兜底） */
            s_mask[gy * FS_GRID + gx] = (uint8_t)((tot > 0 && hit * 9 >= tot * 2) ? 1u : 0u);
        }
    }

    /* 3x3 膨胀一圈：避免采样点抖动造成“棋盘状”漏处理或边缘锯齿 */
    for (int gy = 0; gy < FS_GRID; ++gy) {
        for (int gx = 0; gx < FS_GRID; ++gx) {
            uint8_t v = 0u;
            for (int dy = -1; dy <= 1 && v == 0u; ++dy) {
                int ny = gy + dy;
                if (ny < 0 || ny >= FS_GRID) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = gx + dx;
                    if (nx < 0 || nx >= FS_GRID) continue;
                    if (s_mask[ny * FS_GRID + nx] != 0u) { v = 1u; break; }
                }
            }
            s_dil[gy * FS_GRID + gx] = v;
        }
    }

    /* 处理格数封顶：从上到下、从左到右保留前 FS_CELL_CAP 格，其余清 0。
     * 全身人像/大面积肤色也不会把 2000 万像素全扫一遍，耗时可控。 */
    int used = 0;
    int bx0 = FS_GRID, by0 = FS_GRID, bx1 = -1, by1 = -1;
    for (int gy = 0; gy < FS_GRID; ++gy) {
        for (int gx = 0; gx < FS_GRID; ++gx) {
            uint8_t *cell = &s_dil[gy * FS_GRID + gx];
            if (*cell == 0u) continue;
            if (used >= FS_CELL_CAP) { *cell = 0u; continue; }
            used++;
            if (gx < bx0) bx0 = gx;
            if (gy < by0) by0 = gy;
            if (gx > bx1) bx1 = gx;
            if (gy > by1) by1 = gy;
        }
    }
    if (used == 0) return 0;

    *obx = bx0 * (int)cw;
    *oby = by0 * (int)ch;
    *obw = (bx1 + 1) * (int)cw;
    if (*obx + *obw > (int)w) *obw = (int)w - *obx;
    *obh = (by1 + 1) * (int)ch;
    if (*oby + *obh > (int)h) *obh = (int)h - *oby;
    return used;
}

/* 对 [y0,y1) 行、横向字节范围 [bx0,bx1) 做 cache 维护。
 * 横向范围超过半行时退回“整行一次调用”，避免逐行调用开销反噬；
 * 小脸只覆盖画面一小块时，cache 流量可降两个数量级（这是拍照后卡顿的主因）。 */
static void fs_cache_rows(uint32_t va, uint32_t stride, int y0, int y1,
                          uint32_t bx0, uint32_t bx1, int inv) {
    if (y1 <= y0) return;
    if (bx1 * 2u >= stride) {
        if (inv) s_api->dcache_clean_inv(va + (uint32_t)y0 * stride,
                                         (uint32_t)(y1 - y0) * stride);
        else     s_api->dcache_clean(va + (uint32_t)y0 * stride,
                                     (uint32_t)(y1 - y0) * stride);
        return;
    }
    uint32_t a0 = bx0 & ~63u;
    uint32_t a1 = (bx1 + 63u) & ~63u;
    if (a1 > stride) a1 = stride;
    if (a1 <= a0) return;
    for (int y = y0; y < y1; ++y) {
        uint32_t a = va + (uint32_t)y * stride + a0;
        if (inv) s_api->dcache_clean_inv(a, a1 - a0);
        else     s_api->dcache_clean(a, a1 - a0);
    }
}

/* 在肤色掩膜内做磨皮 + 美白；非肤色像素读 3 个字节即跳过，背景一个字节都不改。
 * 按 cell 行处理：每行先把连续掩膜格合并成 run，整行只做一次 cache 失效/回写，
 * 避免逐格运维造成成百上千次全行 cache 操作。 */
static void fs_apply_mask(uint32_t y_va, uint32_t c_va, uint32_t w, uint32_t h,
                          uint32_t ys, uint32_t cs, uint32_t fmt48,
                          int sm, int wh, int y_cached, int c_cached) {
    uint32_t cw = w / FS_GRID;
    uint32_t ch = h / FS_GRID;
    if (cw == 0u) cw = 1u;
    if (ch == 0u) ch = 1u;
    int ch_h = (fmt48 != 0u) ? (int)h : ((int)h >> 1);
    const int T = 10 + sm * 5; /* 档位越高越“跨边”平滑 */

    for (int gy = 0; gy < FS_GRID; ++gy) {
        const uint8_t *mrow = &s_dil[gy * FS_GRID];
        /* 本行掩膜格的横向范围（含 +1 像素邻域），把 cache 维护缩到实际区域 */
        int gx_lo = FS_GRID, gx_hi = -1;
        for (int gx = 0; gx < FS_GRID; ++gx) {
            if (mrow[gx] == 0u) continue;
            if (gx < gx_lo) gx_lo = gx;
            gx_hi = gx;
        }
        if (gx_hi < 0) continue;
        uint32_t px0 = (uint32_t)(gx_lo * (int)cw);
        uint32_t px1 = (uint32_t)((gx_hi + 1) * (int)cw);
        if (px1 > w) px1 = w;
        if (px0 > 0u) px0--;
        if (px1 < w) px1++;

        int y0 = gy * (int)ch;
        int y1 = y0 + (int)ch;
        if (y1 > (int)h) y1 = (int)h;
        if (y0 >= y1) continue;

        /* Y 需要上下各 1 行邻域；色度按 NV12/NV16 换算行号 */
        int iy0 = (y0 > 0) ? (y0 - 1) : 0;
        int iy1 = (y1 + 1 < (int)h) ? (y1 + 1) : (int)h;
        int cy0 = (fmt48 != 0u) ? iy0 : (iy0 >> 1);
        int cy1 = (fmt48 != 0u) ? iy1 : ((iy1 + 1) >> 1);
        if (cy1 > ch_h) cy1 = ch_h;

        if (y_cached)
            fs_cache_rows(y_va, ys, iy0, iy1, px0, px1, 1);
        if (c_cached)
            fs_cache_rows(c_va, cs, cy0, cy1, px0, px1, 1);
        __asm__ volatile("dsb sy" ::: "memory");

        /* 行内连续掩膜格 -> run，逐个 run 处理 */
        int gx = 0;
        while (gx < FS_GRID) {
            if (mrow[gx] == 0u) { gx++; continue; }
            int gx0 = gx;
            while (gx < FS_GRID && mrow[gx] != 0u) gx++;
            int x0 = gx0 * (int)cw;
            int x1 = gx * (int)cw;
            if (x1 > (int)w) x1 = (int)w;
            if (x0 >= x1) continue;

            for (int y = y0; y < y1; ++y) {
                uint8_t *yrow = (uint8_t *)(uintptr_t)(y_va + (uint32_t)y * ys);
                uint8_t *crow = (uint8_t *)(uintptr_t)(c_va + fs_chroma_row((uint32_t)y, cs, fmt48));
                const uint8_t *up = (y > 0) ? (const uint8_t *)(uintptr_t)(y_va + (uint32_t)(y - 1) * ys) : 0;
                const uint8_t *dn = (y + 1 < (int)h) ? (const uint8_t *)(uintptr_t)(y_va + (uint32_t)(y + 1) * ys) : 0;

                /* 上/下邻行的滑动窗口：每列只新读 1 个字节，8 次邻域读取降到 4 次。
                 * 上邻行（y-1）已处理完不再变化，下邻行（y+1）本轮尚未写，缓存安全。 */
                int ul = -1, uc = -1, ur = -1, dl = -1, dc = -1, dr = -1;
                if (up) {
                    if (x0 > 0) ul = (int)up[x0 - 1];
                    uc = (int)up[x0];
                    if (x0 + 1 < (int)w) ur = (int)up[x0 + 1];
                }
                if (dn) {
                    if (x0 > 0) dl = (int)dn[x0 - 1];
                    dc = (int)dn[x0];
                    if (x0 + 1 < (int)w) dr = (int)dn[x0 + 1];
                }
                int pc = -1, pcb = 0, pcr = 0;

                for (int x = x0; x < x1; ++x) {
                    if (x > x0) {
                        ul = uc; uc = ur;
                        dl = dc; dc = dr;
                        if (up) ur = (x + 1 < (int)w) ? (int)up[x + 1] : -1;
                        if (dn) dr = (x + 1 < (int)w) ? (int)dn[x + 1] : -1;
                    }

                    int yv = yrow[x];
                    /* 先用亮度快速筛掉暗部/高光，避免为它们读色度平面（最贵的内存访问） */
                    if (yv < 50 || yv > 250) continue;

                    /* 色度按 CbCr 对共享：同一对只从内存读一次 */
                    uint32_t co = (uint32_t)x & ~1u;
                    int cb, cr;
                    if ((int)co != pc) {
                        cb = fs_chroma_u8(crow[co]);
                        cr = fs_chroma_u8(crow[co + 1u]);
                        pc = (int)co;
                        pcb = cb;
                        pcr = cr;
                    } else {
                        cb = pcb;
                        cr = pcr;
                    }
                    if (!fs_is_skin(yv, cb, cr)) continue;

                    /* 距肤色域边界的余量 -> 软权重 0..16，色域边缘不做硬切 */
                    int m = yv - 50;
                    int t = 250 - yv;  if (t < m) m = t;
                    t = cb - 77;       if (t < m) m = t;
                    t = 127 - cb;      if (t < m) m = t;
                    t = cr - 133;      if (t < m) m = t;
                    t = 173 - cr;      if (t < m) m = t;
                    t = cr - cb - 8;   if (t < m) m = t;
                    int wgt = m * 2;
                    if (wgt > 16) wgt = 16;
                    if (wgt <= 0) continue;

                    if (sm > 0) {
                        int sum = yv * 4;
                        int cnt = 4;
                        if (ul >= 0) { int d = ul - yv; if (d < 0) d = -d; if (d <= T) { sum += ul; cnt++; } }
                        if (uc >= 0) { int d = uc - yv; if (d < 0) d = -d; if (d <= T) { sum += uc; cnt++; } }
                        if (ur >= 0) { int d = ur - yv; if (d < 0) d = -d; if (d <= T) { sum += ur; cnt++; } }
                        if (x > 0) {
                            int n = yrow[x - 1]; int d = n - yv;
                            if (d < 0) d = -d;
                            if (d <= T) { sum += n; cnt++; }
                        }
                        if (x + 1 < (int)w) {
                            int n = yrow[x + 1]; int d = n - yv;
                            if (d < 0) d = -d;
                            if (d <= T) { sum += n; cnt++; }
                        }
                        if (dl >= 0) { int d = dl - yv; if (d < 0) d = -d; if (d <= T) { sum += dl; cnt++; } }
                        if (dc >= 0) { int d = dc - yv; if (d < 0) d = -d; if (d <= T) { sum += dc; cnt++; } }
                        if (dr >= 0) { int d = dr - yv; if (d < 0) d = -d; if (d <= T) { sum += dr; cnt++; } }

                        int blur = sum / cnt;
                        int ws = wgt * sm / 5; /* 0..16 */
                        int val = yv + ((blur - yv) * ws) / 16;
                        if (val < 0) val = 0;
                        if (val > 255) val = 255;
                        yrow[x] = (uint8_t)val;
                    }

                    if (wh > 0) {
                        int kw = wgt * wh / 5; /* 0..16 */
                        int val = yrow[x];
                        val += ((255 - val) * kw) / 70; /* 最高档约 23% 向白点靠拢 */
                        if (val > 255) val = 255;
                        yrow[x] = (uint8_t)val;

                        /* 色度样本按 2x2(NV12) 或 2x1(NV16) 共享：只在每个样本首像素写一次 */
                        if ((x & 1) == 0 && (fmt48 != 0u || (y & 1) == 0)) {
                            int f = 255 - (kw * 46) / 16; /* 最高档约 18% 降饱和 */
                            int ncb = 128 + ((cb - 128) * f) / 255;
                            int ncr = 128 + ((cr - 128) * f) / 255;
                            if (ncb < 0) ncb = 0;
                            if (ncb > 255) ncb = 255;
                            if (ncr < 0) ncr = 0;
                            if (ncr > 255) ncr = 255;
                            crow[co] = fs_chroma_byte(ncb);
                            crow[co + 1u] = fs_chroma_byte(ncr);
                            pcb = ncb;
                            pcr = ncr;
                        }
                    }
                }
            }
        }

        if (y_cached)
            fs_cache_rows(y_va, ys, iy0, iy1, px0, px1, 0);
        if (c_cached)
            fs_cache_rows(c_va, cs, cy0, cy1, px0, px1, 0);
        __asm__ volatile("dsb sy" ::: "memory");
    }
}

static void fs_process(void *param) {
    if (!param) return;
    if (s_sm_lv <= 0 && s_wh_lv <= 0) return;

    const unsigned char *p = (const unsigned char *)param;
    uint32_t y_addr   = fs_get32_le(p + 0x04u);
    uint32_t c_addr   = fs_get32_le(p + 0x08u);
    uint32_t w        = fs_get32_le(p + 0x20u);
    uint32_t h        = fs_get32_le(p + 0x24u);
    uint32_t y_stride = (fs_get32_le(p + 0x28u) + 127u) & ~127u;
    uint32_t c_stride = (fs_get32_le(p + 0x2Cu) + 127u) & ~127u;
    uint32_t packed   = fs_get32_le(p + 0x3Cu);
    uint32_t fmt_48   = fs_get32_le(p + 0x48u);

    if (packed != 0u) return;
    if (w < FS_MIN_W || w > 8192u || (w & 1u) ||
        h < FS_MIN_H || h > 6144u || (h & 1u) ||
        y_stride < w || y_stride > 16384u || c_stride < w || c_stride > 16384u)
        return;

    uint32_t c_h     = (fmt_48 != 0u) ? h : (h >> 1);
    uint32_t y_bytes = y_stride * h;
    uint32_t c_bytes = c_stride * c_h;
    int y_cached = 0, c_cached = 0;
    uint32_t y_va = fs_addr_to_va(y_addr, y_bytes, &y_cached);
    uint32_t c_va = fs_addr_to_va(c_addr, c_bytes, &c_cached);
    if (y_va == 0u || c_va == 0u)
        return;
    if (!(y_va + y_bytes <= c_va || c_va + c_bytes <= y_va))
        return;

    uint32_t now = *(const volatile uint32_t *)(uintptr_t)ADDR_RTOS_SYSTIM_MS;
    if (now == 0u) now = ++s_fake_ms;
    /* 同一帧的率控第二遍/同址重编码：地址与尺寸完全一致直接跳过（与 lut17 一致，
     * 不能用时间窗——首遍耗时可能超过窗口，会重复叠加） */
    if (y_va == s_prev_y_va && c_va == s_prev_c_va &&
        w == s_prev_w && h == s_prev_h)
        return;

    uint32_t t0 = now;
    int bx = 0, by = 0, bw = 0, bh = 0;
    int cells = fs_detect(y_va, c_va, w, h, y_stride, c_stride, fmt_48,
                          &bx, &by, &bw, &bh);
    int found = (cells > 0);
    if (found)
        fs_apply_mask(y_va, c_va, w, h, y_stride, c_stride, fmt_48,
                      (int)s_sm_lv, (int)s_wh_lv, y_cached, c_cached);

    s_prev_y_va = y_va;
    s_prev_c_va = c_va;
    s_prev_w = w;
    s_prev_h = h;

    /* 更新状态（菜单 INFO 行 / 日志） */
    s_det_w = (uint16_t)w;
    s_det_h = (uint16_t)h;
    s_det_bx = (uint16_t)(found ? bx : 0);
    s_det_by = (uint16_t)(found ? by : 0);
    s_det_bw = (uint16_t)(found ? bw : 0);
    s_det_bh = (uint16_t)(found ? bh : 0);
    s_det_frames++;
    uint32_t t1 = *(const volatile uint32_t *)(uintptr_t)ADDR_RTOS_SYSTIM_MS;
    s_det_cost_ms = (t1 >= t0) ? (t1 - t0) : 0u;

    FsRec *r = &s_ring[s_ring_wr % FS_REC_MAX];
    r->w = (uint16_t)w;
    r->h = (uint16_t)h;
    r->bx = (uint16_t)(found ? bx : 0);
    r->by = (uint16_t)(found ? by : 0);
    r->bw = (uint16_t)(found ? bw : 0);
    r->bh = (uint16_t)(found ? bh : 0);
    r->sm = (uint8_t)s_sm_lv;
    r->wh = (uint8_t)s_wh_lv;
    r->cells = (uint8_t)cells;
    r->skin_pct = (s_skin_tot > 0u) ? (uint8_t)((s_skin_hits * 100u) / s_skin_tot) : 0u;
    r->cy = s_ctr_y;
    r->ccb = s_ctr_cb;
    r->ccr = s_ctr_cr;
    r->ms = s_det_cost_ms;
    s_ring_wr++;

    s_det_ys = (uint16_t)y_stride;
    s_det_cs = (uint16_t)c_stride;
    s_det_fmt = (uint8_t)(fmt_48 != 0u ? 1u : 0u);
}

static uint32_t fs_hook_a(void *param) {
    if (!__sync_lock_test_and_set(&s_busy, 1)) {
        fs_process(param);
        __sync_lock_release(&s_busy);
    }
    return s_next_a ? s_next_a(param) : 0x12Cu;
}

static uint32_t fs_hook_b(void *param) {
    if (!__sync_lock_test_and_set(&s_busy, 1)) {
        fs_process(param);
        __sync_lock_release(&s_busy);
    }
    return s_next_b ? s_next_b(param) : 0x12Cu;
}

/* ---------------- 菜单项与日志 ---------------- */

static int32_t fs_get_sm(void *ctx) { (void)ctx; return s_sm_lv; }
static int32_t fs_get_wh(void *ctx) { (void)ctx; return s_wh_lv; }

static void fs_set_sm(void *ctx, int32_t v) {
    (void)ctx;
    if (v < 0) v = 0;
    if (v > 5) v = 5;
    s_sm_lv = v;
}

static void fs_set_wh(void *ctx, int32_t v) {
    (void)ctx;
    if (v < 0) v = 0;
    if (v > 5) v = 5;
    s_wh_lv = v;
}

static void fs_append_u32(char *dst, uint32_t *pos, uint32_t cap, uint32_t v) {
    char tmp[12];
    uint32_t n = 0u;
    if (v == 0u) {
        if (*pos + 1u < cap) dst[(*pos)++] = '0';
        dst[*pos] = '\0';
        return;
    }
    while (v > 0u && n < sizeof(tmp)) {
        tmp[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    while (n > 0u && *pos + 1u < cap)
        dst[(*pos)++] = tmp[--n];
    dst[*pos] = '\0';
}

static void fs_append_str(char *dst, uint32_t *pos, uint32_t cap, const char *s) {
    while (*s && *pos + 1u < cap)
        dst[(*pos)++] = *s++;
    dst[*pos] = '\0';
}

static void fs_fmt_face(void *ctx, char *buf, uint32_t max_len) {
    (void)ctx;
    uint32_t pos = 0u;
    if (max_len < 2u) return;
    buf[0] = '\0';
    if (s_det_bw == 0u) {
        fs_append_str(buf, &pos, max_len, "未检测到肤色区（上次拍摄）");
        return;
    }
    fs_append_str(buf, &pos, max_len, "上次肤色区 ");
    fs_append_u32(buf, &pos, max_len, s_det_bx);
    fs_append_str(buf, &pos, max_len, ",");
    fs_append_u32(buf, &pos, max_len, s_det_by);
    fs_append_str(buf, &pos, max_len, " ");
    fs_append_u32(buf, &pos, max_len, s_det_bw);
    fs_append_str(buf, &pos, max_len, "x");
    fs_append_u32(buf, &pos, max_len, s_det_bh);
}

static void fs_fmt_stat(void *ctx, char *buf, uint32_t max_len) {
    (void)ctx;
    uint32_t pos = 0u;
    if (max_len < 2u) return;
    buf[0] = '\0';
    fs_append_str(buf, &pos, max_len, "已处理 ");
    fs_append_u32(buf, &pos, max_len, s_det_frames);
    fs_append_str(buf, &pos, max_len, " 张 / 上次 ");
    fs_append_u32(buf, &pos, max_len, s_det_cost_ms);
    fs_append_str(buf, &pos, max_len, " ms");
}

static void fs_act_dump(void *ctx) {
    (void)ctx;
    if (!s_api) return;
    static char logbuf[1200];
    uint32_t pos = 0u;
    logbuf[0] = '\0';
    fs_append_str(logbuf, &pos, sizeof(logbuf),
                  "# faceskin log: w h | mask x y bw bh | sm wh | cells | skin% Y Cb Cr | ms\n");
    fs_append_str(logbuf, &pos, sizeof(logbuf), "# meta: ys=");
    fs_append_u32(logbuf, &pos, sizeof(logbuf), s_det_ys);
    fs_append_str(logbuf, &pos, sizeof(logbuf), " cs=");
    fs_append_u32(logbuf, &pos, sizeof(logbuf), s_det_cs);
    fs_append_str(logbuf, &pos, sizeof(logbuf), " fmt=");
    fs_append_u32(logbuf, &pos, sizeof(logbuf), s_det_fmt);
    fs_append_str(logbuf, &pos, sizeof(logbuf), "\n");
    uint32_t n = (s_ring_wr < FS_REC_MAX) ? s_ring_wr : FS_REC_MAX;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t idx = (s_ring_wr - n + i) % FS_REC_MAX;
        FsRec *r = &s_ring[idx];
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->w);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->h);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " | ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->bx);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->by);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->bw);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->bh);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " | ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->sm);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->wh);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " | ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->cells);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " | ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->skin_pct);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->cy);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->ccb);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->ccr);
        fs_append_str(logbuf, &pos, sizeof(logbuf), " | ");
        fs_append_u32(logbuf, &pos, sizeof(logbuf), r->ms);
        fs_append_str(logbuf, &pos, sizeof(logbuf), "\n");
    }
    int rc = s_api->file_write_all("A:\\FACE.LOG", logbuf, pos);
    if (rc != 0)
        rc = s_api->file_write_all("B:\\FACE.LOG", logbuf, pos);
    s_api->ui_toast(rc == 0 ? "肤色日志已写入 FACE.LOG" : "日志写入失败", 1500u);
}

static void fs_deinit(void) {
    if (s_api && s_id_a != S5_HOOK_INVALID_ID)
        (void)s_api->hook_remove(s_id_a);
    if (s_api && s_id_b != S5_HOOK_INVALID_ID)
        (void)s_api->hook_remove(s_id_b);
    s_id_a = S5_HOOK_INVALID_ID;
    s_id_b = S5_HOOK_INVALID_ID;
}

__attribute__((section(".text.s5_plugin_init")))
int s5_plugin_init(const S5CoreApi *api) {
    if (!api || api->abi_major != S5_PLUGIN_ABI_MAJOR)
        return -1;
    s_api = api;
    s_sm_lv = 0;
    s_wh_lv = 0;

    (void)api->hook_bl(VA_CDU_ENC_CALL_A, (void *)fs_hook_a,
                       &s_id_a, (void **)&s_next_a);
    (void)api->hook_bl(VA_CDU_ENC_CALL_B, (void *)fs_hook_b,
                       &s_id_b, (void **)&s_next_b);
    if (api->register_deinit)
        (void)api->register_deinit(fs_deinit);

    static const char *const LV_LABELS[6] = { "关", "1", "2", "3", "4", "5" };
    static const S5UiItemSpec items[5] = {
        {
            .plugin_fourcc = FOURCC_FSKN, .item_id = 1u, .kind = S5_UI_ENUM,
            .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
            .label = "肤色磨皮强度",
            .enum_labels = LV_LABELS, .enum_count = 6u,
            .get_val = fs_get_sm, .set_val = fs_set_sm,
        },
        {
            .plugin_fourcc = FOURCC_FSKN, .item_id = 2u, .kind = S5_UI_ENUM,
            .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
            .label = "肤色美白强度",
            .enum_labels = LV_LABELS, .enum_count = 6u,
            .get_val = fs_get_wh, .set_val = fs_set_wh,
        },
        {
            .plugin_fourcc = FOURCC_FSKN, .item_id = 3u, .kind = S5_UI_INFO,
            .flags = S5_UI_FLAG_HIGHLIGHT_ON | S5_UI_FLAG_LIVE,
            .label = "上次肤色处理区域",
            .refresh_ms = 250u,
            .format_val = fs_fmt_face,
        },
        {
            .plugin_fourcc = FOURCC_FSKN, .item_id = 4u, .kind = S5_UI_INFO,
            .flags = S5_UI_FLAG_LIVE,
            .label = "运行状态",
            .refresh_ms = 500u,
            .format_val = fs_fmt_stat,
        },
        {
            .plugin_fourcc = FOURCC_FSKN, .item_id = 5u, .kind = S5_UI_ACTION,
            .label = "导出日志(FACE.LOG)",
            .on_action = fs_act_dump,
        },
    };

    S5UiHandle l1 = api->ui_add_l1_tab("人脸美肤", FOURCC_FSKN);
    if (l1 >= 0) {
        for (uint32_t i = 0u; i < 5u; ++i)
            (void)api->ui_register_item(l1, &items[i]);
    }

    api->trace_push('K');
    api->log_str("[faceskin] face-only smooth+whiten ready (0=off, 1..5 levels)\n");
    return 0;
}
