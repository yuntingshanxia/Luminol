/* S5_ALLOW_NEON */
/* High-Precision 17^3 Direct-YCbCr SOOC JPEG LUT Plugin (lut17.s5p)
 *
 * Key upgrades over legacy 9^3 6-bit 0xBEEF JPEG baking:
 *   1. True 17^3 (4,913-node) full 8-bit Direct-YCbCr->YCbCr tetrahedral interpolation
 *      (exact bit-accurate identity across 0..255, neutral chroma 128 on grid node 8).
 *   2. ARMv7-A NEON SIMD 16-pixel branchless tetrahedral kernel (hardware-verified 15/15
 *      PASS on real DC-S5 Cortex-A7 VFPv4-D32 + RTOS full D0..D31 context save) +
 *      4.8 KB L1-resident Y-only odd-pixel LUT + per-row L1 D-Cache streaming + PLD prefetch.
 *   3. Optional 2x2 Bayer ordered spatial dithering on the 4-bit tetrahedral remainder
 *      (eliminates 8-bit banding in smooth skies & skin tones, zero noise on flat areas).
 *   4. Zero-overhead LUT strength blending (0..100%) pre-baked into both 17^3 JPEG LUT
 *      and 9^3 0xBEEF Live View ISP table (works for ALL built-in presets & SD .S5L slots!).
 *   5. Direct CDU Hardware JPEG Encoder hooks (03_program @ 0x06890D38 & 0x0677A6E6) with
 *      Pass-2 rate-control deduplication (zero double-baking, zero 07_postboot3 touches).
 */
#include "s5_plugin_abi.h"
#include "s5_prof.h"
#include <arm_neon.h>

/* Verified Panasonic DC-S5 (MC801 V2.9) CDU Hardware JPEG Encoder hooks:
 * Real hardware testing (D:\LUT17.LOG) confirmed 100% of still-photo JPEG encodes
 * (6000x4000 main JPG, 1620x1080 RAW preview, 1920x1280 MPF preview, 160x120 EXIF thumb)
 * go through 03_program @ 0x068243C0 via Site B (0x06890D38) in Bank 0 cached DRAM.
 * We hook ONLY the two static 03_program first-pass call sites (zero 07_postboot3 touches
 * so Playback mode switching is 100% untouched!):
 *   - Site A: 0x0677A6E6 (03_program Low-VA, DSC Still JPEG Encoder A, Pass 1)
 *   - Site B: 0x06890D38 (03_program Low-VA, DSC Still JPEG Encoder B, Pass 1)
 *
 * Verified MC801 MMU DRAM table (03_program @ 0x06FF11B0):
 *   Bank 0: phys 0x00000000..0x3FFFFFFF -> cached 0x00000000..0x3FFFFFFF, uncached +0x80000000
 *   Bank 1: phys 0x40000000..0x7FFFFFFF -> cached UNMAPPED (0xDEAD),       uncached +0x80000000
 */
#define VA_CDU_ENC_CALL_A      0x0677A6E6u /* BL 0x068243C0 (F0A9 FE6B) */
#define VA_CDU_ENC_CALL_B      0x06890D38u /* BL 0x068243C0 (F793 FB42) */
#define VA_LV_STYLE_GATE_CALL  0x066AE7C4u /* BL 0x066A07F4 (Live View ISP gate ONLY!) */
#define FN_LV_LUT_APPLY        0x066AE6BDu /* Thumb |1 */

/* 实时LUT悬浮条：物理按键 4 路分发入口（与原厂/核心 Hook 链尾插，绝不改写 NAND） */
#define VA_PHYS_DISPATCH_MAIN  0x0663EB5Au
#define VA_PHYS_DISPATCH_REP   0x0663E87Eu
#define VA_PHYS_DISPATCH_ALT   0x0663FE34u
#define VA_PHYS_DISPATCH_DIAL  0x0663E3A6u
/* 软键分发调用点：fn(uint32_t *ev)，ev[0]=键码，ev[1]==1 表示按下（解码后的高层键码） */
#define VA_SOFT_KEY_CALL       0x064759C6u

#define ADDR_PHOTO_STYLE       0x08CC1864u
#define ADDR_LUT_SLOT_U8       0x08CC576Au
#define ADDR_LCD_VA_EN_U8      0x08CC576Bu
#define ADDR_HDMI_VA_EN_U8     0x08CC576Cu
#define ADDR_LCD_VA_TYPE       0x08BDC310u
#define ADDR_HDMI_VA_TYPE      0x08BDC314u
#define ADDR_LUT_SLOT_U32      0x08BDC330u
#define ADDR_LUT_SLOT_PTRS     0x08A9D47Cu
#define ADDR_LUT_FORCE_DIRTY   0x08A9D471u
#define ADDR_LCD_LUT_DIRTY     0x08AA0CB6u
#define ADDR_HDMI_LUT_DIRTY    0x08AA0CB9u
#define ADDR_LIVE_CLOCK        0x08AA047Au /* Verified 0x06795EBE: u16 yr, u8 mon,day,hr,min,sec */

/* Verified Panasonic DC-S5 (MC801 V2.9) 3-Core SMP uITRON RTOS addresses (03_program.bin) */
#define ADDR_RTOS_MAX_TID      0x08AA7FD4u /* Max valid task ID (0 in single-core QEMU) */
#define ADDR_RTOS_TCB_TBL      0x08E15798u /* TCB pointer table [tid - 1] */
#define FN_CRE_TSK             0x063BF4ADu /* int32_t cre_tsk(int32_t tid, const S5Ctsk *) */
#define FN_SET_TSK_AFFINITY    0x06479F67u /* int32_t set_tsk_affinity(int32_t tid, uint32_t mask) */
#define FN_STA_TSK             0x0647ED1Du /* int32_t sta_tsk(int32_t tid, uint32_t stacd) */
#define FN_WUP_TSK             0x0674E755u /* int32_t wup_tsk(int32_t tid) */
#define FN_TSLP_TSK            0x066F2485u /* int32_t tslp_tsk(int32_t tmout_ms; -1=TMO_FEVR) */
#define FN_GET_PRI             0x0675B789u /* int32_t get_pri(int32_t tid, uint32_t *p_pri) */

#define FOURCC_LUT17           0x3731544Cu /* "LT17" */

/* S5L1 binary container layout (17^3 = 22,660 B, 33^3 = 146,756 B, 32B-aligned blocks) */
#define S5L_MAGIC              0x314C3553u /* "S5L1" */
#define S5L_VERSION            1u
#define S5L_FLAG_BEEF9         0x01u
#define S5L_FLAG_YCBCR17       0x02u
#define S5L_FLAG_YCBCR33       0x04u
#define S5L_HEADER_SIZE        64u
#define S5L_BEEF9_WORDS        1472u       /* 2,944 B (32B aligned) */
#define S5L_YCBCR17_NODES      (17u * 17u * 17u) /* 4,913  (19,652 B) */
#define S5L_YCBCR33_NODES      (33u * 33u * 33u) /* 35,937 (143,748 B) */
#define S5L17_TOTAL_SIZE       (S5L_HEADER_SIZE + S5L_BEEF9_WORDS * 2u + S5L_YCBCR17_NODES * 4u)
#define S5L33_TOTAL_SIZE       (S5L_HEADER_SIZE + S5L_BEEF9_WORDS * 2u + S5L_YCBCR33_NODES * 4u)

#define MODE_OFF               0
#define MAX_SD_LUTS            256u
#define AUTO_SCAN_MAX          100u
#define AUTO_SCAN_MISS_LIMIT   3u
#define AUTO_SCAN_EMPTY_LIMIT  2u

typedef struct {
    char    fname[13];   /* Strict FAT32 8.3 filename (e.g. "001.S5L" / "KODAK23.S5L") */
    uint8_t drv;         /* 0='A', 1='B' */
    uint8_t grid;        /* 17 or 33 */
    char    title[24];   /* Display title from S5L1 header */
    uint8_t base;        /* 基准照片格调：0=未设置 1=标准 2=VLOG 3=709L 4=新经典（存 SD BASE.TXT） */
} S5LutEntry;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t crc32;
    char     title[24];
    uint8_t  reserved[24];
} S5LHeader;

typedef struct {
    S5LHeader hdr;
    uint16_t  beef9[S5L_BEEF9_WORDS];      /* +0x0040 (2,944 B, 32B aligned) */
    uint32_t  ycbcr[S5L_YCBCR33_NODES];    /* +0x0BC0 (143,748 B, holds 17^3 or 33^3 in-place!) */
} S5LLoadBuf;

typedef uint32_t (*cdu_enc_fn)(void *param);
typedef int      (*lv_style_fn)(uint32_t style);
typedef void     (*lv_lut_apply_fn)(uint32_t slot, uint32_t lcd_en, uint32_t hdmi_en);

typedef struct {
    uint32_t tskatr;  /* 0 = TA_HLNG (dormant C task, verified < 4 @ 0x063BF4EA) */
    uint32_t exinf;   /* worker index passed on start */
    void    *task;    /* Thumb entry (|1) */
    uint32_t itskpri; /* 1..511 (lower = higher priority) */
    uint32_t stksz;   /* >= 0xC8 bytes */
    void    *stk;     /* static .bss stack (skips kernel heap malloc @ 0x063BF456) */
} S5Ctsk;

typedef int32_t (*rtos_cre_tsk_fn)(int32_t tid, const S5Ctsk *pk_ctsk);
typedef int32_t (*rtos_set_aff_fn)(int32_t tid, uint32_t cpu_mask);
typedef int32_t (*rtos_sta_tsk_fn)(int32_t tid, uint32_t stacd);
typedef int32_t (*rtos_wup_tsk_fn)(int32_t tid);
typedef int32_t (*rtos_tslp_tsk_fn)(int32_t tmout_ms);
typedef int32_t (*rtos_get_pri_fn)(int32_t tid, uint32_t *p_pri);

#define DIAG_RING_MAX 16u

typedef struct {
    uint8_t  site;      /* 'A' or 'B' */
    uint8_t  ch;
    uint8_t  status;    /* 0=OK(baked), 1=off, 2=style, 3=packed/sz, 4=addr, 5=dup_pass2 */
    uint8_t  fmt_48;    /* 0=4:2:0, !=0=4:2:2 */
    uint16_t w;
    uint16_t h;
    uint16_t ys;
    uint16_t cs;
    uint32_t y_addr;
    uint32_t c_addr;
    uint32_t y_va;
    uint8_t  packed;
    uint8_t  fmt_44;
    uint8_t  grid;      /* 0=stamp-only, 17=17^3, 33=33^3 */
    uint8_t  cached;
    uint32_t y_sample;  /* first 4 bytes of Y plane */
    uint32_t c_sample;  /* first 4 bytes of C plane */
    uint32_t dt_ms;     /* RTOS 1ms wall-clock duration for this encode pass */
    uint32_t y_smp;     /* 入口处 4 行 Y 采样：row 0 / h*1/3 / h*2/3 / h-1（每字节一个采样点） */
    uint32_t y_smp0;    /* 等待采集就绪之前的同一组采样（用于判断等待是否生效） */
    uint16_t wait_ms;   /* 本次为等待帧缓冲写满而让出的毫秒数 */
} Lut17DiagRec;

enum {
    PROF_PH_INV  = 0u,
    PROF_PH_PIX  = 1u,
    PROF_PH_CLN  = 2u,
    PROF_PH_WAIT = 3u,
    PROF_PH_STMP = 4u,
    PROF_PH_CNT  = 5u,
};

typedef struct {
    uint32_t y_va;
    uint32_t c_va;
    uint32_t w;
    uint32_t h;
    uint32_t ys;
    uint32_t cs;
    int      y_cached;
    int      c_cached;
    int      use_dith;
    uint8_t  grid;                  /* 17 or 33 */
    volatile uint32_t running;      /* 1 while strips are open for workers */
    volatile uint32_t next_row;     /* dynamic 16-row work-stealing cursor */
    volatile uint32_t active_mask;  /* bit0=worker0, bit1=worker1 active in strip */
    volatile uint32_t rows_done[3]; /* 0=main, 1=worker0, 2=worker1 */
    volatile uint32_t w_core[2];    /* actual MPIDR core IDs */
} S5LutJob;

/* ============================================================================
 * Persistent Static State (.bss — keeps RTOS stack tiny & hook next slots valid)
 * ============================================================================ */
static const S5CoreApi *s_api         = 0;
static cdu_enc_fn       s_next_cdu_a  = 0;
static cdu_enc_fn       s_next_cdu_b  = 0;
static lv_style_fn      s_next_style  = 0;
static S5HookId         s_id_cdu_a    = S5_HOOK_INVALID_ID;
static S5HookId         s_id_cdu_b    = S5_HOOK_INVALID_ID;
static S5HookId         s_id_style    = S5_HOOK_INVALID_ID;
static volatile uint32_t s_gate_n     = 0u;   /* LV 格调门调用次数（诊断回放是否走此路径） */
static volatile uint32_t s_gate_last  = 0xFFFFFFFFu;

/* Single-buffer DMA + active LUT (146.8 KB holds 17^3 or 33^3 in-place; ~182 KB total in 380 KB arena!) */
static S5LLoadBuf       s_lut_buf     __attribute__((aligned(32)));
static S5LHeader        s_scan_hdr    __attribute__((aligned(32)));
static uint16_t         s_beef_act[S5L_BEEF9_WORDS]   __attribute__((aligned(32)));
static uint8_t          s_lut17_y[S5L_YCBCR17_NODES]  __attribute__((aligned(32)));
static uint32_t         s_w_stk[2][1024]              __attribute__((aligned(8)));
static char             s_log_buf[16384] __attribute__((aligned(32)));
static S5LutEntry       s_catalog[MAX_SD_LUTS];
static uint32_t         s_catalog_cnt = 0u;

/* User-configurable settings (auto-persisted via DevKit UI KV) */
static int32_t          s_enabled     = 1;
static int32_t          s_fn2_en      = 1;   /* Fn2 热键总开关：1=启用，0=关闭（按键交还原厂）*/
static volatile int32_t s_in_pb       = 0;   /* 1=正在回放：Fn2/悬浮条暂停，取景 LUT 暂时还原 */
static int32_t          s_mode        = 1;   /* 0=OFF, 1..s_catalog_cnt = active SD LUT */
static int32_t          s_strength    = 100; /* 0..100% */
static int32_t          s_dither      = 1;   /* 2x2 Bayer ordered dithering */
static int32_t          s_est_prebake = 1;   /* 1=预烘行抽样估算帧（防截断），0=兼容旧观感 */
static int32_t          s_hl_neutral  = 1;   /* 1=高光中性保护（把近白区域的色度拉回中性） */
static int32_t          s_hl_thr      = 200; /* 高光保护起始亮度（输出 Y） */
static int32_t          s_sh_neutral  = 1;   /* 1=暗部中性保护（把暗光下的泛红拉回中性） */
static int32_t          s_sh_thr      = 80;  /* 暗部保护结束亮度（输出 Y 低于此值开始拉回） */
static int32_t          s_all_styles  = 1;   /* 1=all photo styles, 0=V-Log & Custom 1..10 only */
static int32_t          s_stamp_fmt   = 0;   /* 0=OFF, 1..6 = Retro Quartz Red Date Stamp format */
static int32_t          s_stamp_size  = 1;   /* 0=Small, 1=Medium(default), 2=Large */
static int32_t          s_smp_en      = 1;   /* 3-Core SMP multi-threading (toggleable for A/B) */

/* Runtime telemetry & Pass-2 rate-control deduplication */
static uint8_t          s_lut_ready   = 0u;
static uint8_t          s_lut_grid    = 17u; /* 17 or 33 */
static uint8_t          s_beef_ready  = 0u;
static uint8_t          s_sd_err      = 0u;  /* 0=ok, 1=open fail, 2=hdr/size bad, 3=crc bad */
static uint8_t          s_loaded_drv  = 0u;  /* 0='A', 1='B' */
static uint32_t         s_saved_slot1 = 0u;
static int32_t          s_lv_applied  = 0;  /* 1=取景 3D-LUT 槽位当前指向我们的表，需要还原 */
static uint32_t         s_calls_a     = 0u;
static uint32_t         s_calls_b     = 0u;
static uint32_t         s_jpg_hits    = 0u;
/* 每种结束路径的累计计数（诊断“灰片/漏渲染”用）：
 * 0=已套LUT整帧  1=功能关/未加载  2=照片风格不符  3=格式或尺寸被过滤  4=地址非法
 * 5=同一帧重复趟次(已跳过)  6=整帧补烘剩余行相位  7=抽样估算视图(未烘焙) */
static uint32_t         s_st_cnt[8]   = {0u,0u,0u,0u,0u,0u,0u,0u};
static uint32_t         s_last_skip   = 0u; /* 0=none, 1=off, 2=style, 3=fmt/size, 4=addr, 5=dup, 6=partial */
static uint32_t         s_last_w      = 0u;
static uint32_t         s_last_h      = 0u;

/* 同一块 Y/C 缓冲会被码率控制多次编码（整帧、行抽样估算、重试），每次都经过本钩子。
 * 这里按“通道槽位”记住上一次烘焙的几何、已烘焙行数与行 0 内容指纹，
 * 用于判定新趟次是重复、回放还是需要补烘剩余行相位。 */
#define CDU_PREV_SLOTS 2u
typedef struct {
    uint32_t y_va, c_va, w, h;
    uint32_t ys, cs;
    uint32_t row0_fp;   /* 烘焙后行 0 的 4 点 FNV-1a 指纹 */
    uint32_t baked_h;   /* 已烘焙的（抽样视图中）行数 */
    uint32_t cfg_gen;   /* 记录时的配置代数 */
    uint8_t  is_est;    /* 1=该帧是码率估算帧 */
} CduPrevState;
static CduPrevState     s_prev[CDU_PREV_SLOTS];
static uint32_t         s_cfg_gen = 1u; /* LUT/强度/抖动/日期戳变化时自增，作废旧指纹 */
static char             s_active_title[24];

/* ---- 实时LUT取景悬浮条状态（Fn2 物理键直挂，纯 SD 插件实现，零 NAND 写入） ---- */
#define RT_PKT_WORDS           22u
static S5KvHandle       s_kv          = S5_KV_INVALID_HANDLE;
static S5UiHandle       s_hud         = S5_UI_INVALID_HANDLE;
static S5UiHandle       s_page_l1     = S5_UI_INVALID_HANDLE;
static int32_t          s_rt_visible  = 0;   /* 1=悬浮条正在显示 */
static int32_t          s_rt_bypass   = 0;   /* 1=DISP 对比旁路（临时不套 LUT） */
static int32_t          s_rt_arm      = 0;   /* 1=热键学习模式，等待一次 Fn 按键 */
static int32_t          s_rt_pick     = 0;   /* 1=正在为该 LUT 选择基准照片格调 */
static int32_t          s_pick_val    = 1;   /* 1=标准 2=VLOG 3=709L */

/* 悬浮条左右箭头的触控命中区（屏幕坐标，960x640 空间） */
static int32_t          s_rt_arrow_lx = 0;
static int32_t          s_rt_arrow_rx = 0;
static int32_t          s_rt_arrow_y  = 0;
static int32_t          s_rt_arrow_w  = 0;
static int32_t          s_rt_arrow_h  = 0;

/* 触摸边沿检测（固件触摸状态结构，只读轮询，不注入不拦截） */
#define LUT17_TOUCH_STATE   0x0B14CA10u  /* 05_postboot1 触摸状态基址 */
#define LUT17_TOUCH_OFF_T   0x30u        /* 事件时间戳 */
#define LUT17_TOUCH_OFF_X   0x60u        /* x（960 空间） */
#define LUT17_TOUCH_OFF_Y   0x64u        /* y（640 空间） */
static uint32_t         s_tch_t;
static int32_t          s_tch_x = -1;
static int32_t          s_tch_y = -1;
static int32_t          s_tch_side;      /* 0=区外 1=左箭头 2=右箭头 */
static uint32_t         s_tch_fire_t;
static uint32_t         s_arm_prev[RT_PKT_WORDS]; /* 学习模式上一帧原始按键包 */
static int32_t          s_hk_word     = -1;  /* 已学习热键所在 32 位字（-1=未绑定） */
static uint32_t         s_hk_mask     = 0u;  /* 已学习热键位掩码 */
static uint32_t         s_hk_prev     = 0u;  /* 上一次该字的值（上升沿检测） */
static uint32_t         s_dial5_prev  = 0u;  /* pkt[5] 拨盘低 4 位上一状态（逐格脉冲检测） */
static uint32_t         s_rear_dir    = 0u;  /* 后拨盘方向：0=无 1=左(bit26) 2=右(bit27) */
static uint32_t         s_rear_cnt    = 0u;  /* 后拨盘自动重复节流计数 */
/* 热键联调计数（只写内存，由“导出诊断日志”落盘，便于定位 Fn 键路径） */
static uint32_t         s_dbg_hk_ok   = 0u;
static uint32_t         s_dbg_disp    = 0u;
static uint32_t         s_dbg_hits    = 0u;
static uint32_t         s_dbg_dial_phys = 0u;  /* 物理分发里命中拨盘次数 */
static uint32_t         s_dbg_dial_hud  = 0u;  /* HUD 回调里收到拨盘次数 */
static uint32_t         s_dbg_bind    = 0u;
static uint32_t         s_dbg_lrn_n   = 0u;
static uint32_t         s_dbg_lrn_w[8];
static uint32_t         s_dbg_lrn_d[8];
/* 热键学习候选：需“同一键位、松开后再按一次”才确认，避免误绑半按快门 */
static uint32_t         s_cand_w      = 0u;
static uint32_t         s_cand_m      = 0u;
static uint32_t         s_cand_cnt    = 0u;
static uint32_t         s_cand_held   = 0u;
/* 被动按键包诊断：无论是否学习，始终记录 4 路分发中出现的原始字与上升沿。
 * 只读 pkt 并写内存，绝不消费按键，用于判定 Fn2 是否真的进入按键包。 */
static uint32_t         s_pkt_prev[RT_PKT_WORDS];
static uint32_t         s_pkt_seen[RT_PKT_WORDS];  /* 曾经出现过的位（OR） */
static uint32_t         s_pkt_edge[RT_PKT_WORDS];  /* 曾经出现过的上升沿位（OR） */
static uint32_t         s_pkt_calls   = 0u;        /* 被动捕获累计调用数 */
/* 逐次快照：仅在“规范化签名”变化时记录，过滤自动重复与多路表示差异。
 * 仅取关键低字；w12~w15 经两次开机比对为常量噪声，已排除。 */
#define RT_SNAP_MAX        32u
#define RT_SNAP_WORDS      7u
static const uint8_t    k_snap_words[RT_SNAP_WORDS] = {
    0u, 1u, 2u, 3u, 5u, 9u, 10u
};
/* 拨盘事件专用环形记录：每次“方向位变化”的完整 16 字包，用于找出逐格计数位/前后拨盘差异 */
#define RT_DIAL_MAX        32u
static uint32_t         s_dial_ev[RT_DIAL_MAX][16];
static uint8_t          s_dial_ev_vis[RT_DIAL_MAX];
static uint32_t         s_dial_ev_n   = 0u;
static uint32_t         s_dial_last[16];
static uint8_t          s_dial_last_have = 0u;
/* 后拨盘逐次原始序列：记录每次调用时 (pkt0|1|3)>>26 的值(1=0x04,2=0x08)与悬浮条状态 */
static uint8_t          s_rseq_val[64];
static uint8_t          s_rseq_vis[64];
static uint32_t         s_rseq_n     = 0u;
static uint32_t         s_rear_calls = 0u;
static uint32_t         s_snap[RT_SNAP_MAX][RT_SNAP_WORDS];
static uint8_t          s_snap_src[RT_SNAP_MAX];
static uint32_t         s_snap_n      = 0u;
static uint32_t         s_sig_prev    = 0u;
static uint8_t          s_sig_have    = 0u;
/* 软键码诊断：记录解码后的键码 ev[0] 与按下标志 ev[1]，用于识别 Fn2 的稳定键码 */
typedef void (*soft_key_fn)(uint32_t *ev);
#define RT_SK_MAX          32u
static soft_key_fn      s_next_soft_key = 0;
static S5HookId         s_id_soft_key   = S5_HOOK_INVALID_ID;
static uint32_t         s_sk_calls      = 0u;
static uint32_t         s_sk_n          = 0u;
static uint32_t         s_sk_code[RT_SK_MAX];
static uint32_t         s_sk_flag[RT_SK_MAX];

/* Lock-free in-RAM diagnostic ring & hardware micro-profiler (flushed ONLY on UI click) */
static Lut17DiagRec     s_diag_ring[DIAG_RING_MAX];
static uint32_t         s_diag_wr     = 0u;
static S5ProfSession    s_prof;

/* 3-Core SMP dynamic 16-row work-stealing pool state */
static S5LutJob         s_job         __attribute__((aligned(32)));
static uint8_t          s_smp_state   = 0u; /* 0=uninit, 1=ready(3-core), 2=disabled/unavailable */
static uint8_t          s_smp_workers = 0u; /* count of active worker threads (0..2) */
/* 编码趟次排队自旋锁：并发编码必须是“排队串行”，绝不能直通跳过（跳过会漏烘一整个趟次） */
static volatile uint32_t s_cdu_lock_next = 0u;
static volatile uint32_t s_cdu_lock_now  = 0u;
static int32_t          s_w_tid[2]    = { 0, 0 };
static uint32_t         s_w_aff[2]    = { 0u, 0u };
static uint32_t         s_w_pri       = 0u;
static int32_t          s_w_rc[6]     = { 0, 0, 0, 0, 0, 0 }; /* cre0,aff0,sta0,cre1,aff1,sta1 */

/* ============================================================================
 * Small Zero-Dependency Helpers (Strict Alignment Safe)
 * ============================================================================ */

static inline uint8_t clamp_u8(int32_t v) {
    uint32_t out;
    __asm__("usat %0, #8, %1" : "=r"(out) : "r"(v));
    return (uint8_t)out;
}

static inline uint32_t get32_le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void str_copy(char *dst, const char *src, uint32_t cap) {
    if (cap == 0u) return;
    uint32_t i = 0u;
    while (src[i] && i + 1u < cap) {
        dst[i] = src[i];
        ++i;
    }
    dst[i] = '\0';
}

static void str_append(char *dst, uint32_t *pos, uint32_t cap, const char *s) {
    while (*s && *pos + 1u < cap)
        dst[(*pos)++] = *s++;
    dst[*pos] = '\0';
}

static void str_append_u32(char *dst, uint32_t *pos, uint32_t cap, uint32_t v) {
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

static void str_append_i32(char *dst, uint32_t *pos, uint32_t cap, int32_t v) {
    if (v < 0) {
        if (*pos + 1u < cap) dst[(*pos)++] = '-';
        dst[*pos] = '\0';
        str_append_u32(dst, pos, cap, (uint32_t)(-(v + 1)) + 1u);
    } else {
        str_append_u32(dst, pos, cap, (uint32_t)v);
    }
}

/* Compact IEEE 802.3 CRC32 (nibble-table, 64 B rodata, zero stack overhead) */
static uint32_t calc_crc32(const uint8_t *data, uint32_t len) {
    static const uint32_t LUT[16] = {
        0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
        0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
        0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
        0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu,
    };
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < len; ++i) {
        crc ^= data[i];
        crc = (crc >> 4) ^ LUT[crc & 0xFu];
        crc = (crc >> 4) ^ LUT[crc & 0xFu];
    }
    return ~crc;
}

static void str_append_hex32(char *dst, uint32_t *pos, uint32_t cap, uint32_t v) {
    static const char HEX[16] = "0123456789ABCDEF";
    for (int sh = 28; sh >= 0; sh -= 4) {
        if (*pos + 1u < cap)
            dst[(*pos)++] = HEX[(v >> sh) & 0xFu];
    }
    dst[*pos] = '\0';
}

/* Translate CDU hardware DMA/phys or VA address to CPU-accessible VA using
 * verified MC801 kernel MMU table @ 0x06FF11B0:
 *   Bank 0: phys 0x00000000..0x3FFFFFFF -> cached 0x00000000..0x3FFFFFFF, uncached +0x80000000
 *   Bank 1: phys 0x40000000..0x7FFFFFFF -> cached UNMAPPED,               uncached +0x80000000
 * Excludes < 0x06000000 (vectors/OS/MMIO) for strict safety. */
static uint32_t cdu_addr_to_cpu_va(uint32_t addr, uint32_t bytes, int *out_cached) {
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

/* ============================================================================
 * 9^3 0xBEEF Live View ISP Packer + 17^3 Strength Blender (Pure Integer)
 * ============================================================================ */

/* Verified Panasonic DC-S5 V2.9 (MC801) 0x06E39EB4 9^3 octant slot map */
static const uint16_t BEEF9_SLOT_OFF[729] = {
    0, 125, 1, 126, 2, 127, 3, 128, 96, 405, 505, 406, 506, 407, 507, 408,
    508, 485, 16, 141, 17, 142, 18, 143, 19, 144, 100, 421, 521, 422, 522, 423,
    523, 424, 524, 489, 32, 157, 33, 158, 34, 159, 35, 160, 104, 437, 537, 438,
    538, 439, 539, 440, 540, 493, 48, 173, 49, 174, 50, 175, 51, 176, 108, 453,
    553, 454, 554, 455, 555, 456, 556, 497, 64, 189, 65, 190, 66, 191, 67, 192,
    116, 225, 325, 226, 326, 227, 327, 228, 328, 305, 585, 665, 586, 666, 587, 667,
    588, 668, 649, 241, 341, 242, 342, 243, 343, 244, 344, 309, 601, 681, 602, 682,
    603, 683, 604, 684, 653, 257, 357, 258, 358, 259, 359, 260, 360, 313, 617, 697,
    618, 698, 619, 699, 620, 700, 657, 273, 373, 274, 374, 275, 375, 276, 376, 317,
    633, 713, 634, 714, 635, 715, 636, 716, 661, 289, 389, 290, 390, 291, 391, 292,
    392, 321, 4, 129, 5, 130, 6, 131, 7, 132, 97, 409, 509, 410, 510, 411,
    511, 412, 512, 486, 20, 145, 21, 146, 22, 147, 23, 148, 101, 425, 525, 426,
    526, 427, 527, 428, 528, 490, 36, 161, 37, 162, 38, 163, 39, 164, 105, 441,
    541, 442, 542, 443, 543, 444, 544, 494, 52, 177, 53, 178, 54, 179, 55, 180,
    109, 457, 557, 458, 558, 459, 559, 460, 560, 498, 68, 193, 69, 194, 70, 195,
    71, 196, 117, 229, 329, 230, 330, 231, 331, 232, 332, 306, 589, 669, 590, 670,
    591, 671, 592, 672, 650, 245, 345, 246, 346, 247, 347, 248, 348, 310, 605, 685,
    606, 686, 607, 687, 608, 688, 654, 261, 361, 262, 362, 263, 363, 264, 364, 314,
    621, 701, 622, 702, 623, 703, 624, 704, 658, 277, 377, 278, 378, 279, 379, 280,
    380, 318, 637, 717, 638, 718, 639, 719, 640, 720, 662, 293, 393, 294, 394, 295,
    395, 296, 396, 322, 8, 133, 9, 134, 10, 135, 11, 136, 98, 413, 513, 414,
    514, 415, 515, 416, 516, 487, 24, 149, 25, 150, 26, 151, 27, 152, 102, 429,
    529, 430, 530, 431, 531, 432, 532, 491, 40, 165, 41, 166, 42, 167, 43, 168,
    106, 445, 545, 446, 546, 447, 547, 448, 548, 495, 56, 181, 57, 182, 58, 183,
    59, 184, 110, 461, 561, 462, 562, 463, 563, 464, 564, 499, 72, 197, 73, 198,
    74, 199, 75, 200, 118, 233, 333, 234, 334, 235, 335, 236, 336, 307, 593, 673,
    594, 674, 595, 675, 596, 676, 651, 249, 349, 250, 350, 251, 351, 252, 352, 311,
    609, 689, 610, 690, 611, 691, 612, 692, 655, 265, 365, 266, 366, 267, 367, 268,
    368, 315, 625, 705, 626, 706, 627, 707, 628, 708, 659, 281, 381, 282, 382, 283,
    383, 284, 384, 319, 641, 721, 642, 722, 643, 723, 644, 724, 663, 297, 397, 298,
    398, 299, 399, 300, 400, 323, 12, 137, 13, 138, 14, 139, 15, 140, 99, 417,
    517, 418, 518, 419, 519, 420, 520, 488, 28, 153, 29, 154, 30, 155, 31, 156,
    103, 433, 533, 434, 534, 435, 535, 436, 536, 492, 44, 169, 45, 170, 46, 171,
    47, 172, 107, 449, 549, 450, 550, 451, 551, 452, 552, 496, 60, 185, 61, 186,
    62, 187, 63, 188, 111, 465, 565, 466, 566, 467, 567, 468, 568, 500, 76, 201,
    77, 202, 78, 203, 79, 204, 119, 237, 337, 238, 338, 239, 339, 240, 340, 308,
    597, 677, 598, 678, 599, 679, 600, 680, 652, 253, 353, 254, 354, 255, 355, 256,
    356, 312, 613, 693, 614, 694, 615, 695, 616, 696, 656, 269, 369, 270, 370, 271,
    371, 272, 372, 316, 629, 709, 630, 710, 631, 711, 632, 712, 660, 285, 385, 286,
    386, 287, 387, 288, 388, 320, 645, 725, 646, 726, 647, 727, 648, 728, 664, 301,
    401, 302, 402, 303, 403, 304, 404, 324, 80, 205, 81, 206, 82, 207, 83, 208,
    120, 469, 569, 470, 570, 471, 571, 472, 572, 501, 84, 209, 85, 210, 86, 211,
    87, 212, 121, 473, 573, 474, 574, 475, 575, 476, 576, 502, 88, 213, 89, 214,
    90, 215, 91, 216, 122, 477, 577, 478, 578, 479, 579, 480, 580, 503, 92, 217,
    93, 218, 94, 219, 95, 220, 123, 481, 581, 482, 582, 483, 583, 484, 584, 504,
    112, 221, 113, 222, 114, 223, 115, 224, 124
};

/* 取景（ISP 9³ 0xBEEF）专用强度：9³ 每轴只有 8 段折线、节点输出仅 6-bit，
 * 100% 强曲线在渐变区会出现“梯田”状彩色断层；降到 85% 并向节点原始 RGB 回掺，
 * 可显著减轻断层。照片走 33³，仍按用户设置的强度处理，不受此值影响。 */
#define LUT17_LV_PCT 85

/* Pack active 9^3 0xBEEF ISP Live View table from s_lut_buf.ycbcr
 * (17^3 or 33^3, at s_strength), then blend to LUT17_LV_PCT and dither. */
static void rebuild_beef9_active(void) {
    if (!s_lut_ready) {
        s_beef_ready = 0u;
        return;
    }

    /* Universal path: bake 9^3 0xBEEF directly from active 17^3 or 33^3 s_lut_buf.ycbcr */
    for (uint32_t i = 0u; i < S5L_BEEF9_WORDS; ++i)
        s_beef_act[i] = 0u;
    s_beef_act[0] = 0xBEEFu;
    s_beef_act[1] = 1u;

    const int is33     = (s_lut_grid == 33u);
    const uint32_t scb = is33 ? 33u : 17u;
    const uint32_t scr = is33 ? 1089u : 289u;
    const uint32_t sdg = scr + scb + 1u;
    const uint32_t sh  = is33 ? 3u : 4u;
    const uint32_t msk = is33 ? 7u : 15u;
    const uint32_t thr = is33 ? 252u : 248u;
    const uint32_t scl = is33 ? 8u : 16u;
    const uint32_t rnd = is33 ? 4u : 8u;

    for (uint32_t bi = 0u; bi < 9u; ++bi) {
        int32_t b = (int32_t)((bi == 8u) ? 255u : (bi << 5));
        for (uint32_t gi = 0u; gi < 9u; ++gi) {
            int32_t g = (int32_t)((gi == 8u) ? 255u : (gi << 5));
            for (uint32_t ri = 0u; ri < 9u; ++ri) {
                int32_t r = (int32_t)((ri == 8u) ? 255u : (ri << 5));
                uint32_t y_u  = (uint32_t)clamp_u8((77 * r + 150 * g + 29 * b + 128) >> 8);
                uint32_t cb_u = (uint32_t)clamp_u8(((-43 * r - 85 * g + 128 * b + 128) >> 8) + 128);
                uint32_t cr_u = (uint32_t)clamp_u8(((128 * r - 107 * g - 21 * b + 128) >> 8) + 128);

                const uint32_t *p = s_lut_buf.ycbcr + (cr_u >> sh) * scr + (cb_u >> sh) * scb + (y_u >> sh);
                uint32_t yw  = (y_u  & msk) + (y_u  >= thr ? 1u : 0u);
                uint32_t cbw = (cb_u & msk) + (cb_u >= thr ? 1u : 0u);
                uint32_t crw = (cr_u & msk) + (cr_u >= thr ? 1u : 0u);
                uint32_t v0 = p[0], v3 = p[sdg], v1, v2, w1, w2, w3;
                if (cbw >= crw) {
                    if (yw >= cbw)      { v1 = p[1];   v2 = p[scb + 1u]; w1 = yw;  w2 = cbw; w3 = crw; }
                    else if (yw >= crw) { v1 = p[scb]; v2 = p[scb + 1u]; w1 = cbw; w2 = yw;  w3 = crw; }
                    else                { v1 = p[scb]; v2 = p[scr + scb]; w1 = cbw; w2 = crw; w3 = yw;  }
                } else {
                    if (yw >= crw)      { v1 = p[1];   v2 = p[scr + 1u]; w1 = yw;  w2 = crw; w3 = cbw; }
                    else if (yw >= cbw) { v1 = p[scr]; v2 = p[scr + 1u]; w1 = crw; w2 = yw;  w3 = cbw; }
                    else                { v1 = p[scr]; v2 = p[scr + scb]; w1 = crw; w2 = cbw; w3 = yw;  }
                }
                uint32_t k0 = scl - w1, k1 = w1 - w2, k2 = w2 - w3, k3 = w3;
                uint32_t ycr = (v0 & 0x00FF00FFu) * k0 + (v1 & 0x00FF00FFu) * k1 +
                               (v2 & 0x00FF00FFu) * k2 + (v3 & 0x00FF00FFu) * k3 + (rnd | (rnd << 16));
                uint32_t cbv = ((v0 >> 8) & 0xFFu) * k0 + ((v1 >> 8) & 0xFFu) * k1 +
                               ((v2 >> 8) & 0xFFu) * k2 + ((v3 >> 8) & 0xFFu) * k3 + rnd;

                int32_t yo  = (int32_t)((ycr >> sh) & 0xFFu);
                int32_t cbo = (int32_t)((cbv >> sh) & 0xFFu) - 128;
                int32_t cro = (int32_t)((ycr >> (16u + sh)) & 0xFFu) - 128;

                uint32_t ro = (uint32_t)clamp_u8(yo + ((359 * cro + 128) >> 8));
                uint32_t go = (uint32_t)clamp_u8(yo - ((88 * cbo + 183 * cro + 128) >> 8));
                uint32_t bo = (uint32_t)clamp_u8(yo + ((454 * cbo + 128) >> 8));

                /* ① 取景专用 85% 强度：向节点原始 RGB（即 LUT 输入）回掺 15%，
                 *    直接把 9³ 折线段间斜率突变削弱 15%，照片路径不受影响。 */
                ro = (ro * LUT17_LV_PCT + (uint32_t)r * (100u - LUT17_LV_PCT) + 50u) / 100u;
                go = (go * LUT17_LV_PCT + (uint32_t)g * (100u - LUT17_LV_PCT) + 50u) / 100u;
                bo = (bo * LUT17_LV_PCT + (uint32_t)b * (100u - LUT17_LV_PCT) + 50u) / 100u;

                int32_t r6 = (int32_t)((ro * 63u + 127u) / 255u);
                int32_t g6 = (int32_t)((go * 63u + 127u) / 255u);
                int32_t b6 = (int32_t)((bo * 63u + 127u) / 255u);

                /* ② 3D 有序抖动 ±1 个 6-bit LSB（≈4 个 8-bit 级）：
                 *    按节点在 (b,g,r) 三维上的棋盘相位交替加减，ISP 插值时
                 *    会把台阶打散成细小颗粒，平坦区不产生噪点。 */
                {
                    uint32_t ph = (ri + gi * 2u + bi) % 3u;
                    if (ph != 0u) {
                        int32_t off = (ph == 1u) ? 1 : -1;
                        r6 += off; g6 += off; b6 += off;
                        if (r6 < 0) r6 = 0; else if (r6 > 63) r6 = 63;
                        if (g6 < 0) g6 = 0; else if (g6 > 63) g6 = 63;
                        if (b6 < 0) b6 = 0; else if (b6 > 63) b6 = 63;
                    }
                }

                uint32_t slot = BEEF9_SLOT_OFF[bi * 81u + gi * 9u + ri];
                s_beef_act[2u + slot * 2u]      = (uint16_t)(((uint32_t)r6 & 0x3Fu) | (((uint32_t)b6 & 0x3Fu) << 6) | (((uint32_t)g6 & 0x0Fu) << 12));
                s_beef_act[2u + slot * 2u + 1u] = (uint16_t)(((uint32_t)g6 >> 4) & 0x03u);
            }
        }
    }
    s_beef_ready = 1u;
}

/* 中性保护：输出越靠近两端（暗部 lo 以下 / 高光 hi 以上），把 Cb/Cr 按比例拉回 128。
 * 暖调 LUT 会把“暖光下的暗白/近白区域”继续推暖，照片上表现为暗部或高光泛淡红。 */
static inline uint32_t isqrt_u32(uint32_t v) {
    uint32_t r = 0u, bit = 1u << 30;
    while (bit > v) bit >>= 2;
    while (bit != 0u) {
        if (v >= r + bit) {
            v -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

static inline void chroma_neutralize(uint32_t oy, uint32_t lo, uint32_t hi,
                                     uint32_t in_cb, uint32_t in_cr,
                                     uint32_t *pcb, uint32_t *pcr) {
    uint32_t t = 0u;
    if (lo > 0u && oy < lo) {
        /* 关键：判断依据用“LUT 输入色度”（拍摄时的真实色度），而不是输出色度。
         * 白/灰墙在输入侧本就接近中性，但 LUT 把亮度压暗后相对饱和度暴涨 → 出现红块；
         * 这里只对“输入接近中性”的暗部去红，彩色物体（红衣服/花/木色）输入色度大，原样保留。 */
        uint32_t icb = (in_cb > 128u) ? (in_cb - 128u) : (128u - in_cb);
        uint32_t icr = (in_cr > 128u) ? (in_cr - 128u) : (128u - in_cr);
        if (icb > 32u || icr > 32u)
            return;
        uint32_t x = ((lo - oy) * 256u) / lo;
        t = 16u * isqrt_u32(x);
    }
    else if (hi < 255u && oy > hi)
        t = ((oy - hi) * 256u) / (255u - hi);
    if (t == 0u)
        return;
    if (t > 256u) t = 256u;
    *pcb = (*pcb * (256u - t) + 128u * t + 128u) >> 8;
    *pcr = (*pcr * (256u - t) + 128u * t + 128u) >> 8;
}

/* Blend s_lut_buf.ycbcr IN-PLACE with exact identity according to s_strength (0..100%).
 * Supports both 17^3 (also populates 4.8 KB L1-hot s_lut17_y) and 33^3! */
static void rebuild_active_lut(void) {
    if (!s_lut_ready) {
        s_beef_ready = 0u;
        return;
    }

    int32_t pct = s_strength;
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;

    const uint32_t grid = (s_lut_grid == 33u) ? 33u : 17u;
    const uint32_t sh   = (grid == 33u) ? 3u : 4u;

    uint32_t hi_thr = (s_hl_neutral != 0) ? (uint32_t)s_hl_thr : 255u;
    uint32_t lo_thr = (s_sh_neutral != 0) ? (uint32_t)s_sh_thr : 0u;
    if (hi_thr < 128u) hi_thr = 128u;
    if (hi_thr > 250u) hi_thr = 250u;
    if (lo_thr > 220u) lo_thr = 220u;

    if (pct == 100) {
        uint32_t total = (grid == 17u) ? S5L_YCBCR17_NODES : S5L_YCBCR33_NODES;
        for (uint32_t i = 0u; i < total; ++i) {
            uint32_t raw = s_lut_buf.ycbcr[i];
            uint32_t oy  = raw & 0xFFu;
            uint32_t ocb = (raw >> 8) & 0xFFu;
            uint32_t ocr = (raw >> 16) & 0xFFu;
            uint32_t cb_i = (i / grid) % grid;
            uint32_t cr_i = i / (grid * grid);
            uint32_t id_cb = (cb_i == grid - 1u) ? 255u : (cb_i << sh);
            uint32_t id_cr = (cr_i == grid - 1u) ? 255u : (cr_i << sh);
            chroma_neutralize(oy, lo_thr, hi_thr, id_cb, id_cr, &ocb, &ocr);
            if (grid == 17u)
                s_lut17_y[i] = (uint8_t)oy;
            s_lut_buf.ycbcr[i] = (oy & 0xFFu) | ((ocb & 0xFFu) << 8) | ((ocr & 0xFFu) << 16);
        }
        rebuild_beef9_active();
        return;
    }

    uint32_t alpha = (uint32_t)((pct * 256 + 50) / 100);
    uint32_t inv   = 256u - alpha;
    uint32_t idx   = 0u;

    for (uint32_t cr_i = 0u; cr_i < grid; ++cr_i) {
        uint32_t id_cr = (cr_i == grid - 1u) ? 255u : (cr_i << sh);
        for (uint32_t cb_i = 0u; cb_i < grid; ++cb_i) {
            uint32_t id_cb = (cb_i == grid - 1u) ? 255u : (cb_i << sh);
            for (uint32_t y_i = 0u; y_i < grid; ++y_i) {
                uint32_t id_y = (y_i == grid - 1u) ? 255u : (y_i << sh);
                uint32_t raw  = s_lut_buf.ycbcr[idx];
                uint32_t ry   = raw & 0xFFu;
                uint32_t rcb  = (raw >> 8) & 0xFFu;
                uint32_t rcr  = (raw >> 16) & 0xFFu;

                uint32_t oy   = (ry * alpha + id_y * inv + 128u) >> 8;
                uint32_t ocb  = (rcb * alpha + id_cb * inv + 128u) >> 8;
                uint32_t ocr  = (rcr * alpha + id_cr * inv + 128u) >> 8;
                chroma_neutralize(oy, lo_thr, hi_thr, id_cb, id_cr, &ocb, &ocr);
                if (grid == 17u)
                    s_lut17_y[idx] = (uint8_t)oy;
                s_lut_buf.ycbcr[idx++] = (oy & 0xFFu) | ((ocb & 0xFFu) << 8) | ((ocr & 0xFFu) << 16);
            }
        }
    }
    rebuild_beef9_active();
}

/* ============================================================================
 * Live View ISP 3D-LUT Hardware Sync（取景持续套 LUT，与照片一致）
 * ============================================================================ */

static int base_matches(uint8_t b); /* 前置声明（定义见下方 LUT 目录区） */

/* 还原原厂取景 LUT 槽位：只要本插件替换过就必须写回（原值可能为 0）。 */
static void restore_lv_slot(void) {
    if (!s_lv_applied)
        return;
    volatile uint32_t *slot_ptrs = (volatile uint32_t *)(uintptr_t)ADDR_LUT_SLOT_PTRS;
    uint32_t beef_addr = (uint32_t)(uintptr_t)&s_beef_act[0];
    if (slot_ptrs[1] == beef_addr)
        slot_ptrs[1] = s_saved_slot1;
    *(volatile uint8_t *)(uintptr_t)ADDR_LUT_SLOT_U8  = 0u;
    *(volatile uint32_t *)(uintptr_t)ADDR_LUT_SLOT_U32 = 0u;
    *(volatile uint8_t *)(uintptr_t)ADDR_LCD_VA_EN_U8 = 0u;
    *(volatile uint8_t *)(uintptr_t)ADDR_HDMI_VA_EN_U8 = 0u;
    *(volatile uint32_t *)(uintptr_t)ADDR_LCD_VA_TYPE = 0u;
    *(volatile uint32_t *)(uintptr_t)ADDR_HDMI_VA_TYPE = 0u;
    volatile uint8_t *dirty = (volatile uint8_t *)(uintptr_t)ADDR_LUT_FORCE_DIRTY;
    dirty[0] = 1u;
    dirty[1] = 1u;
    *(volatile uint8_t *)(uintptr_t)ADDR_LCD_LUT_DIRTY = 1u;
    *(volatile uint8_t *)(uintptr_t)ADDR_HDMI_LUT_DIRTY = 1u;
    ((lv_lut_apply_fn)(uintptr_t)FN_LV_LUT_APPLY)(0u, 0u, 0u);
    s_lv_applied = 0;
}

static void sync_liveview_isp(void) {
    volatile uint32_t *slot_ptrs = (volatile uint32_t *)(uintptr_t)ADDR_LUT_SLOT_PTRS;
    uint32_t beef_addr = (uint32_t)(uintptr_t)&s_beef_act[0];

    /* 生效格调判定：仅 V-Log(0x0A)/HLG(0x0B)，或“全部照片格调” */
    uint8_t ps = *(const volatile uint8_t *)(uintptr_t)ADDR_PHOTO_STYLE;
    int style_ok = s_all_styles || (ps == 0x0Au) || (ps == 0x0Bu);

    /* 已登记基准格调的 LUT：当前照片格调不一致时临时禁止（还原原厂取景表），
     * 格调重新一致后自动恢复。 */
    if (s_mode >= 1 && (uint32_t)s_mode <= s_catalog_cnt) {
        uint8_t b = s_catalog[s_mode - 1].base;
        if (b != 0u && !base_matches(b))
            style_ok = 0;
    }

    /* 取景持续套 LUT（与照片一致）：只要 LUT 启用且格调匹配就同步 ISP 3D-LUT；
     * DISP 对比旁路（s_rt_bypass）可临时关掉做 A/B 对比。 */
    if (!style_ok || s_rt_bypass ||
        !s_enabled || s_mode == MODE_OFF || !s_beef_ready) {
        restore_lv_slot();
        return;
    }

    if (s_beef_act[0] != 0xBEEFu || s_beef_act[1] != 1u)
        return;

    s_api->dcache_clean(beef_addr, S5L_BEEF9_WORDS * 2u);
    if (slot_ptrs[1] != beef_addr)
        s_saved_slot1 = slot_ptrs[1]; /* 原值可能是 0（相机尚未初始化），关闭时同样写回 0 */
    slot_ptrs[1] = beef_addr;
    s_lv_applied = 1;

    *(volatile uint8_t *)(uintptr_t)ADDR_LUT_SLOT_U8 = 1u;
    *(volatile uint32_t *)(uintptr_t)ADDR_LUT_SLOT_U32 = 1u;
    *(volatile uint8_t *)(uintptr_t)ADDR_LCD_VA_EN_U8 = 1u;
    *(volatile uint8_t *)(uintptr_t)ADDR_HDMI_VA_EN_U8 = 1u;
    *(volatile uint32_t *)(uintptr_t)ADDR_LCD_VA_TYPE = 1u;
    *(volatile uint32_t *)(uintptr_t)ADDR_HDMI_VA_TYPE = 1u;

    volatile uint8_t *dirty = (volatile uint8_t *)(uintptr_t)ADDR_LUT_FORCE_DIRTY;
    dirty[0] = 1u;
    dirty[1] = 1u;
    *(volatile uint8_t *)(uintptr_t)ADDR_LCD_LUT_DIRTY = 1u;
    *(volatile uint8_t *)(uintptr_t)ADDR_HDMI_LUT_DIRTY = 1u;

    ((lv_lut_apply_fn)(uintptr_t)FN_LV_LUT_APPLY)(1u, 1u, 1u);
}

/* ============================================================================
 * Dynamic SD LUT Catalog (Up to 256 Strict FAT32 8.3 *.S5L — Zero Missing Shown!)
 *
 * Discovery order at startup:
 *   1. Optional manifest A:\LUT\S5L.TXT / B:\LUT\S5L.TXT (and *.S5L lines in LIST.TXT)
 *      -> supports up to 256 arbitrary 8.3 *.S5L filenames!
 *   2. Zero-config numbered auto-scan: 001.S5L .. 100.S5L (A:\ then B:\),
 *      stopping early after 10 consecutive empty slots.
 * Only files that physically exist and carry a valid S5L1 64B header are listed!
 * ============================================================================ */

static char ascii_upper(char c) {
    return (c >= 'a' && c <= 'z') ? (char)(c - ('a' - 'A')) : c;
}

static int str_eq_ascii(const char *a, const char *b) {
    while (*a && *b) {
        if (*a != *b) return 0;
        ++a; ++b;
    }
    return (*a == '\0' && *b == '\0');
}

/* Validate & normalize a strict FAT32 8.3 *.S5L filename -> out[13] */
static int norm_s5l_83_name(const char *in, char out[13]) {
    uint32_t base = 0u, ext = 0u, pos = 0u;
    int seen_dot = 0;
    for (uint32_t i = 0u; in[i] != '\0'; ++i) {
        char c = ascii_upper(in[i]);
        if (c == '.') {
            if (seen_dot || base == 0u) return 0;
            seen_dot = 1;
            out[pos++] = '.';
            continue;
        }
        int ok = (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return 0;
        if (!seen_dot) {
            if (++base > 8u) return 0;
        } else {
            if (++ext > 3u) return 0;
        }
        if (pos >= 12u) return 0;
        out[pos++] = c;
    }
    out[pos] = '\0';
    if (!seen_dot || base == 0u || ext != 3u) return 0;
    if (out[pos - 3u] != 'S' || out[pos - 2u] != '5' || out[pos - 1u] != 'L') return 0;
    return 1;
}

static void build_lut_path(char dst[24], uint8_t drv, const char *fname) {
    uint32_t pos = 0u;
    dst[pos++] = (drv == 0u) ? 'A' : 'B';
    dst[pos++] = ':';
    dst[pos++] = '\\';
    dst[pos++] = 'L';
    dst[pos++] = 'U';
    dst[pos++] = 'T';
    dst[pos++] = '\\';
    for (uint32_t i = 0u; fname[i] && pos < 23u; ++i)
        dst[pos++] = fname[i];
    dst[pos] = '\0';
}

static int catalog_contains(const char *fname) {
    for (uint32_t i = 0u; i < s_catalog_cnt; ++i) {
        if (str_eq_ascii(s_catalog[i].fname, fname))
            return 1;
    }
    return 0;
}

/* Probe 64-byte S5L1 header (1 sector) and append to catalog ONLY if physically present & valid */
static int try_add_catalog_entry(const char *raw_name, int prefer_drv) {
    if (s_catalog_cnt >= MAX_SD_LUTS || !s_api)
        return 0;
    char norm[13];
    if (!norm_s5l_83_name(raw_name, norm))
        return 0;
    if (catalog_contains(norm))
        return 1; /* already present -> counts as existing */

    uint32_t drv_order[2] = { (prefer_drv == 1) ? 1u : 0u, (prefer_drv == 1) ? 0u : 1u };
    for (uint32_t k = 0u; k < 2u; ++k) {
        char path[24];
        uint32_t got = 0u;
        build_lut_path(path, (uint8_t)drv_order[k], norm);
        if (s_api->file_read_all(path, &s_scan_hdr, (uint32_t)sizeof(s_scan_hdr), &got) == 0 &&
            got == (uint32_t)sizeof(s_scan_hdr) &&
            s_scan_hdr.magic == S5L_MAGIC &&
            s_scan_hdr.version == S5L_VERSION &&
            (s_scan_hdr.flags & (S5L_FLAG_YCBCR17 | S5L_FLAG_YCBCR33)) != 0u) {
            S5LutEntry *e = &s_catalog[s_catalog_cnt++];
            str_copy(e->fname, norm, sizeof(e->fname));
            e->drv  = (uint8_t)drv_order[k];
            e->grid = (s_scan_hdr.flags & S5L_FLAG_YCBCR33) ? 33u : 17u;
            s_scan_hdr.title[23] = '\0';
            str_copy(e->title, s_scan_hdr.title[0] ? s_scan_hdr.title : norm, sizeof(e->title));
            e->base = 0u;
            return 1;
        }
    }
    return 0;
}

static void scan_manifest_file(const char *path, int prefer_drv) {
    uint32_t got = 0u;
    if (s_api->file_read_all(path, s_log_buf, (uint32_t)(sizeof(s_log_buf) - 1u), &got) != 0 || got == 0u)
        return;
    s_log_buf[got] = '\0';

    uint32_t i = 0u;
    while (i < got && s_catalog_cnt < MAX_SD_LUTS) {
        while (i < got && (s_log_buf[i] == ' ' || s_log_buf[i] == '\t' || s_log_buf[i] == '\r' || s_log_buf[i] == '\n'))
            ++i;
        if (i >= got) break;
        if (s_log_buf[i] == '#') {
            while (i < got && s_log_buf[i] != '\n') ++i;
            continue;
        }
        char tok[20];
        uint32_t t = 0u;
        while (i < got && s_log_buf[i] != '\r' && s_log_buf[i] != '\n' &&
               s_log_buf[i] != '#' && s_log_buf[i] != ' ' && s_log_buf[i] != '\t') {
            if (t + 1u < sizeof(tok)) tok[t++] = s_log_buf[i];
            ++i;
        }
        tok[t] = '\0';
        while (i < got && s_log_buf[i] != '\n') ++i;
        if (t >= 5u)
            (void)try_add_catalog_entry(tok, prefer_drv);
    }
}

/* ---- LUT 基准照片格调查找表（SD: A:\LUT\BASE.TXT / B:\LUT\BASE.TXT） ----
 * 每行 "<盘符>:<8.3文件名>=<1|2|3>"：1=标准  2=VLOG  3=709L。
 * 首次使用某个 LUT 时若表中没有记录，悬浮条会要求用户选择并写回该表。 */
#define BASE_TBL_CAP 3072u
static char s_base_txt[BASE_TBL_CAP] __attribute__((aligned(4)));

static const char *base_name(uint8_t v) {
    switch (v) {
    case 1u: return "标准";
    case 2u: return "VLOG";
    case 3u: return "新经典";
    case 4u: return "新经典"; /* 兼容旧版 BASE.TXT 里用 4 表示新经典的记录 */
    default: return "";
    }
}

/* 相机 photo_style 码 → 中文格调名（实机校准值） */
static const char *style_name(uint8_t ps) {
    switch (ps) {
    case 0x00u: return "标准";
    case 0x01u: return "生动";
    case 0x02u: return "自然";
    case 0x03u: return "单色";
    case 0x04u: return "L.单色";
    case 0x05u: return "风景";
    case 0x06u: return "肖像";
    case 0x0Au: return "VLOG";
    case 0x0Du: return "L.单色D";
    case 0x0Eu: return "平直";
    case 0x0Fu: return "电影DR2";
    case 0x10u: return "电影视频";
    case 0x1Cu: return "新经典";
    case 0x1Du: return "L.单色S";
    default: return "";
    }
}

/* 基准格调 → 相机 photo_style 码。0x09=标准 0x0A=VLog 0x0B=HLG（实机日志确认），
 * 「新经典」的码值待实机校准（0x0C 为暂定值）。 */
static uint8_t base_style_code(uint8_t b) {
    switch (b) {
    case 1u: return 0x00u; /* 标准（709 与标准同码值） */
    case 2u: return 0x0Au; /* VLOG */
    case 3u: return 0x1Cu; /* 新经典 */
    case 4u: return 0x1Cu; /* 兼容旧记录 */
    default: return 0xFFu; /* 0xFF=未知（不能用 0，标准格调的码值就是 0） */
    }
}

/* 当前相机格调是否与 LUT 的基准格调一致（未登记或码值未知时按一致处理） */
static int base_matches(uint8_t b) {
    uint8_t want = base_style_code(b);
    if (b == 0u || want == 0xFFu) return 1;
    return *(const volatile uint8_t *)(uintptr_t)ADDR_PHOTO_STYLE == want;
}

/* 按盘符+文件名查找已扫描到的目录项，返回下标（-1=不存在） */
static int base_find_entry(const char *fname, uint8_t drv) {
    for (uint32_t i = 0u; i < s_catalog_cnt; ++i)
        if (s_catalog[i].drv == drv && str_eq_ascii(s_catalog[i].fname, fname))
            return (int)i;
    return -1;
}

/* 读取 SD 上的基准格调表（A 盘优先，失败再试 B 盘） */
static void base_load_table(void) {
    uint32_t got = 0u;
    if (!s_api) return;
    if (s_api->file_read_all("A:\\LUT\\BASE.TXT", s_base_txt, BASE_TBL_CAP - 1u, &got) != 0 || got == 0u) {
        if (s_api->file_read_all("B:\\LUT\\BASE.TXT", s_base_txt, BASE_TBL_CAP - 1u, &got) != 0 || got == 0u)
            return;
    }
    s_base_txt[got] = '\0';
    uint32_t i = 0u;
    while (i < got) {
        while (i < got && (s_base_txt[i] == ' ' || s_base_txt[i] == '\t' ||
                           s_base_txt[i] == '\r' || s_base_txt[i] == '\n')) ++i;
        if (i >= got) break;
        if (s_base_txt[i] == '#') {
            while (i < got && s_base_txt[i] != '\n') ++i;
            continue;
        }
        uint8_t drv = (s_base_txt[i] == 'B' || s_base_txt[i] == 'b') ? 1u : 0u;
        if ((s_base_txt[i] == 'A' || s_base_txt[i] == 'a' ||
             s_base_txt[i] == 'B' || s_base_txt[i] == 'b') && i + 1u < got && s_base_txt[i + 1u] == ':')
            i += 2u;
        char name[13];
        uint32_t n = 0u;
        while (i < got && s_base_txt[i] != '=' && s_base_txt[i] != '\r' &&
               s_base_txt[i] != '\n' && n + 1u < sizeof(name))
            name[n++] = s_base_txt[i++];
        name[n] = '\0';
        uint8_t val = 0u;
        if (i < got && s_base_txt[i] == '=') {
            ++i;
            if (i < got && s_base_txt[i] >= '1' && s_base_txt[i] <= '4') {
                val = (uint8_t)(s_base_txt[i] - '0');
                if (val == 4u) val = 3u; /* 旧版 4=新经典 → 新版 3 */
            }
        }
        while (i < got && s_base_txt[i] != '\n') ++i;
        int idx = base_find_entry(name, drv);
        if (idx >= 0)
            s_catalog[idx].base = val;
    }
}

/* 把当前目录中已设置基准格调的 LUT 全部写回 SD（A 盘，失败写 B 盘） */
static void base_save_table(void) {
    if (!s_api) return;
    uint32_t pos = 0u;
    s_base_txt[0] = '\0';
    for (uint32_t i = 0u; i < s_catalog_cnt && pos + 32u < BASE_TBL_CAP; ++i) {
        const S5LutEntry *e = &s_catalog[i];
        if (e->base == 0u || e->base > 4u) continue;
        str_append(s_base_txt, &pos, BASE_TBL_CAP, (e->drv == 0u) ? "A:" : "B:");
        str_append(s_base_txt, &pos, BASE_TBL_CAP, e->fname);
        str_append(s_base_txt, &pos, BASE_TBL_CAP, "=");
        char v[2]; v[0] = (char)('0' + e->base); v[1] = '\0';
        str_append(s_base_txt, &pos, BASE_TBL_CAP, v);
        str_append(s_base_txt, &pos, BASE_TBL_CAP, "\r\n");
    }
    if (s_api->file_write_all("A:\\LUT\\BASE.TXT", s_base_txt, pos) != 0)
        (void)s_api->file_write_all("B:\\LUT\\BASE.TXT", s_base_txt, pos);
}

static void scan_sd_luts(void) {
    s_catalog_cnt = 0u;
    if (!s_api) return;

    /* 1. Manifest files (up to 256 arbitrary 8.3 *.S5L filenames!) */
    scan_manifest_file("A:\\LUT\\S5L.TXT", 0);
    scan_manifest_file("B:\\LUT\\S5L.TXT", 1);
    scan_manifest_file("A:\\LUT\\LIST.TXT", 0);
    scan_manifest_file("B:\\LUT\\LIST.TXT", 1);

    /* 2. Zero-config numbered auto-scan: 001.S5L .. 100.S5L
     *    Fast early-stop on empty cards (2 misses if catalog still empty, 3 misses once found)
     *    to avoid 20+ slow empty-slot B:\ fs_open probes during boot! */
    uint32_t consec_miss = 0u;
    for (uint32_t n = 1u; n <= AUTO_SCAN_MAX && s_catalog_cnt < MAX_SD_LUTS; ++n) {
        char num[12];
        num[0] = (char)('0' + (n / 100u));
        num[1] = (char)('0' + ((n / 10u) % 10u));
        num[2] = (char)('0' + (n % 10u));
        num[3] = '.'; num[4] = 'S'; num[5] = '5'; num[6] = 'L'; num[7] = '\0';
        if (try_add_catalog_entry(num, 0)) {
            consec_miss = 0u;
        } else {
            uint32_t lim = (s_catalog_cnt == 0u) ? AUTO_SCAN_EMPTY_LIMIT : AUTO_SCAN_MISS_LIMIT;
            if (++consec_miss >= lim)
                break;
        }
    }

    /* 3. 读取基准格调查找表（BASE.TXT），把每个 LUT 的基准格调回填到目录项 */
    base_load_table();
}

static int load_catalog_s5l(uint32_t idx_0based) {
    if (idx_0based >= s_catalog_cnt || !s_api) {
        s_sd_err = 1u;
        return 0;
    }
    const S5LutEntry *e = &s_catalog[idx_0based];
    char path[24];
    uint32_t got = 0u;
    build_lut_path(path, e->drv, e->fname);

    if (s_api->file_read_all(path, &s_lut_buf, (uint32_t)sizeof(s_lut_buf), &got) != 0 || got == 0u) {
        s_sd_err = 1u;
        return 0;
    }
    uint8_t grid = 0u;
    if (s_lut_buf.hdr.magic == S5L_MAGIC && s_lut_buf.hdr.version == S5L_VERSION) {
        if ((s_lut_buf.hdr.flags & S5L_FLAG_YCBCR33) != 0u && got == S5L33_TOTAL_SIZE)
            grid = 33u;
        else if ((s_lut_buf.hdr.flags & S5L_FLAG_YCBCR17) != 0u && got == S5L17_TOTAL_SIZE)
            grid = 17u;
    }
    if (grid == 0u) {
        s_sd_err = 2u;
        return 0;
    }

    const uint8_t *body = ((const uint8_t *)&s_lut_buf) + S5L_HEADER_SIZE;
    uint32_t crc = calc_crc32(body, got - S5L_HEADER_SIZE);
    if (crc != s_lut_buf.hdr.crc32) {
        s_sd_err = 3u;
        return 0;
    }

    s_sd_err = 0u;
    s_loaded_drv = e->drv;
    s_lut_grid = grid;
    s_lut_ready = 1u;
    s_beef_ready = ((s_lut_buf.hdr.flags & S5L_FLAG_BEEF9) != 0u &&
                    s_lut_buf.beef9[0] == 0xBEEFu && s_lut_buf.beef9[1] == 1u) ? 1u : 0u;
    s_lut_buf.hdr.title[23] = '\0';
    str_copy(s_active_title, s_lut_buf.hdr.title[0] ? s_lut_buf.hdr.title : e->fname, sizeof(s_active_title));
    return 1;
}

static void apply_current_mode(void) {
    s_cfg_gen++; /* LUT 表变了：作废所有旧的趟次指纹 */
    s_sd_err = 0u;
    s_beef_ready = 0u;

    if (s_catalog_cnt == 0u) {
        s_mode = MODE_OFF;
        s_lut_ready = 0u;
        str_copy(s_active_title, "无可用S5L", sizeof(s_active_title));
        sync_liveview_isp();
        return;
    }

    if (s_mode == MODE_OFF) {
        s_lut_ready = 0u;
        str_copy(s_active_title, "关闭", sizeof(s_active_title));
        sync_liveview_isp();
        return;
    }

    if (s_mode > (int32_t)s_catalog_cnt)
        s_mode = (int32_t)s_catalog_cnt;
    if (s_mode < 1)
        s_mode = 1;

    if (load_catalog_s5l((uint32_t)(s_mode - 1))) {
        rebuild_active_lut();
    } else {
        s_lut_ready = 0u;
        str_copy(s_active_title, "SD加载失败", sizeof(s_active_title));
    }
    sync_liveview_isp();
}

/* ============================================================================
 * High-Precision 17^3 Direct-YCbCr Tetrahedral + 2x2 Bayer Dithering Kernel
 *
 * Grid nodes k in 0..16 sit at min(k*16, 255).
 * Weight mapping w = (v & 15) + (v >= 248) produces bit-exact identity for ALL
 * 256 byte values 0..255, with neutral chroma 128 landing on node 8 (w = 0).
 * SWAR 2-lane (Y + Cr) max sum = 255*16 + 14 = 4094 < 65535 (zero overflow!).
 * ============================================================================ */

static inline void process_pair_ycbcr17(
    const uint32_t *p_uv,
    uint32_t y0, uint32_t y1,
    uint32_t cb_w, uint32_t cr_w, int cb_ge_cr,
    uint32_t d0, uint32_t d1,
    unsigned char *yp, int8_t *cp)
{
    const uint32_t scb = 17u, scr = 289u, s_diag = 307u;

    /* Pixel 0 (even): SWAR 2-lane (Y + Cr together) + Cb */
    const uint32_t *p0 = p_uv + (y0 >> 4);
    uint32_t yw0 = (y0 & 15u) + (y0 >= 248u ? 1u : 0u);
    uint32_t v0 = p0[0], v3 = p0[s_diag], v1, v2;
    uint32_t w1, w2, w3;

    if (cb_ge_cr) {
        if (yw0 >= cb_w)      { v1 = p0[1];   v2 = p0[scb + 1u]; w1 = yw0;  w2 = cb_w; w3 = cr_w; }
        else if (yw0 >= cr_w) { v1 = p0[scb]; v2 = p0[scb + 1u]; w1 = cb_w; w2 = yw0;  w3 = cr_w; }
        else                  { v1 = p0[scb]; v2 = p0[scr + scb]; w1 = cb_w; w2 = cr_w; w3 = yw0; }
    } else {
        if (yw0 >= cr_w)      { v1 = p0[1];   v2 = p0[scr + 1u]; w1 = yw0;  w2 = cr_w; w3 = cb_w; }
        else if (yw0 >= cb_w) { v1 = p0[scr]; v2 = p0[scr + 1u]; w1 = cr_w; w2 = yw0;  w3 = cb_w; }
        else                  { v1 = p0[scr]; v2 = p0[scr + scb]; w1 = cr_w; w2 = cb_w; w3 = yw0; }
    }

    uint32_t k0 = 16u - w1;
    uint32_t k1 = w1 - w2;
    uint32_t k2 = w2 - w3;
    uint32_t k3 = w3;

    uint32_t d0_swar = d0 | (d0 << 16);
    uint32_t ycr = (v0 & 0x00FF00FFu) * k0 + (v1 & 0x00FF00FFu) * k1 +
                   (v2 & 0x00FF00FFu) * k2 + (v3 & 0x00FF00FFu) * k3 + d0_swar;
    uint32_t cbv = ((v0 >> 8) & 0xFFu) * k0 + ((v1 >> 8) & 0xFFu) * k1 +
                   ((v2 >> 8) & 0xFFu) * k2 + ((v3 >> 8) & 0xFFu) * k3 + d0;

    yp[0] = (uint8_t)(ycr >> 4);
    cp[0] = (int8_t)((int32_t)(cbv >> 4) - 128);
    cp[1] = (int8_t)((int32_t)(ycr >> 20) - 128);

    /* Pixel 1 (odd): ONLY Y1' needed for 4:2:2 NV16 (unsigned convex blend, 0..255 exact) */
    const uint8_t *p1b = (const uint8_t *)(p_uv + (y1 >> 4));
    uint32_t yw1 = (y1 & 15u) + (y1 >= 248u ? 1u : 0u);
    uint32_t q0 = p1b[0], q3 = p1b[s_diag << 2], q1, q2;
    uint32_t u1, u2, u3;

    if (cb_ge_cr) {
        if (yw1 >= cb_w)      { q1 = p1b[4];        q2 = p1b[(scb + 1u) << 2]; u1 = yw1;  u2 = cb_w; u3 = cr_w; }
        else if (yw1 >= cr_w) { q1 = p1b[scb << 2]; q2 = p1b[(scb + 1u) << 2]; u1 = cb_w; u2 = yw1;  u3 = cr_w; }
        else                  { q1 = p1b[scb << 2]; q2 = p1b[(scr + scb) << 2]; u1 = cb_w; u2 = cr_w; u3 = yw1; }
    } else {
        if (yw1 >= cr_w)      { q1 = p1b[4];        q2 = p1b[(scr + 1u) << 2]; u1 = yw1;  u2 = cr_w; u3 = cb_w; }
        else if (yw1 >= cb_w) { q1 = p1b[scr << 2]; q2 = p1b[(scr + 1u) << 2]; u1 = cr_w; u2 = yw1;  u3 = cb_w; }
        else                  { q1 = p1b[scr << 2]; q2 = p1b[(scr + scb) << 2]; u1 = cr_w; u2 = cb_w; u3 = yw1; }
    }

    uint32_t j0 = 16u - u1;
    uint32_t j1 = u1 - u2;
    uint32_t j2 = u2 - u3;
    uint32_t j3 = u3;
    yp[1] = (uint8_t)((q0 * j0 + q1 * j1 + q2 * j2 + q3 * j3 + d1) >> 4);
}

/* High-Precision 33^3 Direct-YCbCr Tetrahedral Scalar Pair Kernel (NV16 tail + NV12).
 * Grid nodes k in 0..32 sit at min(k*8, 255); neutral 128 lands exactly on node 16!
 * Weight mapping w = (v & 7) + (v >= 252) produces 100% bit-exact identity across 0..255. */
static inline void process_pair_ycbcr33(
    const uint32_t *p_uv,
    uint32_t y0, uint32_t y1,
    uint32_t cb_w, uint32_t cr_w, int cb_ge_cr,
    uint32_t d0, uint32_t d1,
    unsigned char *yp, int8_t *cp)
{
    const uint32_t scb = 33u, scr = 1089u, s_diag = 1123u;

    const uint32_t *p0 = p_uv + (y0 >> 3);
    uint32_t yw0 = (y0 & 7u) + (y0 >= 252u ? 1u : 0u);
    uint32_t v0 = p0[0], v3 = p0[s_diag], v1, v2;
    uint32_t w1, w2, w3;

    if (cb_ge_cr) {
        if (yw0 >= cb_w)      { v1 = p0[1];   v2 = p0[scb + 1u]; w1 = yw0;  w2 = cb_w; w3 = cr_w; }
        else if (yw0 >= cr_w) { v1 = p0[scb]; v2 = p0[scb + 1u]; w1 = cb_w; w2 = yw0;  w3 = cr_w; }
        else                  { v1 = p0[scb]; v2 = p0[scr + scb]; w1 = cb_w; w2 = cr_w; w3 = yw0; }
    } else {
        if (yw0 >= cr_w)      { v1 = p0[1];   v2 = p0[scr + 1u]; w1 = yw0;  w2 = cr_w; w3 = cb_w; }
        else if (yw0 >= cb_w) { v1 = p0[scr]; v2 = p0[scr + 1u]; w1 = cr_w; w2 = yw0;  w3 = cb_w; }
        else                  { v1 = p0[scr]; v2 = p0[scr + scb]; w1 = cr_w; w2 = cb_w; w3 = yw0; }
    }

    uint32_t k0 = 8u - w1;
    uint32_t k1 = w1 - w2;
    uint32_t k2 = w2 - w3;
    uint32_t k3 = w3;

    uint32_t d0_swar = d0 | (d0 << 16);
    uint32_t ycr = (v0 & 0x00FF00FFu) * k0 + (v1 & 0x00FF00FFu) * k1 +
                   (v2 & 0x00FF00FFu) * k2 + (v3 & 0x00FF00FFu) * k3 + d0_swar;
    uint32_t cbv = ((v0 >> 8) & 0xFFu) * k0 + ((v1 >> 8) & 0xFFu) * k1 +
                   ((v2 >> 8) & 0xFFu) * k2 + ((v3 >> 8) & 0xFFu) * k3 + d0;

    yp[0] = (uint8_t)(ycr >> 3);
    cp[0] = (int8_t)((int32_t)(cbv >> 3) - 128);
    cp[1] = (int8_t)((int32_t)(ycr >> 19) - 128);

    const uint8_t *p1b = (const uint8_t *)(p_uv + (y1 >> 3));
    uint32_t yw1 = (y1 & 7u) + (y1 >= 252u ? 1u : 0u);
    uint32_t q0 = p1b[0], q3 = p1b[s_diag << 2], q1, q2;
    uint32_t u1, u2, u3;

    if (cb_ge_cr) {
        if (yw1 >= cb_w)      { q1 = p1b[4];        q2 = p1b[(scb + 1u) << 2]; u1 = yw1;  u2 = cb_w; u3 = cr_w; }
        else if (yw1 >= cr_w) { q1 = p1b[scb << 2]; q2 = p1b[(scb + 1u) << 2]; u1 = cb_w; u2 = yw1;  u3 = cr_w; }
        else                  { q1 = p1b[scb << 2]; q2 = p1b[(scr + scb) << 2]; u1 = cb_w; u2 = cr_w; u3 = yw1; }
    } else {
        if (yw1 >= cr_w)      { q1 = p1b[4];        q2 = p1b[(scr + 1u) << 2]; u1 = yw1;  u2 = cr_w; u3 = cb_w; }
        else if (yw1 >= cb_w) { q1 = p1b[scr << 2]; q2 = p1b[(scr + 1u) << 2]; u1 = cr_w; u2 = yw1;  u3 = cb_w; }
        else                  { q1 = p1b[scr << 2]; q2 = p1b[(scr + scb) << 2]; u1 = cr_w; u2 = cb_w; u3 = yw1; }
    }

    uint32_t j0 = 8u - u1;
    uint32_t j1 = u1 - u2;
    uint32_t j2 = u2 - u3;
    uint32_t j3 = u3;
    yp[1] = (uint8_t)((q0 * j0 + q1 * j1 + q2 * j2 + q3 * j3 + d1) >> 3);
}

/* ============================================================================
 * CDU Hardware JPEG Encoder Hooks (03_program @ 0x068243C0 callers A & B)
 * Supports BOTH NV16 (4:2:2, fmt_48!=0) and NV12 (4:2:0, fmt_48==0),
 * BOTH Bank 0 cached VA (per-row L1-hot cache sync) and Bank 1 uncached VA,
 * and automatic Pass-2 rate-control deduplication (NEVER double-bakes!).
 * ============================================================================ */

/* Fast 4x-unrolled per-row L1/L2 D-Cache helpers (128 B/iter, avoids 16k dsb stalls) */
static inline void dcache_clean_inv_span(uint32_t addr, uint32_t span) {
    uint32_t p = addr & ~31u;
    uint32_t end = p + span;
    for (; p + 128u <= end; p += 128u) {
        uint32_t p1 = p + 32u, p2 = p + 64u, p3 = p + 96u;
        __asm__ volatile(
            "mcr p15, 0, %0, c7, c14, 1\n\t"
            "mcr p15, 0, %1, c7, c14, 1\n\t"
            "mcr p15, 0, %2, c7, c14, 1\n\t"
            "mcr p15, 0, %3, c7, c14, 1"
            :: "r"(p), "r"(p1), "r"(p2), "r"(p3) : "memory");
    }
    for (; p < end; p += 32u)
        __asm__ volatile("mcr p15, 0, %0, c7, c14, 1" :: "r"(p) : "memory");
}

static inline void dcache_clean_span(uint32_t addr, uint32_t span) {
    uint32_t p = addr & ~31u;
    uint32_t end = p + span;
    for (; p + 128u <= end; p += 128u) {
        uint32_t p1 = p + 32u, p2 = p + 64u, p3 = p + 96u;
        __asm__ volatile(
            "mcr p15, 0, %0, c7, c10, 1\n\t"
            "mcr p15, 0, %1, c7, c10, 1\n\t"
            "mcr p15, 0, %2, c7, c10, 1\n\t"
            "mcr p15, 0, %3, c7, c10, 1"
            :: "r"(p), "r"(p1), "r"(p2), "r"(p3) : "memory");
    }
    for (; p < end; p += 32u)
        __asm__ volatile("mcr p15, 0, %0, c7, c10, 1" :: "r"(p) : "memory");
}

/* Branchless 3-bit tetrahedron packed vertex offsets: low16 = off1, high16 = off2.
 * code = ((yw>=cbw)<<2) | ((cbw>=crw)<<1) | (yw>=crw) -> 100% bit-exact with scalar! */
static const uint32_t TET_OFF[8] = {
    (306u << 16) | 289u,
    (306u << 16) | 289u,
    (306u << 16) |  17u,
    ( 18u << 16) |  17u,
    (290u << 16) | 289u,
    (290u << 16) |   1u,
    ( 18u << 16) |   1u,
    ( 18u << 16) |   1u,
};

/* Helper: NEON 4-even-pixel gather directly into Q-regs via vld1q_lane_u32 (ZERO stack arrays!)
 * Returns packed 16 bytes: [Y0',Cb0',Cr0',0, Y1',Cb1',Cr1',0, Y2',Cb2',Cr2',0, Y3',Cb3',Cr3',0] */
__attribute__((optimize("O3"), always_inline))
static inline uint8x16_t neon_even4_interp(
    const uint32_t *lut4, const uint16_t *idx, const uint8_t *cd,
    uint8x8_t ek0, uint8x8_t ek1, uint8x8_t ek2, uint8x8_t ek3,
    uint8x8_t tbl_lo, uint8x8_t tbl_hi, uint16x8_t vd0)
{
    uint32x4_t v0 = vdupq_n_u32(0u), v1 = vdupq_n_u32(0u);
    uint32x4_t v2 = vdupq_n_u32(0u), v3 = vdupq_n_u32(0u);
    const uint32_t *p;
    uint32_t off;

    p = lut4 + idx[0]; off = TET_OFF[cd[0]];
    v0 = vld1q_lane_u32(p, v0, 0); v1 = vld1q_lane_u32(p + (off & 0xFFFFu), v1, 0);
    v2 = vld1q_lane_u32(p + (off >> 16), v2, 0); v3 = vld1q_lane_u32(p + 307u, v3, 0);

    p = lut4 + idx[1]; off = TET_OFF[cd[1]];
    v0 = vld1q_lane_u32(p, v0, 1); v1 = vld1q_lane_u32(p + (off & 0xFFFFu), v1, 1);
    v2 = vld1q_lane_u32(p + (off >> 16), v2, 1); v3 = vld1q_lane_u32(p + 307u, v3, 1);

    p = lut4 + idx[2]; off = TET_OFF[cd[2]];
    v0 = vld1q_lane_u32(p, v0, 2); v1 = vld1q_lane_u32(p + (off & 0xFFFFu), v1, 2);
    v2 = vld1q_lane_u32(p + (off >> 16), v2, 2); v3 = vld1q_lane_u32(p + 307u, v3, 2);

    p = lut4 + idx[3]; off = TET_OFF[cd[3]];
    v0 = vld1q_lane_u32(p, v0, 3); v1 = vld1q_lane_u32(p + (off & 0xFFFFu), v1, 3);
    v2 = vld1q_lane_u32(p + (off >> 16), v2, 3); v3 = vld1q_lane_u32(p + 307u, v3, 3);

    uint8x16_t b0 = vreinterpretq_u8_u32(v0), b1 = vreinterpretq_u8_u32(v1);
    uint8x16_t b2 = vreinterpretq_u8_u32(v2), b3 = vreinterpretq_u8_u32(v3);

    uint16x8_t sl = vmull_u8(vget_low_u8(b0), vtbl1_u8(ek0, tbl_lo));
    sl = vmlal_u8(sl, vget_low_u8(b1), vtbl1_u8(ek1, tbl_lo));
    sl = vmlal_u8(sl, vget_low_u8(b2), vtbl1_u8(ek2, tbl_lo));
    sl = vmlal_u8(sl, vget_low_u8(b3), vtbl1_u8(ek3, tbl_lo));

    uint16x8_t sh = vmull_u8(vget_high_u8(b0), vtbl1_u8(ek0, tbl_hi));
    sh = vmlal_u8(sh, vget_high_u8(b1), vtbl1_u8(ek1, tbl_hi));
    sh = vmlal_u8(sh, vget_high_u8(b2), vtbl1_u8(ek2, tbl_hi));
    sh = vmlal_u8(sh, vget_high_u8(b3), vtbl1_u8(ek3, tbl_hi));

    return vcombine_u8(vshrn_n_u16(vaddq_u16(sl, vd0), 4),
                       vshrn_n_u16(vaddq_u16(sh, vd0), 4));
}

typedef struct {
    uint64_t cyc_inv;
    uint64_t cyc_pix;
    uint64_t cyc_cln;
} Lut17StripProf;

__attribute__((optimize("O3"), hot, noinline))
static void apply_lut17_nv16_strip(uint32_t y_va, uint32_t c_va, uint32_t w,
                                   uint32_t r_start, uint32_t r_end,
                                   uint32_t ys, uint32_t cs,
                                   int y_cached, int c_cached, int use_dith,
                                   Lut17StripProf *prof) {
    const uint32_t *const lut4 = s_lut_buf.ycbcr;
    const uint8_t  *const luty = s_lut17_y;
    const uint32_t span = (w + 31u) & ~31u;

    static const uint8_t BCAST_01[8] = { 0, 0, 0, 0, 1, 1, 1, 1 };
    static const uint8_t BCAST_23[8] = { 2, 2, 2, 2, 3, 3, 3, 3 };
    const uint8x8_t tbl_01 = vld1_u8(BCAST_01);
    const uint8x8_t tbl_23 = vld1_u8(BCAST_23);

    for (uint32_t row = r_start; row < r_end; ++row) {
        uint32_t t0 = prof ? s5_prof_cyc() : 0u;
        uint32_t y_row_va = y_va + row * ys;
        uint32_t c_row_va = c_va + row * cs;
        if (y_cached) dcache_clean_inv_span(y_row_va, span);
        if (c_cached) dcache_clean_inv_span(c_row_va, span);
        if (y_cached || c_cached) __asm__ volatile("dsb sy" ::: "memory");
        uint32_t t1 = prof ? s5_prof_cyc() : 0u;

        uint8_t *y_row = (uint8_t *)(uintptr_t)y_row_va;
        int8_t  *c_row = (int8_t  *)(uintptr_t)c_row_va;
        uint32_t d0 = use_dith ? ((row & 1u) ? 14u : 2u) : 8u;
        uint32_t d1 = use_dith ? ((row & 1u) ?  6u : 10u) : 8u;
        const uint16x8_t vd0 = vdupq_n_u16((uint16_t)d0);
        const uint16x8_t vd1 = vdupq_n_u16((uint16_t)d1);

        uint32_t x = 0u;
        for (; x + 16u <= w; x += 16u) {
            __builtin_prefetch(y_row + x + 128u, 1, 0);
            __builtin_prefetch(c_row + x + 128u, 1, 0);

            /* 1. Hardware-deinterleave 16 Y + 16 CbCr bytes in 2 NEON ops */
            uint8x8x2_t vy = vld2_u8(y_row + x);
            uint8x8x2_t vc = vld2_u8((const uint8_t *)(c_row + x));
            uint8x8_t vcb  = veor_u8(vc.val[0], vdup_n_u8(0x80u));
            uint8x8_t vcr  = veor_u8(vc.val[1], vdup_n_u8(0x80u));

            /* 2. Exact 0..16 weights + base UV index in NEON (1-cycle vmov.i8 constants) */
            uint8x8_t cbw = vsub_u8(vand_u8(vcb, vdup_n_u8(15u)), vcge_u8(vcb, vdup_n_u8(248u)));
            uint8x8_t crw = vsub_u8(vand_u8(vcr, vdup_n_u8(15u)), vcge_u8(vcr, vdup_n_u8(248u)));
            uint8x8_t m_cb_cr = vand_u8(vcge_u8(cbw, crw), vdup_n_u8(2u));
            uint8x8_t cri = vshr_n_u8(vcr, 4);
            uint16x8_t uv_base = vmlal_u8(vmlal_u8(vshll_n_u8(cri, 8), cri, vdup_n_u8(33u)),
                                          vshr_n_u8(vcb, 4), vdup_n_u8(17u));

            /* 3. Phase A: 8 ODD pixels FIRST (direct vld1_lane_u8 from 4.8 KB luty -> zero spills!) */
            uint8x8_t out_y1;
            {
                uint8x8_t y1w = vsub_u8(vand_u8(vy.val[1], vdup_n_u8(15u)), vcge_u8(vy.val[1], vdup_n_u8(248u)));
                uint8x8_t cd1_v = vorr_u8(vorr_u8(vand_u8(vcge_u8(y1w, cbw), vdup_n_u8(4u)), m_cb_cr),
                                          vand_u8(vcge_u8(y1w, crw), vdup_n_u8(1u)));
                uint8x8_t o_mx = vmax_u8(y1w, cbw), o_mn = vmin_u8(y1w, cbw);
                uint8x8_t o_w1 = vmax_u8(o_mx, crw), o_t = vmin_u8(o_mx, crw);
                uint8x8_t o_w2 = vmax_u8(o_mn, o_t), o_w3 = vmin_u8(o_mn, o_t);

                uint16_t idx1[8];
                uint8_t  cd1[8];
                vst1q_u16(idx1, vaddw_u8(uv_base, vshr_n_u8(vy.val[1], 4)));
                vst1_u8(cd1, cd1_v);

                uint8x8_t q0 = vdup_n_u8(0u), q1 = vdup_n_u8(0u);
                uint8x8_t q2 = vdup_n_u8(0u), q3 = vdup_n_u8(0u);
                const uint8_t *po;
                uint32_t off;
                #define GATHER_ODD(L) \
                    po = luty + idx1[L]; off = TET_OFF[cd1[L]]; \
                    q0 = vld1_lane_u8(po, q0, L); q1 = vld1_lane_u8(po + (off & 0xFFFFu), q1, L); \
                    q2 = vld1_lane_u8(po + (off >> 16), q2, L); q3 = vld1_lane_u8(po + 307u, q3, L)
                GATHER_ODD(0); GATHER_ODD(1); GATHER_ODD(2); GATHER_ODD(3);
                GATHER_ODD(4); GATHER_ODD(5); GATHER_ODD(6); GATHER_ODD(7);
                #undef GATHER_ODD

                uint16x8_t acc_o = vmull_u8(q0, vsub_u8(vdup_n_u8(16u), o_w1));
                acc_o = vmlal_u8(acc_o, q1, vsub_u8(o_w1, o_w2));
                acc_o = vmlal_u8(acc_o, q2, vsub_u8(o_w2, o_w3));
                acc_o = vmlal_u8(acc_o, q3, o_w3);
                out_y1 = vshrn_n_u16(vaddq_u16(acc_o, vd1), 4);
            }

            /* 4. Phase B: 8 EVEN pixels (4 at a time via vld1q_lane_u32 -> zero stack arrays!) */
            uint8x8_t y0w = vsub_u8(vand_u8(vy.val[0], vdup_n_u8(15u)), vcge_u8(vy.val[0], vdup_n_u8(248u)));
            uint8x8_t cd0_v = vorr_u8(vorr_u8(vand_u8(vcge_u8(y0w, cbw), vdup_n_u8(4u)), m_cb_cr),
                                      vand_u8(vcge_u8(y0w, crw), vdup_n_u8(1u)));
            uint8x8_t e_mx = vmax_u8(y0w, cbw), e_mn = vmin_u8(y0w, cbw);
            uint8x8_t e_w1 = vmax_u8(e_mx, crw), e_t = vmin_u8(e_mx, crw);
            uint8x8_t e_w2 = vmax_u8(e_mn, e_t), e_w3 = vmin_u8(e_mn, e_t);
            uint8x8_t ek0  = vsub_u8(vdup_n_u8(16u), e_w1);
            uint8x8_t ek1  = vsub_u8(e_w1, e_w2);
            uint8x8_t ek2  = vsub_u8(e_w2, e_w3);
            uint8x8_t ek3  = e_w3;

            uint16_t idx0[8];
            uint8_t  cd0[8];
            vst1q_u16(idx0, vaddw_u8(uv_base, vshr_n_u8(vy.val[0], 4)));
            vst1_u8(cd0, cd0_v);

            uint8x16_t lo4 = neon_even4_interp(lut4, idx0, cd0, ek0, ek1, ek2, ek3, tbl_01, tbl_23, vd0);
            uint8x16_t hi4 = neon_even4_interp(lut4, idx0 + 4, cd0 + 4,
                                               vext_u8(ek0, ek0, 4), vext_u8(ek1, ek1, 4),
                                               vext_u8(ek2, ek2, 4), vext_u8(ek3, ek3, 4),
                                               tbl_01, tbl_23, vd0);

            /* 5. Extract 8 Y0 / 8 Cb / 8 Cr in 3 single-cycle vuzp ops (zero vtbl4 tables!) */
            uint8x16x2_t u0 = vuzpq_u8(lo4, hi4);  /* val[0]=Y0,Cr0..Y7,Cr7; val[1]=Cb0,0..Cb7,0 */
            uint8x8x2_t ycr = vuzp_u8(vget_low_u8(u0.val[0]), vget_high_u8(u0.val[0]));
            uint8x8x2_t cbz = vuzp_u8(vget_low_u8(u0.val[1]), vget_high_u8(u0.val[1]));

            uint8x8x2_t y_out = {{ ycr.val[0], out_y1 }};
            uint8x8x2_t c_out = {{ veor_u8(cbz.val[0], vdup_n_u8(0x80u)),
                                   veor_u8(ycr.val[1], vdup_n_u8(0x80u)) }};
            vst2_u8(y_row + x, y_out);
            vst2_u8((uint8_t *)(c_row + x), c_out);
        }

        /* Scalar tail for widths not divisible by 16 (e.g. 1620 = 101*16 + 4) */
        for (; x < w; x += 2u) {
            uint32_t cb_u = (uint32_t)((int32_t)c_row[x] + 128);
            uint32_t cr_u = (uint32_t)((int32_t)c_row[x + 1u] + 128);
            const uint32_t *p_uv = lut4 + (cr_u >> 4) * 289u + (cb_u >> 4) * 17u;
            uint32_t cb_w = (cb_u & 15u) + (cb_u >= 248u ? 1u : 0u);
            uint32_t cr_w = (cr_u & 15u) + (cr_u >= 248u ? 1u : 0u);
            process_pair_ycbcr17(p_uv, y_row[x], y_row[x + 1u], cb_w, cr_w,
                                 cb_w >= cr_w, d0, d1, y_row + x, c_row + x);
        }

        uint32_t t2 = prof ? s5_prof_cyc() : 0u;
        if (y_cached) dcache_clean_span(y_row_va, span);
        if (c_cached) dcache_clean_span(c_row_va, span);
        if (prof) {
            uint32_t t3 = s5_prof_cyc();
            prof->cyc_inv += (uint64_t)(uint32_t)(t1 - t0);
            prof->cyc_pix += (uint64_t)(uint32_t)(t2 - t1);
            prof->cyc_cln += (uint64_t)(uint32_t)(t3 - t2);
        }
    }
}

/* Branchless 3-bit tetrahedron vertex offsets for 33^3 (dY=1, dCb=33, dCr=1089, dDiag=1123) */
static const uint32_t TET_OFF33[8] = {
    (1122u << 16) | 1089u,
    (1122u << 16) | 1089u,
    (1122u << 16) |   33u,
    (  34u << 16) |   33u,
    (1090u << 16) | 1089u,
    (1090u << 16) |    1u,
    (  34u << 16) |    1u,
    (  34u << 16) |    1u,
};

__attribute__((optimize("O3"), always_inline))
static inline uint8x16_t neon_even4_interp33(
    const uint32_t *lut4, const uint16_t *idx, const uint8_t *cd,
    uint8x8_t ek0, uint8x8_t ek1, uint8x8_t ek2, uint8x8_t ek3,
    uint8x8_t tbl_lo, uint8x8_t tbl_hi, uint16x8_t vd0)
{
    uint32x4_t v0 = vdupq_n_u32(0u), v1 = vdupq_n_u32(0u);
    uint32x4_t v2 = vdupq_n_u32(0u), v3 = vdupq_n_u32(0u);
    const uint32_t *p;
    uint32_t off;

    p = lut4 + idx[0]; off = TET_OFF33[cd[0]];
    v0 = vld1q_lane_u32(p, v0, 0); v1 = vld1q_lane_u32(p + (off & 0xFFFFu), v1, 0);
    v2 = vld1q_lane_u32(p + (off >> 16), v2, 0); v3 = vld1q_lane_u32(p + 1123u, v3, 0);

    p = lut4 + idx[1]; off = TET_OFF33[cd[1]];
    v0 = vld1q_lane_u32(p, v0, 1); v1 = vld1q_lane_u32(p + (off & 0xFFFFu), v1, 1);
    v2 = vld1q_lane_u32(p + (off >> 16), v2, 1); v3 = vld1q_lane_u32(p + 1123u, v3, 1);

    p = lut4 + idx[2]; off = TET_OFF33[cd[2]];
    v0 = vld1q_lane_u32(p, v0, 2); v1 = vld1q_lane_u32(p + (off & 0xFFFFu), v1, 2);
    v2 = vld1q_lane_u32(p + (off >> 16), v2, 2); v3 = vld1q_lane_u32(p + 1123u, v3, 2);

    p = lut4 + idx[3]; off = TET_OFF33[cd[3]];
    v0 = vld1q_lane_u32(p, v0, 3); v1 = vld1q_lane_u32(p + (off & 0xFFFFu), v1, 3);
    v2 = vld1q_lane_u32(p + (off >> 16), v2, 3); v3 = vld1q_lane_u32(p + 1123u, v3, 3);

    uint8x16_t b0 = vreinterpretq_u8_u32(v0), b1 = vreinterpretq_u8_u32(v1);
    uint8x16_t b2 = vreinterpretq_u8_u32(v2), b3 = vreinterpretq_u8_u32(v3);

    uint16x8_t sl = vmull_u8(vget_low_u8(b0), vtbl1_u8(ek0, tbl_lo));
    sl = vmlal_u8(sl, vget_low_u8(b1), vtbl1_u8(ek1, tbl_lo));
    sl = vmlal_u8(sl, vget_low_u8(b2), vtbl1_u8(ek2, tbl_lo));
    sl = vmlal_u8(sl, vget_low_u8(b3), vtbl1_u8(ek3, tbl_lo));

    uint16x8_t sh = vmull_u8(vget_high_u8(b0), vtbl1_u8(ek0, tbl_hi));
    sh = vmlal_u8(sh, vget_high_u8(b1), vtbl1_u8(ek1, tbl_hi));
    sh = vmlal_u8(sh, vget_high_u8(b2), vtbl1_u8(ek2, tbl_hi));
    sh = vmlal_u8(sh, vget_high_u8(b3), vtbl1_u8(ek3, tbl_hi));

    return vcombine_u8(vshrn_n_u16(vaddq_u16(sl, vd0), 3),
                       vshrn_n_u16(vaddq_u16(sh, vd0), 3));
}

/* True 33^3 NEON 16-pixel NV16 strip kernel:
 * Runs EVEN pixels FIRST so their (cb_i, cr_i) lines warm L1 D-Cache, then ODD pixels read
 * byte-0 (Y') directly from s_lut_buf.ycbcr (zero 35 KB duplicate luty table!). */
__attribute__((optimize("O3"), hot, noinline))
static void apply_lut33_nv16_strip(uint32_t y_va, uint32_t c_va, uint32_t w,
                                   uint32_t r_start, uint32_t r_end,
                                   uint32_t ys, uint32_t cs,
                                   int y_cached, int c_cached, int use_dith,
                                   Lut17StripProf *prof) {
    const uint32_t *const lut4 = s_lut_buf.ycbcr;
    const uint32_t span = (w + 31u) & ~31u;

    static const uint8_t BCAST_01[8] = { 0, 0, 0, 0, 1, 1, 1, 1 };
    static const uint8_t BCAST_23[8] = { 2, 2, 2, 2, 3, 3, 3, 3 };
    const uint8x8_t tbl_01 = vld1_u8(BCAST_01);
    const uint8x8_t tbl_23 = vld1_u8(BCAST_23);

    for (uint32_t row = r_start; row < r_end; ++row) {
        uint32_t t0 = prof ? s5_prof_cyc() : 0u;
        uint32_t y_row_va = y_va + row * ys;
        uint32_t c_row_va = c_va + row * cs;
        if (y_cached) dcache_clean_inv_span(y_row_va, span);
        if (c_cached) dcache_clean_inv_span(c_row_va, span);
        if (y_cached || c_cached) __asm__ volatile("dsb sy" ::: "memory");
        uint32_t t1 = prof ? s5_prof_cyc() : 0u;

        uint8_t *y_row = (uint8_t *)(uintptr_t)y_row_va;
        int8_t  *c_row = (int8_t  *)(uintptr_t)c_row_va;
        uint32_t d0 = use_dith ? ((row & 1u) ? 7u : 1u) : 4u;
        uint32_t d1 = use_dith ? ((row & 1u) ? 3u : 5u) : 4u;
        const uint16x8_t vd0 = vdupq_n_u16((uint16_t)d0);
        const uint16x8_t vd1 = vdupq_n_u16((uint16_t)d1);

        uint32_t x = 0u;
        for (; x + 16u <= w; x += 16u) {
            __builtin_prefetch(y_row + x + 128u, 1, 0);
            __builtin_prefetch(c_row + x + 128u, 1, 0);

            uint8x8x2_t vy = vld2_u8(y_row + x);
            uint8x8x2_t vc = vld2_u8((const uint8_t *)(c_row + x));
            uint8x8_t vcb  = veor_u8(vc.val[0], vdup_n_u8(0x80u));
            uint8x8_t vcr  = veor_u8(vc.val[1], vdup_n_u8(0x80u));

            /* Exact 0..8 weights + 33^3 base UV index (cri*1089 + cbi*33 <= 34782, fits u16!) */
            uint8x8_t cbw = vsub_u8(vand_u8(vcb, vdup_n_u8(7u)), vcge_u8(vcb, vdup_n_u8(252u)));
            uint8x8_t crw = vsub_u8(vand_u8(vcr, vdup_n_u8(7u)), vcge_u8(vcr, vdup_n_u8(252u)));
            uint8x8_t m_cb_cr = vand_u8(vcge_u8(cbw, crw), vdup_n_u8(2u));
            uint8x8_t cri = vshr_n_u8(vcr, 3);
            uint8x8_t cbi = vshr_n_u8(vcb, 3);
            uint16x8_t uv_base = vmlal_u8(vmlal_u8(vshlq_n_u16(vmovl_u8(cri), 10),
                                                   cri, vdup_n_u8(65u)),
                                          cbi, vdup_n_u8(33u));

            /* Phase A: 8 EVEN pixels FIRST (warms L1 lines for adjacent odd pixels!) */
            uint8x8_t y0w = vsub_u8(vand_u8(vy.val[0], vdup_n_u8(7u)), vcge_u8(vy.val[0], vdup_n_u8(252u)));
            uint8x8_t cd0_v = vorr_u8(vorr_u8(vand_u8(vcge_u8(y0w, cbw), vdup_n_u8(4u)), m_cb_cr),
                                      vand_u8(vcge_u8(y0w, crw), vdup_n_u8(1u)));
            uint8x8_t e_mx = vmax_u8(y0w, cbw), e_mn = vmin_u8(y0w, cbw);
            uint8x8_t e_w1 = vmax_u8(e_mx, crw), e_t = vmin_u8(e_mx, crw);
            uint8x8_t e_w2 = vmax_u8(e_mn, e_t), e_w3 = vmin_u8(e_mn, e_t);
            uint8x8_t ek0  = vsub_u8(vdup_n_u8(8u), e_w1);
            uint8x8_t ek1  = vsub_u8(e_w1, e_w2);
            uint8x8_t ek2  = vsub_u8(e_w2, e_w3);
            uint8x8_t ek3  = e_w3;

            uint16_t idx0[8];
            uint8_t  cd0[8];
            vst1q_u16(idx0, vaddw_u8(uv_base, vshr_n_u8(vy.val[0], 3)));
            vst1_u8(cd0, cd0_v);

            uint8x16_t lo4 = neon_even4_interp33(lut4, idx0, cd0, ek0, ek1, ek2, ek3, tbl_01, tbl_23, vd0);
            uint8x16_t hi4 = neon_even4_interp33(lut4, idx0 + 4, cd0 + 4,
                                                 vext_u8(ek0, ek0, 4), vext_u8(ek1, ek1, 4),
                                                 vext_u8(ek2, ek2, 4), vext_u8(ek3, ek3, 4),
                                                 tbl_01, tbl_23, vd0);

            /* Phase B: 8 ODD pixels directly reading byte-0 (Y') of L1-warmed lut4! */
            uint8x8_t out_y1;
            {
                uint8x8_t y1w = vsub_u8(vand_u8(vy.val[1], vdup_n_u8(7u)), vcge_u8(vy.val[1], vdup_n_u8(252u)));
                uint8x8_t cd1_v = vorr_u8(vorr_u8(vand_u8(vcge_u8(y1w, cbw), vdup_n_u8(4u)), m_cb_cr),
                                          vand_u8(vcge_u8(y1w, crw), vdup_n_u8(1u)));
                uint8x8_t o_mx = vmax_u8(y1w, cbw), o_mn = vmin_u8(y1w, cbw);
                uint8x8_t o_w1 = vmax_u8(o_mx, crw), o_t = vmin_u8(o_mx, crw);
                uint8x8_t o_w2 = vmax_u8(o_mn, o_t), o_w3 = vmin_u8(o_mn, o_t);

                uint16_t idx1[8];
                uint8_t  cd1[8];
                vst1q_u16(idx1, vaddw_u8(uv_base, vshr_n_u8(vy.val[1], 3)));
                vst1_u8(cd1, cd1_v);

                uint8x8_t q0 = vdup_n_u8(0u), q1 = vdup_n_u8(0u);
                uint8x8_t q2 = vdup_n_u8(0u), q3 = vdup_n_u8(0u);
                const uint32_t *po;
                uint32_t off;
                #define GATHER_ODD33(L) \
                    po = lut4 + idx1[L]; off = TET_OFF33[cd1[L]]; \
                    q0 = vld1_lane_u8((const uint8_t *)po, q0, L); \
                    q1 = vld1_lane_u8((const uint8_t *)(po + (off & 0xFFFFu)), q1, L); \
                    q2 = vld1_lane_u8((const uint8_t *)(po + (off >> 16)), q2, L); \
                    q3 = vld1_lane_u8((const uint8_t *)(po + 1123u), q3, L)
                GATHER_ODD33(0); GATHER_ODD33(1); GATHER_ODD33(2); GATHER_ODD33(3);
                GATHER_ODD33(4); GATHER_ODD33(5); GATHER_ODD33(6); GATHER_ODD33(7);
                #undef GATHER_ODD33

                uint16x8_t acc_o = vmull_u8(q0, vsub_u8(vdup_n_u8(8u), o_w1));
                acc_o = vmlal_u8(acc_o, q1, vsub_u8(o_w1, o_w2));
                acc_o = vmlal_u8(acc_o, q2, vsub_u8(o_w2, o_w3));
                acc_o = vmlal_u8(acc_o, q3, o_w3);
                out_y1 = vshrn_n_u16(vaddq_u16(acc_o, vd1), 3);
            }

            uint8x16x2_t u0 = vuzpq_u8(lo4, hi4);
            uint8x8x2_t ycr = vuzp_u8(vget_low_u8(u0.val[0]), vget_high_u8(u0.val[0]));
            uint8x8x2_t cbz = vuzp_u8(vget_low_u8(u0.val[1]), vget_high_u8(u0.val[1]));

            uint8x8x2_t y_out = {{ ycr.val[0], out_y1 }};
            uint8x8x2_t c_out = {{ veor_u8(cbz.val[0], vdup_n_u8(0x80u)),
                                   veor_u8(ycr.val[1], vdup_n_u8(0x80u)) }};
            vst2_u8(y_row + x, y_out);
            vst2_u8((uint8_t *)(c_row + x), c_out);
        }

        /* Scalar tail for widths not divisible by 16 (e.g. 1620 = 101*16 + 4) */
        for (; x < w; x += 2u) {
            uint32_t cb_u = (uint32_t)((int32_t)c_row[x] + 128);
            uint32_t cr_u = (uint32_t)((int32_t)c_row[x + 1u] + 128);
            const uint32_t *p_uv = lut4 + (cr_u >> 3) * 1089u + (cb_u >> 3) * 33u;
            uint32_t cb_w = (cb_u & 7u) + (cb_u >= 252u ? 1u : 0u);
            uint32_t cr_w = (cr_u & 7u) + (cr_u >= 252u ? 1u : 0u);
            process_pair_ycbcr33(p_uv, y_row[x], y_row[x + 1u], cb_w, cr_w,
                                 cb_w >= cr_w, d0, d1, y_row + x, c_row + x);
        }

        uint32_t t2 = prof ? s5_prof_cyc() : 0u;
        if (y_cached) dcache_clean_span(y_row_va, span);
        if (c_cached) dcache_clean_span(c_row_va, span);
        if (prof) {
            uint32_t t3 = s5_prof_cyc();
            prof->cyc_inv += (uint64_t)(uint32_t)(t1 - t0);
            prof->cyc_pix += (uint64_t)(uint32_t)(t2 - t1);
            prof->cyc_cln += (uint64_t)(uint32_t)(t3 - t2);
        }
    }
}

/* 3-Core SMP worker entry (pinned to Core 1 / Core 2; 0% CPU in tslp_tsk(-1) when idle) */
static void smp_worker_entry(uint32_t idx) {
    rtos_tslp_tsk_fn fn_tslp = (rtos_tslp_tsk_fn)(uintptr_t)FN_TSLP_TSK;
    if (idx > 1u) idx = 0u;
    for (;;) {
        (void)fn_tslp(-1); /* TMO_FEVR: zero CPU usage between shots */
        s5_prof_pmu_enable();
        s_job.w_core[idx] = s5_prof_core_id();
        /* Dekker barrier: announce active_mask BEFORE checking running! */
        s5_atomic_or_u32(&s_job.active_mask, 1u << idx);
        __asm__ volatile("dmb sy" ::: "memory");
        if (s_job.running) {
            for (;;) {
                uint32_t r0 = s5_atomic_fetch_add_u32(&s_job.next_row, 16u);
                if (r0 >= s_job.h) break;
                uint32_t r1 = r0 + 16u;
                if (r1 > s_job.h) r1 = s_job.h;
                if (s_job.grid == 33u) {
                    apply_lut33_nv16_strip(s_job.y_va, s_job.c_va, s_job.w, r0, r1,
                                           s_job.ys, s_job.cs, s_job.y_cached,
                                           s_job.c_cached, s_job.use_dith, 0);
                } else {
                    apply_lut17_nv16_strip(s_job.y_va, s_job.c_va, s_job.w, r0, r1,
                                           s_job.ys, s_job.cs, s_job.y_cached,
                                           s_job.c_cached, s_job.use_dith, 0);
                }
                s_job.rows_done[idx + 1u] += (r1 - r0);
            }
            __asm__ volatile("dsb sy" ::: "memory");
        }
        __asm__ volatile("dmb sy" ::: "memory");
        s5_atomic_and_not_u32(&s_job.active_mask, 1u << idx);
        __asm__ volatile("dsb sy" ::: "memory");
    }
}

/* Lazy 3-Core SMP thread pool initialization (auto-bypasses cleanly in single-core QEMU!) */
static void smp_ensure_init(uint32_t cur_core) {
    if (s_smp_state != 0u)
        return;

    uint32_t max_tid = *(const volatile uint32_t *)(uintptr_t)ADDR_RTOS_MAX_TID;
    if (max_tid < 16u || max_tid > 2048u) {
        /* Single-core QEMU or non-RTOS environment: safely stay in 1-core mode */
        s_smp_state = 2u;
        s_smp_workers = 0u;
        return;
    }

    rtos_cre_tsk_fn fn_cre = (rtos_cre_tsk_fn)(uintptr_t)FN_CRE_TSK;
    rtos_set_aff_fn fn_aff = (rtos_set_aff_fn)(uintptr_t)FN_SET_TSK_AFFINITY;
    rtos_sta_tsk_fn fn_sta = (rtos_sta_tsk_fn)(uintptr_t)FN_STA_TSK;
    rtos_get_pri_fn fn_pri = (rtos_get_pri_fn)(uintptr_t)FN_GET_PRI;

    uint32_t pri = 64u;
    if (fn_pri(0, &pri) != 0 || pri < 8u || pri > 240u)
        pri = 64u;
    s_w_pri = pri;

    void *const volatile *tcb_tbl = (void *const volatile *)(uintptr_t)ADDR_RTOS_TCB_TBL;
    int32_t found[2] = { 0, 0 };
    uint32_t n_found = 0u;
    for (int32_t tid = (int32_t)max_tid; tid >= 1 && n_found < 2u; --tid) {
        if (tcb_tbl[tid - 1] == 0)
            found[n_found++] = tid;
    }
    if (n_found == 0u) {
        s_smp_state = 2u;
        s_smp_workers = 0u;
        return;
    }

    uint32_t c0 = (cur_core < 3u) ? cur_core : 0u;
    uint32_t other_cores[2] = { (c0 + 1u) % 3u, (c0 + 2u) % 3u };
    uint8_t active = 0u;

    for (uint32_t i = 0u; i < n_found; ++i) {
        S5Ctsk ctsk;
        ctsk.tskatr  = 0u; /* TA_HLNG (dormant) */
        ctsk.exinf   = i;
        ctsk.task    = (void *)(uintptr_t)smp_worker_entry;
        ctsk.itskpri = pri;
        ctsk.stksz   = (uint32_t)sizeof(s_w_stk[0]);
        ctsk.stk     = (void *)s_w_stk[i];

        int32_t tid = found[i];
        uint32_t aff_mask = 1u << other_cores[i];
        int32_t rc_cre = fn_cre(tid, &ctsk);
        int32_t rc_aff = (rc_cre == 0) ? fn_aff(tid, aff_mask) : -99;
        int32_t rc_sta = (rc_cre == 0 && rc_aff == 0) ? fn_sta(tid, i) : -99;

        s_w_rc[i * 3u + 0u] = rc_cre;
        s_w_rc[i * 3u + 1u] = rc_aff;
        s_w_rc[i * 3u + 2u] = rc_sta;

        if (rc_cre == 0 && rc_aff == 0 && rc_sta == 0) {
            s_w_tid[active] = tid;
            s_w_aff[active] = aff_mask;
            active++;
        }
    }

    s_smp_workers = active;
    s_smp_state = (active > 0u) ? 1u : 2u;
}

/* 3 核并行烘焙开关：1 = 允许 SMP（照片主图 10.2 MP 由 3 核分担，约 3 倍提速）。
 * 历史上曾因连拍卡死被临时关闭，现已修掉“隔行预扫帧重复套用 LUT”和
 * “同址判重误跳过整张照片”两个缺陷；仍保留 3 秒兜底收尾，万一 worker 异常
 * 也会强制退出，不会永久卡死。菜单“3核并行”可随时关回单核验证。 */
#define LUT17_SMP_ENABLE 1

static void apply_lut17_nv16(uint32_t y_va, uint32_t c_va, uint32_t w, uint32_t h,
                             uint32_t ys, uint32_t cs, int y_cached, int c_cached, int use_dith,
                             S5ProfSession *out_prof) {
    Lut17StripProf sp = { 0u, 0u, 0u };
    uint32_t cur_core = s5_prof_core_id();
    uint64_t cyc_wait = 0u;
    uint8_t  smp_used = 0u;

    __asm__ volatile("dsb sy" ::: "memory");

    if (LUT17_SMP_ENABLE && s_smp_en && h >= 64u)
        smp_ensure_init(cur_core);

    if (LUT17_SMP_ENABLE && s_smp_en && s_smp_workers > 0u && h >= 64u) {
        smp_used = 1u;
        s_job.y_va         = y_va;
        s_job.c_va         = c_va;
        s_job.w            = w;
        s_job.h            = h;
        s_job.ys           = ys;
        s_job.cs           = cs;
        s_job.y_cached     = y_cached;
        s_job.c_cached     = c_cached;
        s_job.use_dith     = use_dith;
        s_job.grid         = s_lut_grid;
        s_job.next_row     = 0u;
        s_job.rows_done[0] = 0u;
        s_job.rows_done[1] = 0u;
        s_job.rows_done[2] = 0u;
        s_job.w_core[0]    = 9u;
        s_job.w_core[1]    = 9u;
        __asm__ volatile("dmb sy" ::: "memory");
        s_job.running      = 1u;
        __asm__ volatile("dmb sy" ::: "memory");

        rtos_wup_tsk_fn  fn_wup  = (rtos_wup_tsk_fn)(uintptr_t)FN_WUP_TSK;
        rtos_tslp_tsk_fn fn_tslp = (rtos_tslp_tsk_fn)(uintptr_t)FN_TSLP_TSK;
        for (uint32_t i = 0u; i < s_smp_workers; ++i)
            (void)fn_wup(s_w_tid[i]);

        /* Main core steals dynamic 16-row chunks in parallel with Core 1 & Core 2 */
        for (;;) {
            uint32_t r0 = s5_atomic_fetch_add_u32(&s_job.next_row, 16u);
            if (r0 >= h) break;
            uint32_t r1 = r0 + 16u;
            if (r1 > h) r1 = h;
            if (s_job.grid == 33u) {
                apply_lut33_nv16_strip(y_va, c_va, w, r0, r1, ys, cs,
                                       y_cached, c_cached, use_dith, &sp);
            } else {
                apply_lut17_nv16_strip(y_va, c_va, w, r0, r1, ys, cs,
                                       y_cached, c_cached, use_dith, &sp);
            }
            s_job.rows_done[0] += (r1 - r0);
        }

        /* Close dispatch BEFORE checking active_mask (deadlock-free Dekker barrier!) */
        s_job.running = 0u;
        __asm__ volatile("dmb sy" ::: "memory");

        uint32_t tw_prev = s5_prof_cyc();
        uint32_t spins = 0u;
        uint32_t timeouts = 0u;
        while (s_job.active_mask != 0u) {
            if (++spins < 4096u) {
                __asm__ volatile("yield" ::: "memory");
            } else {
                (void)fn_tslp(1); /* yield 1ms even in worst-case preemption */
                spins = 0u;
                /* 兜底：worker 异常时最多等待约 3 秒，随后强制收尾，绝不让整机永久卡死 */
                if (++timeouts > 3000u) {
                    s_job.running = 0u;
                    s_job.active_mask = 0u;
                    __asm__ volatile("dmb sy" ::: "memory");
                    break;
                }
            }
            uint32_t tw_now = s5_prof_cyc();
            cyc_wait += (uint64_t)(uint32_t)(tw_now - tw_prev);
            tw_prev = tw_now;
        }
        uint32_t tw_end = s5_prof_cyc();
        cyc_wait += (uint64_t)(uint32_t)(tw_end - tw_prev);
    } else {
        if (s_lut_grid == 33u) {
            apply_lut33_nv16_strip(y_va, c_va, w, 0u, h, ys, cs,
                                   y_cached, c_cached, use_dith, &sp);
        } else {
            apply_lut17_nv16_strip(y_va, c_va, w, 0u, h, ys, cs,
                                   y_cached, c_cached, use_dith, &sp);
        }
        s_job.rows_done[0] = h;
        s_job.rows_done[1] = 0u;
        s_job.rows_done[2] = 0u;
        s_job.w_core[0]    = 9u;
        s_job.w_core[1]    = 9u;
    }

    __asm__ volatile("dsb sy" ::: "memory");

    if (out_prof) {
        out_prof->phase_cyc[PROF_PH_INV]  = sp.cyc_inv;
        out_prof->phase_cyc[PROF_PH_PIX]  = sp.cyc_pix;
        out_prof->phase_cyc[PROF_PH_CLN]  = sp.cyc_cln;
        out_prof->phase_cyc[PROF_PH_WAIT] = cyc_wait;
        out_prof->cpu_core     = cur_core;
        out_prof->core_work[0] = s_job.rows_done[0];
        out_prof->core_work[1] = s_job.rows_done[1];
        out_prof->core_work[2] = s_job.rows_done[2];
        out_prof->main_units   = w * s_job.rows_done[0];
        out_prof->w_core[0]    = s_job.w_core[0];
        out_prof->w_core[1]    = s_job.w_core[1];
        out_prof->smp_used     = smp_used;
    }
}

static void apply_lut17_nv12(uint32_t y_va, uint32_t c_va, uint32_t w, uint32_t h,
                             uint32_t ys, uint32_t cs, int y_cached, int c_cached, int use_dith) {
    /* 4:2:0 NV12: 2 Y rows share 1 CbCr row; average output Cb/Cr across the 2 rows */
    uint32_t span = (w + 31u) & ~31u;
    for (uint32_t row = 0u; row + 1u < h; row += 2u) {
        uint32_t y0_va = y_va + row * ys;
        uint32_t y1_va = y_va + (row + 1u) * ys;
        uint32_t cr_va = c_va + (row >> 1) * cs;
        if (y_cached) {
            s_api->dcache_clean_inv(y0_va, span);
            s_api->dcache_clean_inv(y1_va, span);
        }
        if (c_cached) s_api->dcache_clean_inv(cr_va, span);

        uint8_t *y0_row = (uint8_t *)(uintptr_t)y0_va;
        uint8_t *y1_row = (uint8_t *)(uintptr_t)y1_va;
        int8_t  *c_row  = (int8_t  *)(uintptr_t)cr_va;
        const int is33  = (s_lut_grid == 33u);
        uint32_t d0a = is33 ? (use_dith ? 1u : 4u) : (use_dith ? 2u  : 8u);
        uint32_t d1a = is33 ? (use_dith ? 5u : 4u) : (use_dith ? 10u : 8u);
        uint32_t d0b = is33 ? (use_dith ? 7u : 4u) : (use_dith ? 14u : 8u);
        uint32_t d1b = is33 ? (use_dith ? 3u : 4u) : (use_dith ? 6u  : 8u);

        uint32_t x = 0u;
        for (; x + 8u <= w; x += 8u) {
            union { uint32_t u[2]; uint8_t b[8]; } ya, yb;
            union { uint32_t u[2]; int8_t  b[8]; } cb;
            uint32_t *y0w = (uint32_t *)(uintptr_t)(y0_row + x);
            uint32_t *y1w = (uint32_t *)(uintptr_t)(y1_row + x);
            uint32_t *cw  = (uint32_t *)(uintptr_t)(c_row + x);
            ya.u[0] = y0w[0]; ya.u[1] = y0w[1];
            yb.u[0] = y1w[0]; yb.u[1] = y1w[1];
            cb.u[0] = cw[0];  cb.u[1] = cw[1];
            for (uint32_t k = 0u; k < 8u; k += 2u) {
                uint32_t cb_u = (uint32_t)((int32_t)cb.b[k] + 128);
                uint32_t cr_u = (uint32_t)((int32_t)cb.b[k + 1u] + 128);
                int8_t ca[2], cb2[2];
                if (is33) {
                    const uint32_t *p_uv = s_lut_buf.ycbcr + (cr_u >> 3) * 1089u + (cb_u >> 3) * 33u;
                    uint32_t cb_w = (cb_u & 7u) + (cb_u >= 252u ? 1u : 0u);
                    uint32_t cr_w = (cr_u & 7u) + (cr_u >= 252u ? 1u : 0u);
                    process_pair_ycbcr33(p_uv, ya.b[k], ya.b[k + 1u], cb_w, cr_w,
                                         cb_w >= cr_w, d0a, d1a, ya.b + k, ca);
                    process_pair_ycbcr33(p_uv, yb.b[k], yb.b[k + 1u], cb_w, cr_w,
                                         cb_w >= cr_w, d0b, d1b, yb.b + k, cb2);
                } else {
                    const uint32_t *p_uv = s_lut_buf.ycbcr + (cr_u >> 4) * 289u + (cb_u >> 4) * 17u;
                    uint32_t cb_w = (cb_u & 15u) + (cb_u >= 248u ? 1u : 0u);
                    uint32_t cr_w = (cr_u & 15u) + (cr_u >= 248u ? 1u : 0u);
                    process_pair_ycbcr17(p_uv, ya.b[k], ya.b[k + 1u], cb_w, cr_w,
                                         cb_w >= cr_w, d0a, d1a, ya.b + k, ca);
                    process_pair_ycbcr17(p_uv, yb.b[k], yb.b[k + 1u], cb_w, cr_w,
                                         cb_w >= cr_w, d0b, d1b, yb.b + k, cb2);
                }
                cb.b[k]      = (int8_t)(((int32_t)ca[0] + (int32_t)cb2[0]) >> 1);
                cb.b[k + 1u] = (int8_t)(((int32_t)ca[1] + (int32_t)cb2[1]) >> 1);
            }
            y0w[0] = ya.u[0]; y0w[1] = ya.u[1];
            y1w[0] = yb.u[0]; y1w[1] = yb.u[1];
            cw[0]  = cb.u[0]; cw[1]  = cb.u[1];
        }
        for (; x < w; x += 2u) {
            uint32_t cb_u = (uint32_t)((int32_t)c_row[x] + 128);
            uint32_t cr_u = (uint32_t)((int32_t)c_row[x + 1u] + 128);
            int8_t ca[2], cb2[2];
            if (is33) {
                const uint32_t *p_uv = s_lut_buf.ycbcr + (cr_u >> 3) * 1089u + (cb_u >> 3) * 33u;
                uint32_t cb_w = (cb_u & 7u) + (cb_u >= 252u ? 1u : 0u);
                uint32_t cr_w = (cr_u & 7u) + (cr_u >= 252u ? 1u : 0u);
                process_pair_ycbcr33(p_uv, y0_row[x], y0_row[x + 1u], cb_w, cr_w,
                                     cb_w >= cr_w, d0a, d1a, y0_row + x, ca);
                process_pair_ycbcr33(p_uv, y1_row[x], y1_row[x + 1u], cb_w, cr_w,
                                     cb_w >= cr_w, d0b, d1b, y1_row + x, cb2);
            } else {
                const uint32_t *p_uv = s_lut_buf.ycbcr + (cr_u >> 4) * 289u + (cb_u >> 4) * 17u;
                uint32_t cb_w = (cb_u & 15u) + (cb_u >= 248u ? 1u : 0u);
                uint32_t cr_w = (cr_u & 15u) + (cr_u >= 248u ? 1u : 0u);
                process_pair_ycbcr17(p_uv, y0_row[x], y0_row[x + 1u], cb_w, cr_w,
                                     cb_w >= cr_w, d0a, d1a, y0_row + x, ca);
                process_pair_ycbcr17(p_uv, y1_row[x], y1_row[x + 1u], cb_w, cr_w,
                                     cb_w >= cr_w, d0b, d1b, y1_row + x, cb2);
            }
            c_row[x]      = (int8_t)(((int32_t)ca[0] + (int32_t)cb2[0]) >> 1);
            c_row[x + 1u] = (int8_t)(((int32_t)ca[1] + (int32_t)cb2[1]) >> 1);
        }

        if (y_cached) {
            s_api->dcache_clean(y0_va, span);
            s_api->dcache_clean(y1_va, span);
        }
        if (c_cached) s_api->dcache_clean(cr_va, span);
    }
}

/* ============================================================================
 * Retro 35mm Film Camera Quartz Red Date/Time Stamp (Pure Integer SDF + Glow)
 * ============================================================================ */

typedef struct {
    uint16_t year;
    uint8_t  month;
    uint8_t  day;
    uint8_t  hour;
    uint8_t  min;
    uint8_t  sec;
} S5ClockTime;

/* Read verified DC-S5 V2.9 live camera clock RAM struct (0x08AA047A, 2B-aligned).
 * Uses byte-wise double-read consistency loop (alignment-safe under -mno-unaligned-access). */
static void read_camera_clock(S5ClockTime *out) {
    const volatile uint8_t *p = (const volatile uint8_t *)(uintptr_t)ADDR_LIVE_CLOCK;
    uint8_t a[7], b[7];
    for (uint32_t tries = 0u; tries < 4u; ++tries) {
        for (uint32_t i = 0u; i < 7u; ++i) a[i] = p[i];
        __asm__ volatile("dmb sy" ::: "memory");
        for (uint32_t i = 0u; i < 7u; ++i) b[i] = p[i];
        int same = 1;
        for (uint32_t i = 0u; i < 7u; ++i) {
            if (a[i] != b[i]) { same = 0; break; }
        }
        if (same) break;
    }
    uint16_t yr = (uint16_t)((uint16_t)a[0] | ((uint16_t)a[1] << 8));
    if (yr >= 2000u && yr <= 2099u &&
        a[2] >= 1u && a[2] <= 12u &&
        a[3] >= 1u && a[3] <= 31u &&
        a[4] <= 23u && a[5] <= 59u && a[6] <= 59u) {
        out->year  = yr;
        out->month = a[2];
        out->day   = a[3];
        out->hour  = a[4];
        out->min   = a[5];
        out->sec   = a[6];
    } else {
        out->year  = 2026u;
        out->month = 1u;
        out->day   = 19u;
        out->hour  = 21u;
        out->min   = 34u;
        out->sec   = 0u;
    }
}

static void stamp_put_ch(char *out, uint32_t *pos, uint32_t cap, char c) {
    if (*pos + 1u < cap) {
        out[*pos] = c;
        (*pos)++;
        out[*pos] = '\0';
    }
}

static void stamp_put2(char *out, uint32_t *pos, uint32_t cap, uint32_t v, char pad) {
    uint32_t tens = (v / 10u) % 10u;
    uint32_t ones = v % 10u;
    if (tens == 0u && pad != '0') {
        if (pad != '\0')
            stamp_put_ch(out, pos, cap, pad);
    } else {
        stamp_put_ch(out, pos, cap, (char)('0' + tens));
    }
    stamp_put_ch(out, pos, cap, (char)('0' + ones));
}

static uint32_t format_stamp_text(int32_t fmt, const S5ClockTime *t, char *out, uint32_t cap) {
    uint32_t pos = 0u;
    if (cap == 0u) return 0u;
    out[0] = '\0';
    uint32_t yy = (uint32_t)(t->year % 100u);
    switch (fmt) {
    case 1: /* '26  1 19  (Classic 35mm Contax/Ricoh quartz date back) */
        stamp_put_ch(out, &pos, cap, '\'');
        stamp_put2(out, &pos, cap, yy, '0');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put2(out, &pos, cap, t->month, ' ');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put2(out, &pos, cap, t->day, ' ');
        break;
    case 2: /* 1 19 '26  (US M D 'YY) */
        stamp_put2(out, &pos, cap, t->month, '\0');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put2(out, &pos, cap, t->day, ' ');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put_ch(out, &pos, cap, '\'');
        stamp_put2(out, &pos, cap, yy, '0');
        break;
    case 3: /* 19 21:34  (Day + 24h Time) */
        stamp_put2(out, &pos, cap, t->day, ' ');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put2(out, &pos, cap, t->hour, '0');
        stamp_put_ch(out, &pos, cap, ':');
        stamp_put2(out, &pos, cap, t->min, '0');
        break;
    case 4: /* '26 01 19  (Zero-padded 'YY MM DD) */
        stamp_put_ch(out, &pos, cap, '\'');
        stamp_put2(out, &pos, cap, yy, '0');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put2(out, &pos, cap, t->month, '0');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put2(out, &pos, cap, t->day, '0');
        break;
    case 5: /* 2026.01.19 */
        stamp_put2(out, &pos, cap, (uint32_t)(t->year / 100u), '0');
        stamp_put2(out, &pos, cap, yy, '0');
        stamp_put_ch(out, &pos, cap, '.');
        stamp_put2(out, &pos, cap, t->month, '0');
        stamp_put_ch(out, &pos, cap, '.');
        stamp_put2(out, &pos, cap, t->day, '0');
        break;
    case 6: /* '26 1 19 21:34 */
        stamp_put_ch(out, &pos, cap, '\'');
        stamp_put2(out, &pos, cap, yy, '0');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put2(out, &pos, cap, t->month, '\0');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put2(out, &pos, cap, t->day, '\0');
        stamp_put_ch(out, &pos, cap, ' ');
        stamp_put2(out, &pos, cap, t->hour, '0');
        stamp_put_ch(out, &pos, cap, ':');
        stamp_put2(out, &pos, cap, t->min, '0');
        break;
    default:
        break;
    }
    return pos;
}

/* Classic 7-segment LED bitmasks: bit0=a(top), 1=b(tr), 2=c(br), 3=d(bot), 4=e(bl), 5=f(tl), 6=g(mid) */
static const uint8_t SEG7_MASK[10] = {
    0x3Fu, /* 0 */
    0x06u, /* 1 (b+c right-aligned, authentic quartz LCD/LED spacing) */
    0x5Bu, /* 2 */
    0x4Fu, /* 3 */
    0x66u, /* 4 */
    0x6Du, /* 5 */
    0x7Du, /* 6 */
    0x07u, /* 7 */
    0x7Fu, /* 8 */
    0x6Fu  /* 9 */
};

static uint32_t glyph_advance_256(char ch) {
    if (ch >= '0' && ch <= '9') return 224u;
    if (ch == '\'')             return 96u;
    if (ch == ':')              return 114u;
    if (ch == '.')              return 106u;
    if (ch == ' ')              return 132u;
    return 138u;
}

typedef struct {
    int16_t gx0;
    int16_t gx1;
    int16_t gy0;
    int16_t gy1;
} S5StampSeg;

/* Static .bss stroke buffer (768 B, zero stack usage, max 18 chars <= 96 disjoint segments) */
static S5StampSeg s_stamp_segs[96];

static uint32_t build_stamp_segs(const char *text, uint32_t len, uint32_t *out_adv256) {
    uint32_t n = 0u;
    int32_t off = 0;
    for (uint32_t i = 0u; i < len; ++i) {
        char ch = text[i];
        if (ch >= '0' && ch <= '9') {
            uint8_t m = SEG7_MASK[ch - '0'];
            #define EMIT_SEG(x0, x1, y0, y1) do { \
                if (n < 96u) { \
                    s_stamp_segs[n].gx0 = (int16_t)(off + (x0)); \
                    s_stamp_segs[n].gx1 = (int16_t)(off + (x1)); \
                    s_stamp_segs[n].gy0 = (int16_t)(y0); \
                    s_stamp_segs[n].gy1 = (int16_t)(y1); \
                    ++n; \
                } \
            } while (0)
            if (m & 0x01u) EMIT_SEG( 46, 106,  22,  22); /* a (top) */
            if (m & 0x02u) EMIT_SEG(132, 132,  48, 102); /* b (tr)  */
            if (m & 0x04u) EMIT_SEG(132, 132, 154, 208); /* c (br)  */
            if (m & 0x08u) EMIT_SEG( 46, 106, 234, 234); /* d (bot) */
            if (m & 0x10u) EMIT_SEG( 20,  20, 154, 208); /* e (bl)  */
            if (m & 0x20u) EMIT_SEG( 20,  20,  48, 102); /* f (tl)  */
            if (m & 0x40u) EMIT_SEG( 46, 106, 128, 128); /* g (mid) */
            #undef EMIT_SEG
        } else if (ch == '\'') {
            if (n < 96u) {
                s_stamp_segs[n].gx0 = (int16_t)(off + 44);
                s_stamp_segs[n].gx1 = (int16_t)(off + 44);
                s_stamp_segs[n].gy0 = 16;
                s_stamp_segs[n].gy1 = 56;
                ++n;
            }
        } else if (ch == ':') {
            if (n + 1u < 96u) {
                s_stamp_segs[n].gx0 = (int16_t)(off + 46);
                s_stamp_segs[n].gx1 = (int16_t)(off + 46);
                s_stamp_segs[n].gy0 = 84;
                s_stamp_segs[n].gy1 = 84;
                ++n;
                s_stamp_segs[n].gx0 = (int16_t)(off + 46);
                s_stamp_segs[n].gx1 = (int16_t)(off + 46);
                s_stamp_segs[n].gy0 = 172;
                s_stamp_segs[n].gy1 = 172;
                ++n;
            }
        } else if (ch == '.') {
            if (n < 96u) {
                s_stamp_segs[n].gx0 = (int16_t)(off + 46);
                s_stamp_segs[n].gx1 = (int16_t)(off + 46);
                s_stamp_segs[n].gy0 = 226;
                s_stamp_segs[n].gy1 = 226;
                ++n;
            }
        }
        off += (int32_t)glyph_advance_256(ch);
    }
    *out_adv256 = (uint32_t)off;
    return n;
}

/* Direct-YCbCr linear alpha blend for quartz red-orange (R=255, G=56, B=12):
 * Exact BT.601 target: Y=111, Cb=-55, Cr=+103. Mathematically equivalent to
 * RGB blend (linear transform!) with 0 divisions & 5x fewer instructions! */
static inline void quartz_blend_ycbcr_fast(uint8_t y_in, int8_t cb_in, int8_t cr_in,
                                           uint32_t d2, uint32_t r_in2, uint32_t r_out2,
                                           uint32_t inv_aa_q8,
                                           uint8_t *y_out, int32_t *cb_out, int32_t *cr_out) {
    int32_t y  = (int32_t)y_in;
    int32_t cb = (int32_t)cb_in;
    int32_t cr = (int32_t)cr_in;
    if (d2 < r_out2) {
        int32_t alpha = (d2 <= r_in2) ? 196 : (int32_t)(((r_out2 - d2) * inv_aa_q8) >> 8);
        if (alpha > 196) alpha = 196;
        y  += ((111 - y)  * alpha) >> 8;
        cb += ((-55 - cb) * alpha) >> 8;
        cr += ((103 - cr) * alpha) >> 8;
    }
    *y_out  = clamp_u8(y);
    *cb_out = cb;
    *cr_out = cr;
}

__attribute__((optimize("O3"), noinline))
static void apply_quartz_date_stamp(uint32_t y_va, uint32_t c_va,
                                    uint32_t w, uint32_t h,
                                    uint32_t ys, uint32_t cs,
                                    uint32_t fmt_48, int y_cached, int c_cached,
                                    int need_inv) {
    S5ClockTime clk;
    read_camera_clock(&clk);
    char text[20];
    uint32_t len = format_stamp_text(s_stamp_fmt, &clk, text, (uint32_t)sizeof(text));
    if (len == 0u || len > 18u)
        return;

    uint32_t total_adv256 = 0u;
    uint32_t n_segs = build_stamp_segs(text, len, &total_adv256);
    if (n_segs == 0u)
        return;

    /* Proportional retro quartz digit height: Small=2.6%, Medium=3.4%, Large=4.4% of frame height */
    static const uint32_t SIZE_PM[3] = { 26u, 34u, 44u };
    uint32_t sz_idx = (s_stamp_size >= 0 && s_stamp_size <= 2) ? (uint32_t)s_stamp_size : 1u;
    uint32_t dh = (h * SIZE_PM[sz_idx]) / 1000u;
    if (dh < 20u)  dh = 20u;
    if (dh > 320u) dh = 320u;

    /* Trim trailing inter-digit kerning on the rightmost character */
    if (total_adv256 > 72u) total_adv256 -= 72u;

    uint32_t text_w   = (total_adv256 * dh + 128u) >> 8;
    uint32_t pad_px   = ((20u * dh) >> 8) + 2u;
    uint32_t margin_r = (w * 55u) / 1000u;
    uint32_t margin_b = (h * 58u) / 1000u;
    if (text_w + margin_r + pad_px * 2u + 8u >= w) return;
    if (dh + margin_b + pad_px * 2u + 8u >= h)     return;

    uint32_t ox = w - margin_r - text_w;
    uint32_t oy = h - margin_b - dh;

    uint32_t bx0 = (ox > pad_px) ? (ox - pad_px) : 0u;
    uint32_t bx1 = ox + text_w + pad_px + 2u;
    uint32_t by0 = (oy > pad_px) ? (oy - pad_px) : 0u;
    uint32_t by1 = oy + dh + pad_px + 2u;
    bx0 &= ~1u;
    bx1 = (bx1 + 1u) & ~1u;
    if (bx1 > w) bx1 = w & ~1u;
    by0 &= ~1u;
    by1 = (by1 + 1u) & ~1u;
    if (by1 > h) by1 = h & ~1u;
    if (bx0 >= bx1 || by0 >= by1) return;

    /* Crisp 1px edge anti-aliasing ONLY (zero feathering / zero halo) */
    uint32_t aa_half = (128u + dh / 2u) / dh;
    if (aa_half < 1u) aa_half = 1u;
    if (aa_half > 4u) aa_half = 4u;
    uint32_t r_seg     = 12u;
    uint32_t r_in      = r_seg - aa_half;
    uint32_t r_out     = r_seg + aa_half;
    uint32_t r_in2     = r_in * r_in;
    uint32_t r_out2    = r_out * r_out;
    uint32_t aa_den    = (r_out2 > r_in2) ? (r_out2 - r_in2) : 1u;
    uint32_t inv_aa_q8 = (196u << 8) / aa_den;

    /* Fixed-point X reciprocal (Q16): eliminates ALL inner-loop integer divisions! */
    uint32_t step_x_q16 = (256u << 16) / dh;

    /* Cache-line aligned horizontal span for fast inline per-row D-Cache sync */
    uint32_t ca_off  = bx0 & ~31u;
    uint32_t ca_end  = (bx1 + 31u) & ~31u;
    uint32_t ca_span = ca_end - ca_off;

    if (fmt_48 != 0u) {
        /* NV16 4:2:2: per-stroke span rendering (only touches ~10% stroke pixels, 0 sdiv!) */
        for (uint32_t y = by0; y < by1; ++y) {
            int32_t gy    = (int32_t)(((int32_t)y - (int32_t)oy) * 256 / (int32_t)dh);
            int32_t shear = (256 - gy) >> 4;
            uint32_t y_row_va = y_va + y * ys;
            uint32_t c_row_va = c_va + y * cs;
            uint8_t *y_row = (uint8_t *)(uintptr_t)y_row_va;
            int8_t  *c_row = (int8_t  *)(uintptr_t)c_row_va;
            int row_dirty = 0;

            for (uint32_t si = 0u; si < n_segs; ++si) {
                const S5StampSeg *s = &s_stamp_segs[si];
                int32_t dy = (gy < s->gy0) ? (s->gy0 - gy) : ((gy > s->gy1) ? (gy - s->gy1) : 0);
                if ((uint32_t)dy >= r_out) continue;

                uint32_t dy2 = (uint32_t)(dy * dy);
                int32_t sx0  = (int32_t)s->gx0 + shear - (int32_t)r_out;
                int32_t sx1  = (int32_t)s->gx1 + shear + (int32_t)r_out;
                int32_t px0  = (int32_t)ox + ((sx0 * (int32_t)dh) >> 8) - 2;
                int32_t px1  = (int32_t)ox + (((sx1 * (int32_t)dh) + 255) >> 8) + 2;
                if (px0 < (int32_t)bx0) px0 = (int32_t)bx0;
                if (px1 > (int32_t)bx1) px1 = (int32_t)bx1;
                uint32_t x0 = (uint32_t)px0 & ~1u;
                uint32_t x1 = ((uint32_t)px1 + 1u) & ~1u;
                if (x0 >= x1) continue;

                if (!row_dirty) {
                    if (need_inv) {
                        if (y_cached) dcache_clean_inv_span(y_row_va + ca_off, ca_span);
                        if (c_cached) dcache_clean_inv_span(c_row_va + ca_off, ca_span);
                        if (y_cached || c_cached) __asm__ volatile("dsb sy" ::: "memory");
                    }
                    row_dirty = 1;
                }

                int32_t gx_q16 = ((int32_t)x0 - (int32_t)ox) * (int32_t)step_x_q16 - (shear << 16);
                int32_t sgx0 = s->gx0;
                int32_t sgx1 = s->gx1;
                for (uint32_t x = x0; x < x1; x += 2u) {
                    int32_t g0 = gx_q16 >> 16; gx_q16 += (int32_t)step_x_q16;
                    int32_t g1 = gx_q16 >> 16; gx_q16 += (int32_t)step_x_q16;
                    int32_t dx0 = (g0 < sgx0) ? (sgx0 - g0) : ((g0 > sgx1) ? (g0 - sgx1) : 0);
                    int32_t dx1 = (g1 < sgx0) ? (sgx0 - g1) : ((g1 > sgx1) ? (g1 - sgx1) : 0);
                    uint32_t d0 = (uint32_t)(dx0 * dx0) + dy2;
                    uint32_t d1 = (uint32_t)(dx1 * dx1) + dy2;
                    if (d0 >= r_out2 && d1 >= r_out2) continue;

                    int8_t  cb_in = c_row[x];
                    int8_t  cr_in = c_row[x + 1u];
                    uint8_t yo0, yo1;
                    int32_t cb0, cr0, cb1, cr1;
                    quartz_blend_ycbcr_fast(y_row[x],      cb_in, cr_in, d0, r_in2, r_out2, inv_aa_q8, &yo0, &cb0, &cr0);
                    quartz_blend_ycbcr_fast(y_row[x + 1u], cb_in, cr_in, d1, r_in2, r_out2, inv_aa_q8, &yo1, &cb1, &cr1);
                    y_row[x]      = yo0;
                    y_row[x + 1u] = yo1;
                    c_row[x]      = (int8_t)((cb0 + cb1) >> 1);
                    c_row[x + 1u] = (int8_t)((cr0 + cr1) >> 1);
                }
            }
            if (row_dirty) {
                if (y_cached) dcache_clean_span(y_row_va + ca_off, ca_span);
                if (c_cached) dcache_clean_span(c_row_va + ca_off, ca_span);
            }
        }
    } else {
        /* NV12 4:2:0: per-stroke span rendering on 2x2 pixel blocks */
        for (uint32_t y = by0; y < by1; y += 2u) {
            int32_t gy0    = (int32_t)(((int32_t)y - (int32_t)oy) * 256 / (int32_t)dh);
            int32_t gy1    = (int32_t)(((int32_t)(y + 1u) - (int32_t)oy) * 256 / (int32_t)dh);
            int32_t shear0 = (256 - gy0) >> 4;
            int32_t shear1 = (256 - gy1) >> 4;
            uint32_t y0_va = y_va + y * ys;
            uint32_t y1_va = y0_va + ys;
            uint32_t cr_va = c_va + (y >> 1) * cs;
            uint8_t *y0_row = (uint8_t *)(uintptr_t)y0_va;
            uint8_t *y1_row = (uint8_t *)(uintptr_t)y1_va;
            int8_t  *c_row  = (int8_t  *)(uintptr_t)cr_va;
            int row_dirty = 0;

            for (uint32_t si = 0u; si < n_segs; ++si) {
                const S5StampSeg *s = &s_stamp_segs[si];
                int32_t dya = (gy0 < s->gy0) ? (s->gy0 - gy0) : ((gy0 > s->gy1) ? (gy0 - s->gy1) : 0);
                int32_t dyb = (gy1 < s->gy0) ? (s->gy0 - gy1) : ((gy1 > s->gy1) ? (gy1 - s->gy1) : 0);
                if ((uint32_t)dya >= r_out && (uint32_t)dyb >= r_out) continue;

                uint32_t dya2 = (uint32_t)(dya * dya);
                uint32_t dyb2 = (uint32_t)(dyb * dyb);
                int32_t sx0   = (int32_t)s->gx0 + ((shear0 < shear1) ? shear0 : shear1) - (int32_t)r_out;
                int32_t sx1   = (int32_t)s->gx1 + ((shear0 > shear1) ? shear0 : shear1) + (int32_t)r_out;
                int32_t px0   = (int32_t)ox + ((sx0 * (int32_t)dh) >> 8) - 2;
                int32_t px1   = (int32_t)ox + (((sx1 * (int32_t)dh) + 255) >> 8) + 2;
                if (px0 < (int32_t)bx0) px0 = (int32_t)bx0;
                if (px1 > (int32_t)bx1) px1 = (int32_t)bx1;
                uint32_t x0 = (uint32_t)px0 & ~1u;
                uint32_t x1 = ((uint32_t)px1 + 1u) & ~1u;
                if (x0 >= x1) continue;

                if (!row_dirty) {
                    if (need_inv) {
                        if (y_cached) {
                            dcache_clean_inv_span(y0_va + ca_off, ca_span);
                            dcache_clean_inv_span(y1_va + ca_off, ca_span);
                        }
                        if (c_cached) dcache_clean_inv_span(cr_va + ca_off, ca_span);
                        if (y_cached || c_cached) __asm__ volatile("dsb sy" ::: "memory");
                    }
                    row_dirty = 1;
                }

                int32_t gx0_q16 = ((int32_t)x0 - (int32_t)ox) * (int32_t)step_x_q16 - (shear0 << 16);
                int32_t gx1_q16 = ((int32_t)x0 - (int32_t)ox) * (int32_t)step_x_q16 - (shear1 << 16);
                int32_t sgx0 = s->gx0;
                int32_t sgx1 = s->gx1;
                for (uint32_t x = x0; x < x1; x += 2u) {
                    int32_t ga0 = gx0_q16 >> 16; gx0_q16 += (int32_t)step_x_q16;
                    int32_t ga1 = gx0_q16 >> 16; gx0_q16 += (int32_t)step_x_q16;
                    int32_t gb0 = gx1_q16 >> 16; gx1_q16 += (int32_t)step_x_q16;
                    int32_t gb1 = gx1_q16 >> 16; gx1_q16 += (int32_t)step_x_q16;
                    int32_t dxa0 = (ga0 < sgx0) ? (sgx0 - ga0) : ((ga0 > sgx1) ? (ga0 - sgx1) : 0);
                    int32_t dxa1 = (ga1 < sgx0) ? (sgx0 - ga1) : ((ga1 > sgx1) ? (ga1 - sgx1) : 0);
                    int32_t dxb0 = (gb0 < sgx0) ? (sgx0 - gb0) : ((gb0 > sgx1) ? (gb0 - sgx1) : 0);
                    int32_t dxb1 = (gb1 < sgx0) ? (sgx0 - gb1) : ((gb1 > sgx1) ? (gb1 - sgx1) : 0);
                    uint32_t d00 = (uint32_t)(dxa0 * dxa0) + dya2;
                    uint32_t d01 = (uint32_t)(dxa1 * dxa1) + dya2;
                    uint32_t d10 = (uint32_t)(dxb0 * dxb0) + dyb2;
                    uint32_t d11 = (uint32_t)(dxb1 * dxb1) + dyb2;
                    if (d00 >= r_out2 && d01 >= r_out2 && d10 >= r_out2 && d11 >= r_out2) continue;

                    int8_t  cb_in = c_row[x];
                    int8_t  cr_in = c_row[x + 1u];
                    uint8_t yo00, yo01, yo10, yo11;
                    int32_t cb0, cr0, cb1, cr1, cb2, cr2, cb3, cr3;
                    quartz_blend_ycbcr_fast(y0_row[x],      cb_in, cr_in, d00, r_in2, r_out2, inv_aa_q8, &yo00, &cb0, &cr0);
                    quartz_blend_ycbcr_fast(y0_row[x + 1u], cb_in, cr_in, d01, r_in2, r_out2, inv_aa_q8, &yo01, &cb1, &cr1);
                    quartz_blend_ycbcr_fast(y1_row[x],      cb_in, cr_in, d10, r_in2, r_out2, inv_aa_q8, &yo10, &cb2, &cr2);
                    quartz_blend_ycbcr_fast(y1_row[x + 1u], cb_in, cr_in, d11, r_in2, r_out2, inv_aa_q8, &yo11, &cb3, &cr3);
                    y0_row[x]      = yo00;
                    y0_row[x + 1u] = yo01;
                    y1_row[x]      = yo10;
                    y1_row[x + 1u] = yo11;
                    c_row[x]       = (int8_t)((cb0 + cb1 + cb2 + cb3 + 2) >> 2);
                    c_row[x + 1u]  = (int8_t)((cr0 + cr1 + cr2 + cr3 + 2) >> 2);
                }
            }
            if (row_dirty) {
                if (y_cached) {
                    dcache_clean_span(y0_va + ca_off, ca_span);
                    dcache_clean_span(y1_va + ca_off, ca_span);
                }
                if (c_cached) dcache_clean_span(cr_va + ca_off, ca_span);
            }
        }
    }
}

/* 判断 (coarse_ys, coarse_cs, coarse_h) 是否为同一缓冲的行抽样视图（步长 k=2..8）。
 * 相机实测：est_h = (fine_h / k) 再按 8 行 MCU 向上/向下取整，
 * 故允许 fine_h/k 附近 ±16 行误差。返回 k，非抽样视图返回 0。 */
static uint32_t decimation_step(uint32_t coarse_ys, uint32_t coarse_cs, uint32_t coarse_h,
                                uint32_t fine_ys, uint32_t fine_cs, uint32_t fine_h) {
    if (fine_ys == 0u || fine_cs == 0u || coarse_ys % fine_ys != 0u)
        return 0u;
    uint32_t k = coarse_ys / fine_ys;
    if (k < 2u || k > 8u || coarse_cs != k * fine_cs)
        return 0u;
    uint32_t base_h = fine_h / k;
    uint32_t lo_h = (base_h > 16u) ? (base_h - 16u) : 1u;
    uint32_t hi_h = ((fine_h + k - 1u) / k) + 16u;
    if (coarse_h < lo_h || coarse_h > hi_h)
        return 0u;
    return k;
}

/* 行 0 的 4 点 FNV-1a 指纹：抽样估算帧与整帧都会烘焙行 0，
 * 用它识别“ISP 已把新照片写进复用的 DRAM 池缓冲”，避免把新照片误判为旧趟次而跳过。 */
static uint32_t sample_row0_fp(uint32_t y_va, uint32_t c_va, uint32_t w,
                               int y_cached, int c_cached, int do_inv) {
    uint32_t h = 0x811C9DC5u;
    uint32_t max_off = (w >= 4u) ? ((w - 4u) & ~3u) : 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t off = ((max_off * i) / 3u) & ~3u;
        uint32_t ya = y_va + off;
        uint32_t ca = c_va + off;
        if (do_inv) {
            if (y_cached) s_api->dcache_clean_inv(ya & ~31u, 32u);
            if (c_cached) s_api->dcache_clean_inv(ca & ~31u, 32u);
            if (y_cached || c_cached) __asm__ volatile("dsb sy" ::: "memory");
        }
        h = (h ^ *(const volatile uint32_t *)(uintptr_t)ya) * 0x01000193u;
        h = (h ^ *(const volatile uint32_t *)(uintptr_t)ca) * 0x01000193u;
    }
    return h;
}

/* 公平排队锁：两个 CDU 通道并发调用时严格按序串行处理，绝不丢趟次。 */
static void cdu_lock_acquire(void) {
    uint32_t my_ticket = __sync_fetch_and_add(&s_cdu_lock_next, 1u);
    uint32_t spins = 0u;
    while (s_cdu_lock_now != my_ticket) {
        if (++spins < 1024u) {
            __asm__ volatile("yield" ::: "memory");
        } else {
            rtos_tslp_tsk_fn fn_tslp = (rtos_tslp_tsk_fn)(uintptr_t)FN_TSLP_TSK;
            (void)fn_tslp(1); /* 让出 1ms，避免双核自旋互相拖死 */
            spins = 0u;
        }
    }
    __asm__ volatile("dmb sy" ::: "memory");
}

static void cdu_lock_release(void) {
    __asm__ volatile("dmb sy" ::: "memory");
    s_cdu_lock_now = s_cdu_lock_now + 1u;
    __asm__ volatile("dsb sy" ::: "memory");
}

static void lut17_cdu_process(uint8_t site, void *param) {
    if (!param)
        return;

    const unsigned char *p = (const unsigned char *)param;
    uint32_t ch       = get32_le(p + 0x00u);
    uint32_t y_addr   = get32_le(p + 0x04u);
    uint32_t c_addr   = get32_le(p + 0x08u);
    uint32_t w        = get32_le(p + 0x20u);
    uint32_t h        = get32_le(p + 0x24u);
    uint32_t y_stride = (get32_le(p + 0x28u) + 127u) & ~127u;
    uint32_t c_stride = (get32_le(p + 0x2Cu) + 127u) & ~127u;
    uint32_t packed   = get32_le(p + 0x3Cu);
    uint32_t fmt_44   = get32_le(p + 0x44u);
    uint32_t fmt_48   = get32_le(p + 0x48u);
    uint32_t dual_4c  = get32_le(p + 0x4Cu);
    /* 03_program @ 0x0689011E / 0x068245B0：param+0x58==1（CDU 硬件 dummy/位计数模式）
     * 或 param+0x74==0xFFFFFFFF 表示这是硬件码率估算帧。 */
    int      hw_is_est = (get32_le(p + 0x58u) != 0u) || (get32_le(p + 0x74u) == 0xFFFFFFFFu);
    uint32_t prev_idx  = (ch < CDU_PREV_SLOTS) ? ch : (ch & 1u);

    uint32_t slot = s_diag_wr % DIAG_RING_MAX;
    Lut17DiagRec *rec = &s_diag_ring[slot];
    rec->site     = site;
    rec->ch       = (uint8_t)ch;
    rec->status   = 0u;
    rec->fmt_48   = (uint8_t)fmt_48;
    rec->w        = (uint16_t)w;
    rec->h        = (uint16_t)h;
    rec->ys       = (uint16_t)y_stride;
    rec->cs       = (uint16_t)c_stride;
    rec->y_addr   = y_addr;
    rec->c_addr   = c_addr;
    rec->y_va     = 0u;
    rec->packed   = (uint8_t)packed;
    rec->fmt_44   = (uint8_t)fmt_44;
    rec->grid     = 0u;
    rec->cached   = 0u;
    rec->y_sample = 0u;
    rec->c_sample = 0u;
    rec->dt_ms    = 0u;
    rec->y_smp    = 0u;
    rec->y_smp0   = 0u;
    rec->wait_ms  = 0u;

    int do_stamp = (s_stamp_fmt > 0);
    int do_lut   = (s_enabled && s_lut_ready && s_strength > 0);
    (void)dual_4c;

    uint8_t photo_style = *(const volatile uint8_t *)(uintptr_t)ADDR_PHOTO_STYLE;
    /* 仅 V-Log(0x0A)/HLG(0x0B)。注意：0x1E..0x27 实为主预设格调(生动/自然/平坦/单色…)，不能放行 */
    int style_ok = s_all_styles || (photo_style == 0x0Au) || (photo_style == 0x0Bu);
    /* 已登记基准格调但当前照片格调不一致：本次拍摄临时禁止套用 LUT */
    if (s_mode >= 1 && (uint32_t)s_mode <= s_catalog_cnt) {
        uint8_t b = s_catalog[s_mode - 1].base;
        if (b != 0u && !base_matches(b))
            style_ok = 0;
    }
    if (!style_ok)
        do_lut = 0;

    if (!do_lut && !do_stamp) {
        uint8_t st = (!s_enabled || !s_lut_ready || s_strength <= 0) ? 1u : 2u;
        s_prev[prev_idx].y_va = 0u;
        rec->status = st;
        s_last_skip = (uint32_t)st;
        s_st_cnt[st]++;
        s_diag_wr++;
        return;
    }

    /* Filter: semi-planar Y+CbCr (packed==0), 主图 + 内嵌预览/缩略图。
     * 允许“行抽样估算帧”（y_stride = k*nat_stride，k=2..8，实测 4272x800 / ys=13056）：
     * 它是码率控制的第一遍，必须与最终整帧按行相位配合烘焙，否则规划与实际内容不一致
     * 会导致 JPEG 截断。
     * 1920x1080 MPF 预览与 160x120 EXIF 缩略图同样写进 JPEG：相机回放优先显示它们，
     * 若跳过则回放看起来“没套 LUT”（文件主图却是套过的），故一并烘焙。 */
    if (packed != 0u || w < 128u || w > 8192u || (w & 1u) ||
        h < 96u || h > 6144u || (fmt_48 == 0u && (h & 1u)) || w * h < 12000u ||
        y_stride < w || y_stride > 32768u ||
        c_stride < w || c_stride > 32768u) {
        s_prev[prev_idx].y_va = 0u;
        rec->status = 3u;
        s_last_skip = 3u;
        s_st_cnt[3u]++;
        s_diag_wr++;
        return;
    }

    uint32_t nat_stride = (w + 127u) & ~127u;
    int      decimated  = (y_stride >= 2u * nat_stride && c_stride >= 2u * nat_stride);
    int      is_est     = hw_is_est || decimated;

    uint32_t bake_h   = h;
    uint32_t c_h      = (fmt_48 != 0u) ? bake_h : (bake_h >> 1);
    uint32_t row_span = (w + 31u) & ~31u;
    uint32_t y_bytes  = (bake_h - 1u) * y_stride + row_span;
    uint32_t c_bytes  = (c_h - 1u) * c_stride + row_span;
    int y_cached = 0, c_cached = 0;
    uint32_t y_va = cdu_addr_to_cpu_va(y_addr, y_bytes, &y_cached);
    uint32_t c_va = cdu_addr_to_cpu_va(c_addr, c_bytes, &c_cached);

    /* 抽样估算帧高度可能按 8 行 MCU 向上取整而越过紧排的 C 平面：按 C 平面起点夹紧 */
    if (y_va != 0u && c_va != 0u && decimated && fmt_48 != 0u &&
        y_va < c_va && y_va + y_bytes > c_va && c_va > y_va + row_span) {
        uint32_t max_rows = ((c_va - y_va - row_span) / y_stride) + 1u;
        if (max_rows < bake_h && max_rows >= 512u && (bake_h - max_rows) <= 16u) {
            bake_h  = max_rows;
            c_h     = bake_h;
            y_bytes = (bake_h - 1u) * y_stride + row_span;
            c_bytes = (c_h - 1u) * c_stride + row_span;
        }
    }

    rec->y_va   = y_va;
    rec->cached = (uint8_t)((y_cached ? 1u : 0u) | (c_cached ? 2u : 0u));

    if (y_va == 0u || c_va == 0u ||
        !(y_va + y_bytes <= c_va || c_va + c_bytes <= y_va)) {
        s_prev[prev_idx].y_va = 0u;
        rec->status = 4u;
        s_last_skip = 4u;
        s_st_cnt[4u]++;
        s_diag_wr++;
        return;
    }

    /* 【白底/灰底诊断】在“任何处理之前”采样 Y 平面的 4 行（0 / 1/3 / 2/3 / 末行），
     * 列取 w/2 并对齐 64B。若照片底部大片纯灰（sd=0），这里能直接判定灰是
     * “进入钩子时就已是灰”（采集未写完/缓冲初始化）还是“被我们写坏”。
     * 注意：该采样必须在 ch!=0 提前返回之前执行，才能对比两遍编码的缓冲状态。 */
    {
        uint32_t scol = (w >> 1) & ~63u;
        const uint32_t rr[4] = { 0u, bake_h / 3u, (bake_h * 2u) / 3u, bake_h - 1u };
        uint32_t s4 = 0u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t a = y_va + rr[k] * y_stride + scol;
            if (y_cached) s_api->dcache_clean_inv(a, 64u);
            s4 |= (uint32_t)(*(const volatile uint8_t *)(uintptr_t)a) << (k * 8u);
        }
        rec->y_smp = s4;
        rec->y_smp0 = s4;
    }

    rec->wait_ms = 0u;

    /* 【采集就绪等待】若底部三行共 24 个采样点仍全部等于 0x80（相机的中性填充值），
     * 说明这一帧的读出/写入还没结束。此时必须让出 CPU 让其跑完，否则会把
     * “下半张空白底”原样编进 JPEG——实拍表现就是照片下半截整片纯灰、断在半途。
     * 让出后重新采样，日志 wsmp→ysmp 的差异可确认等待是否真的生效。 */
    {
        rtos_tslp_tsk_fn fn_tslp = (rtos_tslp_tsk_fn)(uintptr_t)FN_TSLP_TSK;
        uint32_t waited = 0u;
        for (;;) {
            const uint32_t rr3[3] = { bake_h - 1u, (bake_h * 15u) / 16u, (bake_h * 7u) / 8u };
            int any = 0;
            for (uint32_t r = 0u; r < 3u && !any; ++r) {
                uint32_t base = y_va + rr3[r] * y_stride;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    uint32_t a = base + (((w * (2u * k + 1u)) / 16u) & ~63u);
                    if (y_cached) s_api->dcache_clean_inv(a, 64u);
                    if (*(const volatile uint8_t *)(uintptr_t)a != 0x80u) { any = 1; break; }
                }
            }
            if (any || waited >= 150u) break;
            (void)fn_tslp(1); /* 让出 1ms，给采集/缓存回写任务时间片 */
            waited++;
        }
        rec->wait_ms = (uint16_t)waited;
        {
            uint32_t scol = (w >> 1) & ~63u;
            const uint32_t rr[4] = { 0u, bake_h / 3u, (bake_h * 2u) / 3u, bake_h - 1u };
            uint32_t s4 = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t a = y_va + rr[k] * y_stride + scol;
                if (y_cached) s_api->dcache_clean_inv(a, 64u);
                s4 |= (uint32_t)(*(const volatile uint8_t *)(uintptr_t)a) << (k * 8u);
            }
            rec->y_smp = s4;
        }
    }

    /* Capture first 4 raw Y & C bytes (invalidate 1 line first if cached) */
    if (y_cached) s_api->dcache_clean_inv(y_va, 32u);
    if (c_cached) s_api->dcache_clean_inv(c_va, 32u);
    __asm__ volatile("dsb sy" ::: "memory");
    rec->y_sample = *(const volatile uint32_t *)(uintptr_t)y_va;
    rec->c_sample = *(const volatile uint32_t *)(uintptr_t)c_va;

    /* 趟次判定：同一块 Y/C 缓冲会被码率控制多次编码，且每次都经过本钩子。
     * 必须保证每条物理行只被烘焙一次：
     *   (a) 完全相同的重试（几何一致且行 0 指纹未变）      -> 跳过 st=5
     *   (b) 已烘焙整帧之后又来一个行抽样回放视图            -> 跳过 st=5
     *   (c) 行抽样估算帧之后的整帧                          -> 只烘剩余行相位 st=6
     * 硬件估算帧出现在上一张已完成整帧之后，说明是复用同一 DRAM 池的新照片，绝不跳过。 */
    uint32_t skip_step    = 0u;
    uint32_t prev_baked_h = 0u;
    int      matched_slot = -1;
    for (uint32_t n = 0u; n < CDU_PREV_SLOTS; ++n) {
        uint32_t m = (prev_idx + n) % CDU_PREV_SLOTS;
        CduPrevState *ps = &s_prev[m];
        if (ps->y_va == 0u || y_va != ps->y_va || c_va != ps->c_va || w != ps->w)
            continue;
        if (hw_is_est && !ps->is_est)
            break; /* 整帧编码完成后复用缓冲的新照片 */
        if (ps->cfg_gen != s_cfg_gen)
            break; /* LUT/强度/抖动/日期戳设置已改变 */
        uint32_t cur_fp = sample_row0_fp(y_va, c_va, w, y_cached, c_cached, 1);
        if (cur_fp != ps->row0_fp)
            break; /* ISP DMA 已把新像素写进复用的缓冲 */
        if (h == ps->h && y_stride == ps->ys && c_stride == ps->cs) {
            if (!is_est)
                ps->is_est = 0u;
            rec->status = 5u; /* 同一帧重复趟次，已烘焙 */
            s_st_cnt[5u]++;
            s_diag_wr++;
            return;
        }
        if (!hw_is_est && !ps->is_est &&
            decimation_step(y_stride, c_stride, h, ps->ys, ps->cs, ps->h) != 0u) {
            rec->status = 5u; /* 已烘焙整帧的抽样回放 */
            s_st_cnt[5u]++;
            s_diag_wr++;
            return;
        }
        if (fmt_48 != 0u && !decimated && ps->is_est) {
            uint32_t k = decimation_step(ps->ys, ps->cs, ps->h, y_stride, c_stride, h);
            if (k > 1u) {
                skip_step    = k;
                prev_baked_h = ps->baked_h;
                matched_slot = (int)m;
            }
        }
        break;
    }

    if (decimated && (fmt_48 == 0u || !do_lut || !s_est_prebake)) {
        rec->status = 7u; /* 抽样估算视图，未烘焙 */
        s_last_skip = 7u;
        s_st_cnt[7u]++;
        s_diag_wr++;
        return;
    }

    /* Start s5_prof.h hardware profiling session (1ms RTOS tick @ 0x08AB6394 + PMCCNTR + MMU PAR) */
    static const char *const PROF_NAMES[PROF_PH_CNT] = { "inv", "pix", "cln", "wait", "stmp" };
    S5ProfSession cur_prof;
    s5_prof_begin(&cur_prof, PROF_NAMES, (uint8_t)PROF_PH_CNT, w, bake_h,
                  y_va, (uint32_t)(uintptr_t)s_lut_buf.ycbcr);
    cur_prof.unit_phase_idx = PROF_PH_PIX;
    cur_prof.flags          = (uint8_t)((y_cached ? 1u : 0u) | (c_cached ? 2u : 0u));

    /* Apply NEON SIMD 17^3/33^3 Direct-YCbCr tetrahedral LUT (+ optional 3-core SMP & 2x2 Bayer) */
    if (do_lut) {
        rec->grid = s_lut_grid;
        int use_dith = (s_dither != 0);
        if (fmt_48 != 0u && skip_step > 1u) {
            /* (c) 补烘估算帧没覆盖到的行相位 ph=1..k-1，再补 phase0 的尾部行
             * （估算帧可能按 8 行 MCU 向下取整，导致 phase0 缺几行）。 */
            for (uint32_t ph = 1u; ph < skip_step && ph < bake_h; ++ph) {
                uint32_t sub_h = (bake_h - ph + skip_step - 1u) / skip_step;
                apply_lut17_nv16(y_va + ph * y_stride, c_va + ph * c_stride, w, sub_h,
                                 y_stride * skip_step, c_stride * skip_step,
                                 y_cached, c_cached, use_dith, &cur_prof);
            }
            uint32_t ph0_total = (bake_h + skip_step - 1u) / skip_step;
            if (prev_baked_h < ph0_total) {
                uint32_t tail_h  = ph0_total - prev_baked_h;
                uint32_t r_phys0 = prev_baked_h * skip_step;
                apply_lut17_nv16(y_va + r_phys0 * y_stride, c_va + r_phys0 * c_stride,
                                 w, tail_h, y_stride * skip_step, c_stride * skip_step,
                                 y_cached, c_cached, use_dith, &cur_prof);
            }
        } else if (fmt_48 != 0u) {
            apply_lut17_nv16(y_va, c_va, w, bake_h, y_stride, c_stride, y_cached, c_cached, use_dith, &cur_prof);
        } else {
            uint32_t tc0 = s5_prof_cyc();
            apply_lut17_nv12(y_va, c_va, w, bake_h, y_stride, c_stride, y_cached, c_cached, use_dith);
            s5_prof_add_cyc(&cur_prof, PROF_PH_PIX, s5_prof_cyc() - tc0);
        }
    }

    /* Apply Retro 35mm Film Camera Quartz Red Date Stamp AFTER LUT (keeps red glow on B&W too!)
     * 抽样估算帧的几何不是照片几何，绝不盖章；后续整帧会覆盖所有行。 */
    if (do_stamp && !decimated) {
        uint32_t ts0 = s5_prof_cyc();
        apply_quartz_date_stamp(y_va, c_va, w, bake_h, y_stride, c_stride,
                                fmt_48, y_cached, c_cached, (!do_lut || skip_step > 1u));
        s5_prof_add_cyc(&cur_prof, PROF_PH_STMP, s5_prof_cyc() - ts0);
    }
    __asm__ volatile("dsb sy" ::: "memory");

    s5_prof_end(&cur_prof);
    rec->dt_ms = cur_prof.dt_ms;

    /* Preserve the largest still frame (e.g. 6000x4000) so smaller previews (1920x1280) never clobber it */
    if (!decimated && (s_prof.dim_w == 0u || (w * bake_h) >= (s_prof.dim_w * s_prof.dim_h)))
        s5_prof_copy(&s_prof, &cur_prof);

    rec->status = (skip_step > 1u) ? 6u : 0u;
    s_st_cnt[rec->status]++;
    s_diag_wr++;

    /* 记录本次烘焙后的行 0 指纹与已烘行数，供同一帧后续趟次判重/补烘 */
    uint32_t post_fp = sample_row0_fp(y_va, c_va, w, y_cached, c_cached, 0);
    if (matched_slot >= 0 && (uint32_t)matched_slot != prev_idx)
        s_prev[matched_slot].y_va = 0u;
    {
        CduPrevState *ps = &s_prev[prev_idx];
        ps->y_va    = y_va;
        ps->c_va    = c_va;
        ps->w       = w;
        ps->h       = h;
        ps->ys      = y_stride;
        ps->cs      = c_stride;
        ps->row0_fp = post_fp;
        ps->baked_h = bake_h;
        ps->cfg_gen = s_cfg_gen;
        ps->is_est  = (uint8_t)(is_est ? 1u : 0u);
    }

    if (!decimated)
        s_jpg_hits++;
    s_last_skip = 0u;
    s_last_w    = w;
    s_last_h    = h;
}

static uint32_t lut17_cdu_hook_a(void *param) {
    s_calls_a++;
    /* 并发时排队串行处理（绝不直通跳过，否则会漏烘整个趟次） */
    cdu_lock_acquire();
    lut17_cdu_process('A', param);
    cdu_lock_release();
    return s_next_cdu_a ? s_next_cdu_a(param) : 0x12Cu;
}

static uint32_t lut17_cdu_hook_b(void *param) {
    s_calls_b++;
    cdu_lock_acquire();
    lut17_cdu_process('B', param);
    cdu_lock_release();
    return s_next_cdu_b ? s_next_cdu_b(param) : 0x12Cu;
}

static int lut17_lv_style_gate(uint32_t style) {
    int ret = s_next_style ? s_next_style(style) : 0;
    s_gate_n++;
    s_gate_last = style;
    /* 相机用非 V-Log/HLG 格调（含回放/JPEG 解码路径）询问时：立即还原原厂取景槽位，
     * 回放画面只看文件本身，不再叠加我们的取景 LUT；退出回放回到 V-Log 后由
     * sync_liveview_isp() 依据开关状态重新套上。 */
    int base_bad = 0;
    if (s_mode >= 1 && (uint32_t)s_mode <= s_catalog_cnt) {
        uint8_t b = s_catalog[s_mode - 1].base;
        if (b != 0u && !base_matches(b))
            base_bad = 1;
    }
    if (base_bad || (!s_all_styles && style != 0x0Au && style != 0x0Bu))
        restore_lv_slot();
    else if (s_enabled && s_beef_ready && !s_lv_applied) {
        s_in_pb = 0;          /* 回到 V-Log 取景即视为已退出回放 */
        sync_liveview_isp(); /* 按开关状态重新套上 */
    }
    if (ret == 0 && !base_bad && s_enabled && s_beef_ready) {
        if (s_all_styles || style == 0x0Au || style == 0x0Bu)
            return 1;
    }
    return ret;
}

/* Safe manual diagnostic log writer (strict FAT32 8.3: A:\LUT17.LOG, B:\ fallback).
 * NEVER called inside eglSwapBuffers / format_status! Only via explicit button click. */
static int flush_diag_log(void) {
    if (!s_api)
        return -1;
    uint32_t pos = 0u;
    const uint32_t cap = (uint32_t)sizeof(s_log_buf);
    str_append(s_log_buf, &pos, cap, "=== LUT17 CDU JPEG Hook + Profiler Log ===\r\n");
    str_append(s_log_buf, &pos, cap, "hooks: A=");
    str_append_u32(s_log_buf, &pos, cap, s_id_cdu_a != S5_HOOK_INVALID_ID ? 1u : 0u);
    str_append(s_log_buf, &pos, cap, " B=");
    str_append_u32(s_log_buf, &pos, cap, s_id_cdu_b != S5_HOOK_INVALID_ID ? 1u : 0u);
    str_append(s_log_buf, &pos, cap, "  calls: A=");
    str_append_u32(s_log_buf, &pos, cap, s_calls_a);
    str_append(s_log_buf, &pos, cap, " B=");
    str_append_u32(s_log_buf, &pos, cap, s_calls_b);
    str_append(s_log_buf, &pos, cap, " baked=");
    str_append_u32(s_log_buf, &pos, cap, s_jpg_hits);
    str_append(s_log_buf, &pos, cap, " grid=");
    str_append_u32(s_log_buf, &pos, cap, (uint32_t)s_lut_grid);
    str_append(s_log_buf, &pos, cap, " lut=");
    str_append(s_log_buf, &pos, cap, s_active_title);
    str_append(s_log_buf, &pos, cap, "\r\n");

    str_append(s_log_buf, &pos, cap, "smp: en=");
    str_append_u32(s_log_buf, &pos, cap, s_smp_en ? 1u : 0u);
    str_append(s_log_buf, &pos, cap, " st=");
    str_append_u32(s_log_buf, &pos, cap, (uint32_t)s_smp_state);
    str_append(s_log_buf, &pos, cap, " wk=");
    str_append_u32(s_log_buf, &pos, cap, (uint32_t)s_smp_workers);
    str_append(s_log_buf, &pos, cap, " tid=");
    str_append_i32(s_log_buf, &pos, cap, s_w_tid[0]);
    str_append(s_log_buf, &pos, cap, ",");
    str_append_i32(s_log_buf, &pos, cap, s_w_tid[1]);
    str_append(s_log_buf, &pos, cap, " aff=");
    str_append_u32(s_log_buf, &pos, cap, s_w_aff[0]);
    str_append(s_log_buf, &pos, cap, ",");
    str_append_u32(s_log_buf, &pos, cap, s_w_aff[1]);
    str_append(s_log_buf, &pos, cap, " pri=");
    str_append_u32(s_log_buf, &pos, cap, s_w_pri);
    str_append(s_log_buf, &pos, cap, " rc=");
    for (uint32_t i = 0u; i < 6u; ++i) {
        if (i > 0u) str_append(s_log_buf, &pos, cap, ",");
        str_append_i32(s_log_buf, &pos, cap, s_w_rc[i]);
    }
    str_append(s_log_buf, &pos, cap, "\r\n");

    /* 照片处理耗时汇总：只统计真正执行过 LUT/图章的编码帧（status==0），
     * dt 为 hook 进入->返回的墙钟时间（1ms RTOS tick），用于判断单张照片卡顿时长。 */
    {
        uint32_t total0 = s_diag_wr;
        uint32_t start0 = (total0 > DIAG_RING_MAX) ? (total0 - DIAG_RING_MAX) : 0u;
        uint32_t n = 0u, sum = 0u, mx = 0u, last = 0u;
        for (uint32_t idx = start0; idx < total0; ++idx) {
            const Lut17DiagRec *r = &s_diag_ring[idx % DIAG_RING_MAX];
            if (r->status != 0u) continue;
            n++;
            sum += r->dt_ms;
            if (r->dt_ms > mx) mx = r->dt_ms;
            last = r->dt_ms;
        }
        str_append(s_log_buf, &pos, cap, "photo: frames=");
        str_append_u32(s_log_buf, &pos, cap, n);
        str_append(s_log_buf, &pos, cap, " avg=");
        str_append_u32(s_log_buf, &pos, cap, n ? (sum / n) : 0u);
        str_append(s_log_buf, &pos, cap, "ms max=");
        str_append_u32(s_log_buf, &pos, cap, mx);
        str_append(s_log_buf, &pos, cap, "ms last=");
        str_append_u32(s_log_buf, &pos, cap, last);
        str_append(s_log_buf, &pos, cap, "ms (hook wall clock, 1ms tick)\r\n");
        /* 各结束路径累计（判断“灰片/漏渲染”到底走的是哪条分支） */
        str_append(s_log_buf, &pos, cap, "stat: ok=");
        str_append_u32(s_log_buf, &pos, cap, s_st_cnt[0]);
        str_append(s_log_buf, &pos, cap, " off=");
        str_append_u32(s_log_buf, &pos, cap, s_st_cnt[1]);
        str_append(s_log_buf, &pos, cap, " style=");
        str_append_u32(s_log_buf, &pos, cap, s_st_cnt[2]);
        str_append(s_log_buf, &pos, cap, " fmt=");
        str_append_u32(s_log_buf, &pos, cap, s_st_cnt[3]);
        str_append(s_log_buf, &pos, cap, " addr=");
        str_append_u32(s_log_buf, &pos, cap, s_st_cnt[4]);
        str_append(s_log_buf, &pos, cap, " dup=");
        str_append_u32(s_log_buf, &pos, cap, s_st_cnt[5]);
        str_append(s_log_buf, &pos, cap, " part=");
        str_append_u32(s_log_buf, &pos, cap, s_st_cnt[6]);
        str_append(s_log_buf, &pos, cap, " dec=");
        str_append_u32(s_log_buf, &pos, cap, s_st_cnt[7]);
        str_append(s_log_buf, &pos, cap, "\r\n");
    }

    s5_prof_format_report(&s_prof, "par_y", "par_lut", s_log_buf, &pos, cap);

    uint32_t total = s_diag_wr;
    uint32_t start = (total > DIAG_RING_MAX) ? (total - DIAG_RING_MAX) : 0u;
    for (uint32_t idx = start; idx < total; ++idx) {
        const Lut17DiagRec *r = &s_diag_ring[idx % DIAG_RING_MAX];
        char sc[2] = { (char)r->site, '\0' };
        str_append(s_log_buf, &pos, cap, "[");
        str_append_u32(s_log_buf, &pos, cap, idx);
        str_append(s_log_buf, &pos, cap, "] ");
        str_append(s_log_buf, &pos, cap, sc);
        str_append(s_log_buf, &pos, cap, " ch=");
        str_append_u32(s_log_buf, &pos, cap, r->ch);
        str_append(s_log_buf, &pos, cap, " ");
        str_append_u32(s_log_buf, &pos, cap, r->w);
        str_append(s_log_buf, &pos, cap, "x");
        str_append_u32(s_log_buf, &pos, cap, r->h);
        str_append(s_log_buf, &pos, cap, " ys=");
        str_append_u32(s_log_buf, &pos, cap, r->ys);
        str_append(s_log_buf, &pos, cap, " y=");
        str_append_hex32(s_log_buf, &pos, cap, r->y_addr);
        str_append(s_log_buf, &pos, cap, " c=");
        str_append_hex32(s_log_buf, &pos, cap, r->c_addr);
        str_append(s_log_buf, &pos, cap, " f48=");
        str_append_u32(s_log_buf, &pos, cap, r->fmt_48);
        str_append(s_log_buf, &pos, cap, " g=");
        str_append_u32(s_log_buf, &pos, cap, r->grid);
        str_append(s_log_buf, &pos, cap, " st=");
        str_append_u32(s_log_buf, &pos, cap, r->status);
        str_append(s_log_buf, &pos, cap, " dt=");
        str_append_u32(s_log_buf, &pos, cap, r->dt_ms);
        str_append(s_log_buf, &pos, cap, "ms y0=");
        str_append_hex32(s_log_buf, &pos, cap, r->y_sample);
        str_append(s_log_buf, &pos, cap, " c0=");
        str_append_hex32(s_log_buf, &pos, cap, r->c_sample);
        str_append(s_log_buf, &pos, cap, " wsmp=");
        str_append_hex32(s_log_buf, &pos, cap, r->y_smp0);
        str_append(s_log_buf, &pos, cap, " ysmp=");
        str_append_hex32(s_log_buf, &pos, cap, r->y_smp);
        str_append(s_log_buf, &pos, cap, " wt=");
        str_append_u32(s_log_buf, &pos, cap, r->wait_ms);
        str_append(s_log_buf, &pos, cap, "\r\n");
    }

    /* 实时LUT热键联调信息：hook 安装数 / 分发调用数 / 命中数 / 学习样本 */
    str_append(s_log_buf, &pos, cap, "rt: hook=");
    str_append_u32(s_log_buf, &pos, cap, s_dbg_hk_ok);
    str_append(s_log_buf, &pos, cap, " calls=");
    str_append_u32(s_log_buf, &pos, cap, s_dbg_disp);
    str_append(s_log_buf, &pos, cap, " hits=");
    str_append_u32(s_log_buf, &pos, cap, s_dbg_hits);
    str_append(s_log_buf, &pos, cap, " dp=");
    str_append_u32(s_log_buf, &pos, cap, s_dbg_dial_phys);
    str_append(s_log_buf, &pos, cap, " dh=");
    str_append_u32(s_log_buf, &pos, cap, s_dbg_dial_hud);
    str_append(s_log_buf, &pos, cap, " bind=");
    str_append_u32(s_log_buf, &pos, cap, s_dbg_bind);
    str_append(s_log_buf, &pos, cap, " arm=");
    str_append_u32(s_log_buf, &pos, cap, s_rt_arm ? 1u : 0u);
    str_append(s_log_buf, &pos, cap, " cand=");
    str_append_u32(s_log_buf, &pos, cap, s_cand_cnt);
    str_append(s_log_buf, &pos, cap, " w=");
    str_append_i32(s_log_buf, &pos, cap, s_hk_word);
    str_append(s_log_buf, &pos, cap, " m=0x");
    str_append_hex32(s_log_buf, &pos, cap, s_hk_mask);
    str_append(s_log_buf, &pos, cap, "\r\n");
    for (uint32_t i = 0u; i < s_dbg_lrn_n && i < 8u; ++i) {
        str_append(s_log_buf, &pos, cap, "  lrn w=");
        str_append_u32(s_log_buf, &pos, cap, s_dbg_lrn_w[i]);
        str_append(s_log_buf, &pos, cap, " d=0x");
        str_append_hex32(s_log_buf, &pos, cap, s_dbg_lrn_d[i]);
        str_append(s_log_buf, &pos, cap, "\r\n");
    }
    /* 被动按键包捕获：列出所有出现过位/上升沿的 32 位字（用于判定 Fn2 是否在包内） */
    str_append(s_log_buf, &pos, cap, "pkt: calls=");
    str_append_u32(s_log_buf, &pos, cap, s_pkt_calls);
    str_append(s_log_buf, &pos, cap, "\r\n");
    {
        uint32_t dumped = 0u;
        for (uint32_t w = 0u; w < RT_PKT_WORDS && dumped < 16u; ++w) {
            if (s_pkt_seen[w] == 0u && s_pkt_edge[w] == 0u) continue;
            str_append(s_log_buf, &pos, cap, "  pkt w=");
            str_append_u32(s_log_buf, &pos, cap, w);
            str_append(s_log_buf, &pos, cap, " seen=0x");
            str_append_hex32(s_log_buf, &pos, cap, s_pkt_seen[w]);
            str_append(s_log_buf, &pos, cap, " edge=0x");
            str_append_hex32(s_log_buf, &pos, cap, s_pkt_edge[w]);
            str_append(s_log_buf, &pos, cap, "\r\n");
            dumped++;
        }
    }
    /* 逐次原始包快照：每行一次分发调用，格式 K<源> w<字>值…（源 0=MAIN 1=REP 2=ALT 3=DIAL） */
    str_append(s_log_buf, &pos, cap, "snap: n=");
    str_append_u32(s_log_buf, &pos, cap, s_snap_n);
    str_append(s_log_buf, &pos, cap, "\r\n");
    for (uint32_t i = 0u; i < s_snap_n; ++i) {
        str_append(s_log_buf, &pos, cap, "  K");
        str_append_u32(s_log_buf, &pos, cap, (uint32_t)s_snap_src[i]);
        for (uint32_t j = 0u; j < RT_SNAP_WORDS; ++j) {
            str_append(s_log_buf, &pos, cap, " ");
            str_append_u32(s_log_buf, &pos, cap, (uint32_t)k_snap_words[j]);
            str_append(s_log_buf, &pos, cap, ":");
            str_append_hex32(s_log_buf, &pos, cap, s_snap[i][j]);
        }
        str_append(s_log_buf, &pos, cap, "\r\n");
    }
    /* 拨盘完整包序列：每次方向位变化的整包 16 字（仅列非零字），用于找逐格计数位与前后拨盘差异 */
    str_append(s_log_buf, &pos, cap, "dial: n=");
    str_append_u32(s_log_buf, &pos, cap, s_dial_ev_n);
    str_append(s_log_buf, &pos, cap, "\r\n");
    for (uint32_t i = 0u; i < s_dial_ev_n; ++i) {
        str_append(s_log_buf, &pos, cap, "  D");
        str_append_u32(s_log_buf, &pos, cap, i);
        str_append(s_log_buf, &pos, cap, s_dial_ev_vis[i] ? " V" : " -");
        for (uint32_t w = 0u; w < 16u; ++w) {
            if (s_dial_ev[i][w] == 0u) continue;
            str_append(s_log_buf, &pos, cap, " ");
            str_append_u32(s_log_buf, &pos, cap, w);
            str_append(s_log_buf, &pos, cap, "=");
            str_append_hex32(s_log_buf, &pos, cap, s_dial_ev[i][w]);
        }
        str_append(s_log_buf, &pos, cap, "\r\n");
    }
    /* 当前照片格调码：用于确认“标准”等格调的真实取值 */
    {
        uint8_t ps = *(const volatile uint8_t *)(uintptr_t)ADDR_PHOTO_STYLE;
        str_append(s_log_buf, &pos, cap, "style: cur=0x");
        str_append_hex32(s_log_buf, &pos, cap, (uint32_t)ps);
        str_append(s_log_buf, &pos, cap, " all=");
        str_append_u32(s_log_buf, &pos, cap, (uint32_t)s_all_styles);
        str_append(s_log_buf, &pos, cap, "\r\n");
        str_append(s_log_buf, &pos, cap, "gate: n=");
        str_append_u32(s_log_buf, &pos, cap, s_gate_n);
        str_append(s_log_buf, &pos, cap, " last=0x");
        str_append_hex32(s_log_buf, &pos, cap, s_gate_last);
        str_append(s_log_buf, &pos, cap, " lv=");
        str_append_u32(s_log_buf, &pos, cap, (uint32_t)s_lv_applied);
        str_append(s_log_buf, &pos, cap, "\r\n");
    }
    /* 后拨盘逐次序列：每项 1/2 = (pkt0|1|3)>>26，后缀 V=悬浮条开 -=关，按调用顺序 */
    str_append(s_log_buf, &pos, cap, "rseq: n=");
    str_append_u32(s_log_buf, &pos, cap, s_rseq_n);
    str_append(s_log_buf, &pos, cap, " calls=");
    str_append_u32(s_log_buf, &pos, cap, s_rear_calls);
    str_append(s_log_buf, &pos, cap, "\r\n  ");
    for (uint32_t i = 0u; i < s_rseq_n; ++i) {
        str_append_u32(s_log_buf, &pos, cap, (uint32_t)s_rseq_val[i]);
        str_append(s_log_buf, &pos, cap, s_rseq_vis[i] ? "V " : "- ");
    }
    str_append(s_log_buf, &pos, cap, "\r\n");
    /* 软键码序列：每行一次分发，k=键码 down=按下标志（1=按下），用于识别 Fn2 稳定键码 */
    str_append(s_log_buf, &pos, cap, "sk: calls=");
    str_append_u32(s_log_buf, &pos, cap, s_sk_calls);
    str_append(s_log_buf, &pos, cap, " n=");
    str_append_u32(s_log_buf, &pos, cap, s_sk_n);
    str_append(s_log_buf, &pos, cap, "\r\n");
    for (uint32_t i = 0u; i < s_sk_n; ++i) {
        str_append(s_log_buf, &pos, cap, "  k=0x");
        str_append_hex32(s_log_buf, &pos, cap, s_sk_code[i]);
        str_append(s_log_buf, &pos, cap, " down=");
        str_append_u32(s_log_buf, &pos, cap, s_sk_flag[i]);
        str_append(s_log_buf, &pos, cap, "\r\n");
    }

    int rc = s_api->file_write_all("A:\\LUT17.LOG", s_log_buf, pos);
    if (rc != 0)
        rc = s_api->file_write_all("B:\\LUT17.LOG", s_log_buf, pos);
    return rc;
}

/* ============================================================================
 * Declarative DevKit UI Callbacks (Pure-Black Left Rail Control Panel)
 * ============================================================================ */

static const char *const STYLE_LABELS[2] = {
    "仅V-Log/HLG",
    "全部照片格调",
};

static const char *const STAMP_SIZE_LABELS[3] = {
    "小",
    "中",
    "大",
};

static int32_t get_i32(void *ctx) { return *(int32_t *)ctx; }

static void set_enabled(void *ctx, int32_t v) {
    (void)ctx;
    s_enabled = v ? 1 : 0;
    /* 持久化总开关：否则每次开机 s_enabled 复位为 1，关闭状态下取景仍会自动套 LUT */
    if (s_api && s_kv != S5_KV_INVALID_HANDLE)
        (void)s_api->kv_set_i32(s_kv, "enabled", s_enabled);
    sync_liveview_isp();
}

static void set_mode(void *ctx, int32_t v) {
    (void)ctx;
    const int32_t prev = s_mode;
    if (s_catalog_cnt == 0u) {
        v = MODE_OFF;
    } else if (v < 1) {
        v = 1; /* 不再提供“关闭/直通”档位：关闭请用“启用直出LUT”总开关 */
    } else if (v > (int32_t)s_catalog_cnt) {
        v = (int32_t)s_catalog_cnt;
    }
    s_mode = v;
    s_prof.dim_w = 0u; /* refresh profiler snapshot cleanly when switching 17^3 <-> 33^3 */
    apply_current_mode();
    /* 值真正变化才落盘：避免开机 cfg_load 回填同一值造成多余的 SD 写（也会打乱 KV A/B 代次）。
     * 记住本次选择后，下次开机默认沿用同一个 LUT。 */
    if (s_mode != prev && s_api && s_kv != S5_KV_INVALID_HANDLE) {
        (void)s_api->kv_set_i32(s_kv, "lut_mode", s_mode);
        (void)s_api->kv_flush();
    }
    if (s_sd_err != 0u && s_api) {
        if (s_sd_err == 1u)      s_api->ui_toast("S5L 读取失败", 1600u);
        else if (s_sd_err == 2u) s_api->ui_toast("S5L 文件头或大小异常", 1600u);
        else                     s_api->ui_toast("S5L CRC32 校验失败", 1600u);
    }
}

static void format_mode(void *ctx, char *buf, uint32_t max_len) {
    (void)ctx;
    uint32_t pos = 0u;
    if (s_catalog_cnt == 0u) {
        str_copy(buf, "无可用S5L", max_len);
        return;
    }
    uint32_t idx = (uint32_t)((s_mode > 0) ? s_mode : 1);
    if (idx > s_catalog_cnt) idx = s_catalog_cnt;
    str_append_u32(buf, &pos, max_len, idx);
    str_append(buf, &pos, max_len, "/");
    str_append_u32(buf, &pos, max_len, s_catalog_cnt);
    str_append(buf, &pos, max_len, " ");
    if (s_sd_err != 0u) {
        str_append(buf, &pos, max_len, "校验失败:");
        str_append_u32(buf, &pos, max_len, (uint32_t)s_sd_err);
    } else {
        str_append(buf, &pos, max_len, (s_loaded_drv == 0u) ? "A:" : "B:");
        if (s_lut_grid == 33u)
            str_append(buf, &pos, max_len, "[33]");
        str_append(buf, &pos, max_len, s_active_title);
    }
}

static void set_strength(void *ctx, int32_t v) {
    (void)ctx;
    if (v < 0) v = 0;
    if (v > 100) v = 100;
    s_strength = v;
    /* In-place single buffer: reload raw SD table cleanly before blending new strength */
    apply_current_mode();
}

static void set_dither(void *ctx, int32_t v) {
    (void)ctx;
    s_dither = v ? 1 : 0;
    s_cfg_gen++;
}

/* 预烘估算帧开关：关=兼容旧版观感（估算帧不烘，但可能重新出现 JPEG 截断） */
static void set_est_prebake(void *ctx, int32_t v) {
    (void)ctx;
    s_est_prebake = v ? 1 : 0;
    s_cfg_gen++;
    for (uint32_t i = 0u; i < CDU_PREV_SLOTS; ++i)
        s_prev[i].y_va = 0u; /* 作废旧趟次记录，避免切换后误判 */
}

/* 高光中性保护开关：修改后必须从 SD 重新加载 LUT 再重建，避免在已改表上二次叠加 */
static void set_hl_neutral(void *ctx, int32_t v) {
    (void)ctx;
    s_hl_neutral = v ? 1 : 0;
    apply_current_mode();
}

/* 高光保护阈值（输出 Y，越小保护范围越大） */
static void set_hl_thr(void *ctx, int32_t v) {
    (void)ctx;
    if (v < 128) v = 128;
    if (v > 250) v = 250;
    s_hl_thr = v;
    apply_current_mode();
}

/* 暗部中性保护开关：修复“暗光下的白色泛红” */
static void set_sh_neutral(void *ctx, int32_t v) {
    (void)ctx;
    s_sh_neutral = v ? 1 : 0;
    apply_current_mode();
}

/* 暗部保护阈值（输出 Y，越大保护范围越大） */
static void set_sh_thr(void *ctx, int32_t v) {
    (void)ctx;
    if (v < 0) v = 0;
    if (v > 220) v = 220;
    s_sh_thr = v;
    apply_current_mode();
}

static void set_all_styles(void *ctx, int32_t v) {
    (void)ctx;
    s_all_styles = v ? 1 : 0;
    sync_liveview_isp();
}

static void set_stamp_fmt(void *ctx, int32_t v) {
    (void)ctx;
    if (v < 0) v = 0;
    if (v > 6) v = 6;
    s_stamp_fmt = v;
    s_cfg_gen++;
}

static void format_stamp_fmt(void *ctx, char *buf, uint32_t max_len) {
    (void)ctx;
    if (s_stamp_fmt <= 0) {
        str_copy(buf, "关闭", max_len);
        return;
    }
    S5ClockTime clk;
    read_camera_clock(&clk);
    format_stamp_text(s_stamp_fmt, &clk, buf, max_len);
}

static void set_stamp_size(void *ctx, int32_t v) {
    (void)ctx;
    if (v < 0) v = 0;
    if (v > 2) v = 2;
    s_stamp_size = v;
    s_cfg_gen++;
}

static void set_smp_en(void *ctx, int32_t v) {
    (void)ctx;
    s_smp_en = v ? 1 : 0;
    s_prof.dim_w = 0u; /* reset cached profiler snapshot for clean A/B comparison */
}

static void on_export_log(void *ctx) {
    (void)ctx;
    if (!s_api) return;
    if (flush_diag_log() == 0)
        s_api->ui_toast("已保存 LUT17.LOG", 1600u);
    else
        s_api->ui_toast("LUT17.LOG 写入失败", 1600u);
}

static void format_status(void *ctx, char *buf, uint32_t max_len) {
    (void)ctx;
    uint32_t pos = 0u;
    uint32_t tot = s_calls_a + s_calls_b;
    if (s_id_cdu_a == S5_HOOK_INVALID_ID && s_id_cdu_b == S5_HOOK_INVALID_ID) {
        str_append(buf, &pos, max_len, "CDU挂钩失败");
    } else if ((!s_enabled || !s_lut_ready) && s_stamp_fmt == 0) {
        str_append(buf, &pos, max_len, "CDU待机");
    } else if (s_jpg_hits > 0u) {
        str_append(buf, &pos, max_len, "已烘:");
        str_append_u32(buf, &pos, max_len, s_jpg_hits);
        if (s_prof.dim_w > 0u) {
            S5ProfSummary ps;
            s5_prof_summarize(&s_prof, &ps);
            str_append(buf, &pos, max_len, "(");
            str_append_u32(buf, &pos, max_len, (uint32_t)s_lut_grid);
            str_append(buf, &pos, max_len, ") ");
            str_append_u32(buf, &pos, max_len, s_prof.dt_ms);
            str_append(buf, &pos, max_len, "ms ");
            str_append_u32(buf, &pos, max_len, ps.active_cores);
            str_append(buf, &pos, max_len, "核");
        } else {
            str_append(buf, &pos, max_len, " ");
            str_append_u32(buf, &pos, max_len, s_last_w);
            str_append(buf, &pos, max_len, "x");
            str_append_u32(buf, &pos, max_len, s_last_h);
        }
    } else if (tot > 0u) {
        str_append(buf, &pos, max_len, "调:");
        str_append_u32(buf, &pos, max_len, tot);
        str_append(buf, &pos, max_len, " 跳:");
        str_append_u32(buf, &pos, max_len, s_last_skip);
    } else {
        str_append(buf, &pos, max_len, "CDU:");
        if (s_id_cdu_a != S5_HOOK_INVALID_ID) str_append(buf, &pos, max_len, "A");
        if (s_id_cdu_b != S5_HOOK_INVALID_ID) str_append(buf, &pos, max_len, "B");
        str_append(buf, &pos, max_len, " 拍:0张");
    }
}

/* ============================================================================
 * 实时LUT取景悬浮条（Fn2 物理键直挂，纯 SD 插件实现，零 NAND 写入）
 *   - 触发：在 4 路物理按键分发入口尾插 Hook，学习并匹配 Fn2 的原始按键位
 *   - 显示：ui_register_hud 取景叠加（顶部 ◀ 名称 ▶ + 底部软键提示）
 *   - 交互：拨盘/左右切换、SET 确认、DISP 对比、MENU 进入 Luminol 设置
 * ============================================================================ */

typedef void (*phys_disp_fn)(const uint32_t *pkt);

static phys_disp_fn s_next_disp[4] = { 0, 0, 0, 0 };
static S5HookId     s_id_disp[4]   = { S5_HOOK_INVALID_ID, S5_HOOK_INVALID_ID,
                                       S5_HOOK_INVALID_ID, S5_HOOK_INVALID_ID };

/* 标准导航键位掩码：学习热键时排除，避免把方向键/拨盘误当成 Fn2 */
static uint32_t rt_std_mask(uint32_t w) {
    if (w == 1u || w == 2u)  return 0x0C0020FFu;
    if (w == 5u)             return 0x002040FFu;
    if (w == 9u || w == 10u) return 0x000003FFu;
    return 0u;
}

/* 确认当前 LUT 的基准照片格调，写入 SD 查找表（BASE.TXT） */
static void rt_pick_confirm(void) {
    if (s_mode >= 1 && (uint32_t)s_mode <= s_catalog_cnt) {
        s_catalog[s_mode - 1].base = (uint8_t)s_pick_val;
        base_save_table();
        if (s_api) s_api->ui_toast("格调已保存", 1200u);
    }
    s_rt_pick = 0;
    if (s_api) s_api->ui_invalidate();
}

/* 生成悬浮条标题文本：「< 序号/总数 名称 >」 */
static void rt_build_title(char *buf, uint32_t cap) {
    uint32_t pos = 0u;
    if (cap == 0u) return;
    buf[0] = '\0';
    str_append(buf, &pos, cap, "< ");
    if (s_mode == MODE_OFF) {
        str_append(buf, &pos, cap, "关闭");
    } else {
        str_append_u32(buf, &pos, cap, (uint32_t)s_mode);
        str_append(buf, &pos, cap, "/");
        str_append_u32(buf, &pos, cap, s_catalog_cnt);
        str_append(buf, &pos, cap, " ");
        uint8_t cur_base = 0u;
        if (s_mode >= 1 && (uint32_t)s_mode <= s_catalog_cnt)
            cur_base = s_catalog[s_mode - 1].base;
        if (cur_base != 0u) {
            str_append(buf, &pos, cap, base_name(cur_base));
            str_append(buf, &pos, cap, " ");
        }
        str_append(buf, &pos, cap, s_active_title);
        if (cur_base != 0u && !base_matches(cur_base))
            str_append(buf, &pos, cap, " [禁止]");
    }
    if (s_rt_bypass) str_append(buf, &pos, cap, " (对比)");
    str_append(buf, &pos, cap, " >");
}

/* 拨盘/左右切换：只在 1..总数 之间循环（关闭请用“启用直出LUT”总开关） */
static void rt_step(int32_t d) {
    if (s_catalog_cnt == 0u) return;
    int32_t n = (int32_t)s_catalog_cnt;
    int32_t v = s_mode + d;
    if (v < 1)     v = n;
    if (v > n)     v = 1;
    set_mode(0, v);
    s_rt_pick = 0; /* 切换 LUT 后回到普通显示，基准格调在按 SET 确认时再询问 */
    if (s_api) s_api->ui_invalidate();
}

/* 打开悬浮条：打开期间强制取景实时套用 LUT（不改用户持久配置） */
static void rt_open(void) {
    if (!s_api || s_hud == S5_UI_INVALID_HANDLE) return;
    if (s_in_pb) return; /* 回放期间不弹悬浮条 */
    /* LUT 直出已关闭时不允许弹出悬浮条（Fn2 不再生效） */
    if (!s_enabled) {
        s_api->ui_toast("LUT 直出已关闭", 1200u);
        return;
    }
    if (s_catalog_cnt == 0u) {
        s_api->ui_toast("LUT 目录为空", 1200u);
        return;
    }
    if (s_rt_visible) return;
    s_rt_visible = 1;
    s_rt_bypass  = 0;
    /* 打开时只显示当前 LUT；仅在用户按 SET 确认时，若未登记基准格调才进入选择态 */
    s_rt_pick  = 0;
    s_pick_val = 1;
    /* 丢弃打开前的陈旧触摸事件，避免一打开就误切换 */
    s_tch_t      = *(volatile uint32_t *)(uintptr_t)(LUT17_TOUCH_STATE + LUT17_TOUCH_OFF_T);
    s_tch_side   = 0;
    s_tch_x      = -1;
    s_tch_y      = -1;
    s_tch_fire_t = s_tch_t;
    (void)s_api->ui_set_hud_visible(s_hud, 1);
    sync_liveview_isp();
    s_api->ui_invalidate();
}

/* 关闭悬浮条：恢复用户原有 lv_sync 配置与原槽位指针 */
static void rt_close(void) {
    if (!s_api || s_hud == S5_UI_INVALID_HANDLE) return;
    if (!s_rt_visible) return;
    s_rt_visible = 0;
    s_rt_bypass  = 0;
    s_rt_pick    = 0;
    (void)s_api->ui_set_hud_visible(s_hud, 0);
    sync_liveview_isp();
    s_api->ui_invalidate();
}

/* 触摸轮询：仅在悬浮条可见时，把落在左/右箭头命中区的“新触摸事件”转成一次切换。
 * 固件没有独立“按下”标志，这里用“事件时间戳变化 + 坐标变化”做沿检测，只读不拦截。 */
static void rt_touch_poll(void) {
    if (s_rt_arrow_w <= 0 || s_rt_arrow_h <= 0) return;
    uint32_t t = *(volatile uint32_t *)(uintptr_t)(LUT17_TOUCH_STATE + LUT17_TOUCH_OFF_T);
    int32_t  x = (int32_t)*(volatile int32_t *)(uintptr_t)(LUT17_TOUCH_STATE + LUT17_TOUCH_OFF_X);
    int32_t  y = (int32_t)*(volatile int32_t *)(uintptr_t)(LUT17_TOUCH_STATE + LUT17_TOUCH_OFF_Y);
    if (t == s_tch_fire_t) return;                    /* 没有新事件 */
    int moved = (x != s_tch_x) || (y != s_tch_y);
    s_tch_t = t;
    s_tch_x = x;
    s_tch_y = y;
    int32_t side = 0;
    if (y >= s_rt_arrow_y && y < s_rt_arrow_y + s_rt_arrow_h) {
        if (x >= s_rt_arrow_lx && x < s_rt_arrow_lx + s_rt_arrow_w)      side = 1;
        else if (x >= s_rt_arrow_rx && x < s_rt_arrow_rx + s_rt_arrow_w) side = 2;
    }
    if (side == 0) { s_tch_side = 0; return; }         /* 区外：不消费，保持原逻辑 */
    /* 同一侧连续事件只在“手指明显移动”后再次触发，避免按住时连跳 */
    if (side == s_tch_side && !moved) { s_tch_fire_t = t; return; }
    s_tch_side   = side;
    s_tch_fire_t = t;
    rt_step(side == 1 ? -1 : 1);
}

/* 用矩形切片拼出实心箭头（ABI 只有矩形接口，没有三角形/路径接口）：
 * 头部按 11 条水平切片逐级收窄形成三角，箭杆一条矩形，红色与名称框一致。 */
static void __attribute__((unused)) rt_draw_arrow(int32_t x0, int32_t y0, int32_t w, int32_t h, int left) {
    int32_t hw = w * 5 / 11;         /* 箭头头部宽度 */
    int32_t sh = h / 3;              /* 箭杆高度 */
    int32_t cy = y0 + (h - sh) / 2;  /* 箭杆纵向居中 */
    const int32_t n = 11;            /* 头部切片数 */
    int32_t sh_h = h / n;
    /* 全部矩形统一走 gfx_fill_rrect（内部按 surf_h 做 Y 翻转，与文字同一坐标系）。
     * 绝不能再用 gfx_rect_rgba8：它底层是裸 vgClear，OpenVG 原点在左下、不做翻转，
     * 会导致“文字在上方、边框跑到下方”，把底部原生界面图标整片盖住。 */
    for (int32_t i = 0; i < n; ++i) {
        int32_t d   = (i < n / 2) ? (n / 2 - i) : (i - n / 2);
        int32_t cut = hw * d / (n / 2);
        int32_t sx  = left ? (x0 + cut) : (x0 + w - hw + cut);
        int32_t sw  = hw - cut;
        if (sw > 0)
            s_api->gfx_fill_rrect(sx, y0 + i * sh_h, sw, sh_h + 1, 0, 0xE01B24FFu);
    }
    if (left) s_api->gfx_fill_rrect(x0 + hw, cy, w - hw, sh, 0, 0xE01B24FFu);
    else      s_api->gfx_fill_rrect(x0,      cy, w - hw, sh, 0, 0xE01B24FFu);
}

/* 取景叠加渲染：顶部信息条 + 底部软键提示（仅内存绘制，不读 SD） */
static void rt_hud_render(void *ctx, int32_t surf_w, int32_t surf_h) {
    (void)ctx;
    if (!s_api || !s_rt_visible) return;

    int32_t vw = (surf_w > 960) ? 960 : surf_w;
    int32_t vh = (surf_h > 640) ? 640 : surf_h;
    char line[96];
    rt_build_title(line, sizeof(line));
    if (s_rt_arm) {
        uint32_t pos = 0u;
        line[0] = '\0';
        str_append(line, &pos, sizeof(line), "连按两次 Fn2 绑定热键");
    } else if (s_rt_pick) {
        uint32_t pos = 0u;
        line[0] = '\0';
        str_append(line, &pos, sizeof(line), "LUT格调: ");
        str_append(line, &pos, sizeof(line), base_name((uint8_t)s_pick_val));
        str_append(line, &pos, sizeof(line), "  (");
        str_append_u32(line, &pos, sizeof(line), (uint32_t)s_pick_val);
        str_append(line, &pos, sizeof(line), "/3)");
    }

    /* 布局参考实机设计稿：中间 LUT 名称框（红色细边 + 黄字）。
     * 左右红色箭头已按用户要求取消，名称框横向铺满整个可用宽度。 */
    int32_t tw  = s_api->gfx_measure_text(S5_UI_STYLE_HUGE, line);
    int32_t bw  = tw + 88;
    if (bw < 380) bw = 380;
    if (bw > vw - 40) bw = vw - 40;
    int32_t bx  = (vw - bw) / 2;
    int32_t by  = 48;    /* 下移，避开取景顶部状态图标 */
    int32_t bh  = 76;    /* 压扁：只留一行高度，减少对取景/原厂图标的覆盖 */

    /* 名称框：真正半透明的内底 + 4px 红色边框（四条细边，不走 vgClear）。 */
    s_api->gfx_fill_rrect(bx, by, bw, bh, 0, 0xC8C8C833u);
    s_api->gfx_fill_rrect(bx, by, bw, 4, 0, 0xE01B24FFu);
    s_api->gfx_fill_rrect(bx, by + bh - 4, bw, 4, 0, 0xE01B24FFu);
    s_api->gfx_fill_rrect(bx, by, 4, bh, 0, 0xE01B24FFu);
    s_api->gfx_fill_rrect(bx + bw - 4, by, 4, bh, 0, 0xE01B24FFu);
    s_api->gfx_draw_text(bx + (bw - tw) / 2, by + (bh - 48) / 2, S5_UI_STYLE_HUGE,
                         S5_UI_COL_YELLOW, line);

    /* 左右红色箭头已取消（用户要求），但保留屏幕左右边缘的触控命中区，
     * 仅在悬浮条可见时生效，用于左右切换 LUT。 */
    {
        s_rt_arrow_lx = 8;
        s_rt_arrow_rx = vw - 120;
        s_rt_arrow_y  = by;
        s_rt_arrow_w  = 112;
        s_rt_arrow_h  = bh;
    }
    rt_touch_poll();

    /* 强度 / 格调不符提示：名称框正下方居中 */
    if (!s_rt_arm && !s_rt_pick) {
        char sl[64];
        uint32_t sp = 0u;
        int mism = 0;
        uint8_t cur_base = 0u;
        if (s_mode >= 1 && (uint32_t)s_mode <= s_catalog_cnt) {
            cur_base = s_catalog[s_mode - 1].base;
            mism = (cur_base != 0u && !base_matches(cur_base)) ? 1 : 0;
        }
        if (cur_base == 0u) {
            /* 该 LUT 尚未登记照片格调：提示按 SET 进入选择 */
            str_append(sl, &sp, sizeof(sl), "请按SET键选择照片格调");
        } else if (mism) {
            /* 当前照片格调与查找表中登记的基准格调不一致：标识禁止 */
            uint8_t ps = *(const volatile uint8_t *)(uintptr_t)ADDR_PHOTO_STYLE;
            str_append(sl, &sp, sizeof(sl), "照片格调不符 当前");
            {
                const char *cn = style_name(ps);
                if (cn[0] != '\0') {
                    str_append(sl, &sp, sizeof(sl), cn);
                } else {
                    str_append(sl, &sp, sizeof(sl), "0x");
                    str_append_hex32(sl, &sp, sizeof(sl), ps);
                }
            }
            str_append(sl, &sp, sizeof(sl), " 需");
            str_append(sl, &sp, sizeof(sl), base_name(cur_base));
        } else {
            str_append_u32(sl, &sp, sizeof(sl), (uint32_t)s_strength);
            str_append(sl, &sp, sizeof(sl), "%强度");
        }
        int32_t sw2 = s_api->gfx_measure_text(S5_UI_STYLE_LARGE, sl);
        s_api->gfx_draw_text((vw - sw2) / 2, by + bh + 8, S5_UI_STYLE_LARGE,
                             mism ? S5_UI_COL_WHITE : S5_UI_COL_YELLOW, sl);
    }

    /* 底部说明：改成单行（原来两行），横向铺开、整体上移，避开底部原生图标 */
    const char *hint = s_rt_arm
        ? "SET 取消    （先半按进入取景）"
        : (s_rt_pick
            ? "左右 选择格调    SET 确认    返回 取消"
            : "拨盘 强度    DISP 对比    SET 确认");
    int32_t hw3 = s_api->gfx_measure_text(S5_UI_STYLE_LARGE, hint);
    if (hw3 > vw - 24) hw3 = vw - 24;
    s_api->gfx_draw_text((vw - hw3) / 2, vh - 118, S5_UI_STYLE_LARGE, S5_UI_COL_MUTED, hint);
}

/* 悬浮条按键：拨盘/左右切换，SET 确认，DISP 对比（SET 与 MENU 为同一物理键，不再并列提示） */
static int rt_hud_key(void *ctx, uint32_t key) {
    (void)ctx;
    if (!s_rt_visible) return 0;
    /* 基准格调选择态：左右切换 1..3，SET 确认，MENU 取消 */
    if (s_rt_pick) {
        switch (key) {
        case S5_UI_KEY_LEFT:  s_pick_val = (s_pick_val <= 1) ? 3 : s_pick_val - 1; break;
        case S5_UI_KEY_RIGHT: s_pick_val = (s_pick_val >= 3) ? 1 : s_pick_val + 1; break;
        case S5_UI_KEY_SET:
        case S5_UI_KEY_CENTER:
            rt_pick_confirm();
            return 1;
        case S5_UI_KEY_Q_MENU:
            s_rt_pick = 0;   /* 返回键=取消：不写表，退回普通悬浮条显示 */
            break;
        default:
            break;
        }
        if (s_api) s_api->ui_invalidate();
        return 1;
    }
    switch (key) {
    case S5_UI_KEY_DIAL_L:
        ++s_dbg_dial_hud;
        return 0;   /* 不消费：交还原厂（前拨盘光圈等），强度由物理包处理 */
    case S5_UI_KEY_LEFT:
        rt_step(-1);
        return 1;
    case S5_UI_KEY_DIAL_R:
        ++s_dbg_dial_hud;
        return 0;   /* 不消费：交还原厂 */
    case S5_UI_KEY_RIGHT:
        rt_step(1);
        return 1;
    case S5_UI_KEY_SET:
    case S5_UI_KEY_CENTER:
        if (s_rt_arm) {
            s_rt_arm = 0;
            rt_close();
        } else if (s_mode >= 1 && (uint32_t)s_mode <= s_catalog_cnt &&
                   s_catalog[s_mode - 1].base == 0u) {
            /* 确认当前 LUT 时发现没有基准格调记录：弹出格调选择 */
            s_rt_pick  = 1;
            s_pick_val = 1;
            if (s_api) s_api->ui_invalidate();
        } else {
            rt_close();
        }
        return 1;
    case S5_UI_KEY_DISP:
        s_rt_bypass = s_rt_bypass ? 0 : 1;
        sync_liveview_isp();
        if (s_api) s_api->ui_invalidate();
        return 1;
    case S5_UI_KEY_Q_MENU: {
        S5UiHandle pg = s_page_l1;
        rt_close();
        if (s_api && pg != S5_UI_INVALID_HANDLE) s_api->ui_open(pg);
        return 1;
    }
    default:
        return 1; /* 悬浮条激活期间吞掉其余按键，避免误触原生功能 */
    }
}

/* 保存/读取已学习的热键（KV 持久化到 SD，A/B 双备份） */
static void rt_hk_save(void) {
    if (!s_api || s_kv == S5_KV_INVALID_HANDLE) return;
    (void)s_api->kv_set_i32(s_kv, "hk2_w", s_hk_word);
    (void)s_api->kv_set_u32(s_kv, "hk2_m", s_hk_mask);
    (void)s_api->kv_flush();
}

static void rt_hk_load(const S5CoreApi *api) {
    int32_t  w = -1;
    uint32_t m = 0u;
    if (s_kv == S5_KV_INVALID_HANDLE) return;
    if (api->kv_get_i32(s_kv, "hk2_w", &w) != 0 || w < 0 || w >= (int32_t)RT_PKT_WORDS)
        return;
    if (api->kv_get_u32(s_kv, "hk2_m", &m) != 0 || m == 0u)
        return;
    s_hk_word = w;
    s_hk_mask = m;
}

/* 被动捕获：记录全局位/上升沿，并在规范化签名变化时保存一次原始快照；
 * 只写内存、不消费任何按键。src 为分发来源（0=MAIN 1=REP 2=ALT 3=DIAL）。 */
static void rt_passive_capture(const uint32_t *pkt, uint8_t src) {
    if (!pkt) return;
    ++s_pkt_calls;
    uint32_t prev_play = s_pkt_prev[1] & 0x00000020u; /* pkt[1] bit5 = PLAY(回放) */
    for (uint32_t w = 0u; w < RT_PKT_WORDS; ++w) {
        uint32_t cur  = pkt[w];
        uint32_t edge = cur & ~s_pkt_prev[w];
        s_pkt_prev[w] = cur;
        s_pkt_seen[w] |= cur;
        s_pkt_edge[w] |= edge;
    }
    /* 回放键按下（上升沿）：进入回放→还原原厂取景槽位；退出回放→按开关重新套上。
     * 只在按下瞬间翻转一次，长按重复包不会重复触发。 */
    if ((s_pkt_prev[1] & 0x00000020u) != prev_play && (s_pkt_prev[1] & 0x00000020u)) {
        if (s_lv_applied) {
            /* 进入回放：还原取景槽位并收起悬浮条（Fn2 在回放期间不生效） */
            s_in_pb = 1;
            restore_lv_slot();
            if (s_rt_visible) rt_close();
        } else {
            /* 退出回放：按开关状态重新套上 */
            s_in_pb = 0;
            if (s_enabled && s_beef_ready)
                sync_liveview_isp();
        }
    }
    /* 后拨盘逐次序列：每次带方向位的调用都记录值(1/2)与悬浮条状态，用于判断逐格/方向 */
    if (((pkt[0] | pkt[1] | pkt[3]) & 0x0C000000u) != 0u) {
        ++s_rear_calls;
        if (s_rseq_n < 64u) {
            s_rseq_val[s_rseq_n] = (uint8_t)(((pkt[0] | pkt[1] | pkt[3]) >> 26) & 0x3u);
            s_rseq_vis[s_rseq_n] = s_rt_visible ? 1u : 0u;
            s_rseq_n++;
        }
    }
    /* 拨盘事件完整包记录（含 w12..w15 的逐格计数/差异位），供逐格与前后拨盘区分 */
    if (((pkt[4] | pkt[5] | pkt[7]) != 0u) ||
        (((pkt[0] | pkt[1] | pkt[3]) & 0x0C000000u) != 0u)) {
        int diff = s_dial_last_have ? 0 : 1;
        if (!diff) {
            for (uint32_t w = 0u; w < 16u; ++w)
                if (pkt[w] != s_dial_last[w]) { diff = 1; break; }
        }
        if (diff) {
            if (s_dial_ev_n < RT_DIAL_MAX) {
                for (uint32_t w = 0u; w < 16u; ++w)
                    s_dial_ev[s_dial_ev_n][w] = pkt[w];
                s_dial_ev_vis[s_dial_ev_n] = s_rt_visible ? 1u : 0u;
                s_dial_ev_n++;
            }
            for (uint32_t w = 0u; w < 16u; ++w)
                s_dial_last[w] = pkt[w];
            s_dial_last_have = 1u;
        }
    }
    /* 规范化签名：仅关键低字做 OR，消除“同一键在 w0/w1 与 w3 间切换表示”的差异 */
    uint32_t sig = 0u;
    for (uint32_t j = 0u; j < RT_SNAP_WORDS; ++j)
        sig |= pkt[k_snap_words[j]];
    if (s_sig_have && sig == s_sig_prev) return;   /* 自动重复/等价表示，跳过 */
    s_sig_prev = sig;
    s_sig_have = 1u;
    if (s_snap_n < RT_SNAP_MAX) {
        s_snap_src[s_snap_n] = src;
        for (uint32_t j = 0u; j < RT_SNAP_WORDS; ++j)
            s_snap[s_snap_n][j] = pkt[k_snap_words[j]];
        s_snap_n++;
    }
}

/* 原始按键包处理：学习模式捕获 Fn2；已绑定则上升沿切换悬浮条 */
static int rt_hk_process(const uint32_t *pkt) {
    /* 回放期间：Fn2/拨盘全部让路，不切换 LUT、不弹悬浮条 */
    if (s_in_pb)
        return 0;
    /* LUT 直出关闭：完全让路，Fn2 及拨盘均交还原生绑定（不提示、不消费） */
    if (!s_enabled || s_mode == MODE_OFF) {
        if (s_rt_visible) rt_close();
        s_dial5_prev = pkt[5] & 0x0000000Fu; /* 同步拨盘边沿，避免重新启用时误触发 */
        s_rear_dir = 0u;
        s_rear_cnt = 0u;
        return 0;
    }
    /* 拨盘事件在 pkt[5] 低 4 位，脉冲式（每格置位后归零）。两位一组区分拨盘与方向：
     *   前拨盘 右=0x02 左=0x01（不碰，原生光圈）
     *   顶拨盘 右=0x08 左=0x04（切换 LUT，并消费以压制其原生功能）
     * 后拨盘调强度：其方向位尚未确认，待下阶段按日志绑定。 */
    {
        uint32_t d5   = pkt[5] & 0x0000000Fu;
        uint32_t rise = d5 & ~s_dial5_prev;
        s_dial5_prev = d5;
        if (s_rt_visible && s_rt_pick && rise != 0u) {
            /* 基准格调选择态：拨盘左右切换 1..3 */
            if (rise & 0x08u) {
                s_pick_val = (s_pick_val >= 3) ? 1 : s_pick_val + 1;
                if (s_api) s_api->ui_invalidate();
                return 1;
            }
            if (rise & 0x04u) {
                s_pick_val = (s_pick_val <= 1) ? 3 : s_pick_val - 1;
                if (s_api) s_api->ui_invalidate();
                return 1;
            }
        }
        if (s_rt_visible && rise != 0u) {
            if (rise & 0x08u) { ++s_dbg_dial_phys; rt_step(1);  return 1; }
            if (rise & 0x04u) { ++s_dbg_dial_phys; rt_step(-1); return 1; }
            /* 前拨盘 0x02/0x01：不消费，透传原厂光圈 */
        }
    }

    /* 后拨盘调强度：pkt[0|1|3] bit27=右(2) bit26=左(1)，实测为“保持型+自动重复”连续上报。
     * 悬浮条显示时消费并按调用节流(≈逐格)调强度；关闭时完全透传，保留原厂光圈。 */
    {
        uint32_t r = ((pkt[0] | pkt[1] | pkt[3]) & 0x0C000000u) >> 26; /* 0 无 / 1 左 / 2 右 */
        if (r == 0u) {
            s_rear_dir = 0u;
            s_rear_cnt = 0u;
        } else if (s_rt_visible) {
            int do_step = 0;
            if (r != s_rear_dir) { s_rear_dir = r; s_rear_cnt = 0u; do_step = 1; }
            else if (++s_rear_cnt >= 3u) { s_rear_cnt = 0u; do_step = 1; }
            if (do_step) {
                set_strength(0, s_strength + (r == 2u ? 5 : -5));
                sync_liveview_isp();
                if (s_api) s_api->ui_invalidate();
                ++s_dbg_dial_phys;
            }
            return 1;   /* 消费：悬浮条期间压制后拨盘原生光圈 */
        } else {
            s_rear_dir = r;
            s_rear_cnt = 0u;
        }
    }
    if (s_rt_arm) {
        /* 候选键已松开后，才允许下一次按下计数（避免同一次按键被 4 路分发重复计数） */
        if (s_cand_m != 0u &&
            (s_cand_w >= RT_PKT_WORDS || (pkt[s_cand_w] & s_cand_m) == 0u)) {
            s_cand_held = 0u;
        }
        for (uint32_t w = 0u; w < RT_PKT_WORDS; ++w) {
            uint32_t cur  = pkt[w];
            uint32_t any  = cur & ~s_arm_prev[w];
            uint32_t cand = any & ~rt_std_mask(w);
            s_arm_prev[w] = cur;
            if (any != 0u && s_dbg_lrn_n < 8u) {
                s_dbg_lrn_w[s_dbg_lrn_n] = w;
                s_dbg_lrn_d[s_dbg_lrn_n] = any;
                s_dbg_lrn_n++;
            }
            if (cand != 0u) {
                cand &= (0u - cand); /* 仅取最低位，保证候选稳定 */
                if (w == s_cand_w && cand == s_cand_m) {
                    if (!s_cand_held) {
                        s_cand_held = 1u;
                        ++s_cand_cnt;
                    }
                } else {
                    s_cand_w = w;
                    s_cand_m = cand;
                    s_cand_cnt = 1u;
                    s_cand_held = 1u;
                    if (s_api) s_api->ui_toast("再按一次同一键确认", 1500u);
                }
                if (s_cand_cnt >= 2u) {
                    s_hk_word = (int32_t)s_cand_w;
                    s_hk_mask = s_cand_m;
                    s_hk_prev = s_hk_mask;
                    s_rt_arm  = 0;
                    ++s_dbg_hits;
                    rt_hk_save();
                    if (s_api) s_api->ui_toast("Fn2 热键已绑定", 1500u);
                }
                return 0; /* 学习期间绝不消费按键，保证半按快门/对焦正常 */
            }
        }
        return 0;
    }

    /* Fn2 总开关关闭时，完全不介入：按键原样透传，保留原厂功能 */
    if (!s_fn2_en) return 0;

    /* Fn2 硬绑定：实测 Fn2 独有特征位 = pkt[0]/pkt[1]/pkt[2] 的 bit20 (0x00100000)。
     * 方向键与菜单导航从不置该位，因此在其它按键上不会误触发。
     * 仅在该位上升沿切换悬浮条，并消费该事件以尝试压制原生“水准仪”。 */
    {
        uint32_t cur = (pkt[0] | pkt[1] | pkt[2]) & 0x00100000u;
        if (cur != 0u && s_hk_prev == 0u) {
            s_hk_prev = cur;
            ++s_dbg_hits;
            if (s_rt_visible) rt_close(); else rt_open();
            return 1;
        }
        s_hk_prev = cur;
    }
    return 0;
}

/* 4 路物理分发入口公共处理：命中热键则消费，否则透传原厂 */
static void rt_disp_common(const uint32_t *pkt, phys_disp_fn next, uint8_t src) {
    ++s_dbg_disp;
    rt_passive_capture(pkt, src);        /* 先被动记录，供导出日志判定 Fn2 路径 */
    if (pkt && rt_hk_process(pkt)) return;
    if (next) next(pkt);
}

static void rt_disp_main(const uint32_t *pkt) { rt_disp_common(pkt, s_next_disp[0], 0u); }
static void rt_disp_rep(const uint32_t *pkt)  { rt_disp_common(pkt, s_next_disp[1], 1u); }
static void rt_disp_alt(const uint32_t *pkt)  { rt_disp_common(pkt, s_next_disp[2], 2u); }
static void rt_disp_dial(const uint32_t *pkt) { rt_disp_common(pkt, s_next_disp[3], 3u); }

/* 尾插安装 4 路分发 Hook（失败仅禁用本功能，不影响 LUT 主体） */
/* 软键码捕获：记录 ev[0]/ev[1]，不消费，原样透传（仅诊断，先看清 Fn2 的键码） */
static void rt_soft_key(uint32_t *ev) {
    ++s_sk_calls;
    if (ev && s_sk_n < RT_SK_MAX) {
        s_sk_code[s_sk_n] = ev[0];
        s_sk_flag[s_sk_n] = ev[1];
        s_sk_n++;
    }
    if (s_next_soft_key) s_next_soft_key(ev);
}

static void rt_install_hotkey_hooks(const S5CoreApi *api) {
    int ok = 0;
    if (api->hook_inline(VA_PHYS_DISPATCH_MAIN, (void *)rt_disp_main,
                         &s_id_disp[0], (void **)&s_next_disp[0]) == S5_HOOK_OK) ok++;
    if (api->hook_inline(VA_PHYS_DISPATCH_REP, (void *)rt_disp_rep,
                         &s_id_disp[1], (void **)&s_next_disp[1]) == S5_HOOK_OK) ok++;
    if (api->hook_inline(VA_PHYS_DISPATCH_ALT, (void *)rt_disp_alt,
                         &s_id_disp[2], (void **)&s_next_disp[2]) == S5_HOOK_OK) ok++;
    if (api->hook_inline(VA_PHYS_DISPATCH_DIAL, (void *)rt_disp_dial,
                         &s_id_disp[3], (void **)&s_next_disp[3]) == S5_HOOK_OK) ok++;
    /* 软键码路径（方案A）：独立于物理分发，Hook 独立计数，不影响 ok 判定 */
    api->hook_inline(VA_SOFT_KEY_CALL, (void *)rt_soft_key,
                     &s_id_soft_key, (void **)&s_next_soft_key);
    s_dbg_hk_ok = (uint32_t)ok;
    api->log_str(ok > 0 ? "[lut17] rt-lut hotkey hooks ok\n"
                        : "[lut17] rt-lut hotkey hooks FAILED\n");
}

/* 菜单动作：打开/关闭悬浮条 */
static void on_rt_open(void *ctx) {
    (void)ctx;
    if (s_rt_visible) rt_close(); else rt_open();
}

/* 菜单回调：Fn2 热键总开关（关闭时收起悬浮条并把按键交还原厂） */
static void set_fn2_en(void *ctx, int32_t v) {
    (void)ctx;
    s_fn2_en = v ? 1 : 0;
    if (!s_fn2_en && s_rt_visible) rt_close();
}

/* 菜单动作：清空被动按键捕获并退出面板，便于只按 Fn2 做干净实验 */
static void on_rt_diag_reset(void *ctx) {
    (void)ctx;
    for (uint32_t i = 0u; i < RT_PKT_WORDS; ++i) {
        s_pkt_prev[i] = 0u;
        s_pkt_seen[i] = 0u;
        s_pkt_edge[i] = 0u;
    }
    s_pkt_calls = 0u;
    s_snap_n = 0u;
    s_sig_have = 0u;
    s_sig_prev = 0u;
    s_dial_ev_n = 0u;
    s_dial_last_have = 0u;
    s_dial5_prev = 0u;
    s_rear_dir = 0u;
    s_rear_cnt = 0u;
    s_rseq_n = 0u;
    s_rear_calls = 0u;
    s_sk_calls = 0u;
    s_sk_n = 0u;
    if (s_api) {
        s_api->ui_close(0);   /* 关面板回到取景，避免菜单按键污染捕获 */
        s_api->ui_toast("捕获已清空，请只按 Fn2 三次，再导出日志", 3000u);
    }
}

/* ============================================================================
 * Plugin Entry Point (Mandatory .text.s5_plugin_init)
 * ============================================================================ */

__attribute__((section(".text.s5_plugin_init")))
int s5_plugin_init(const S5CoreApi *api) {
    if (!api || api->abi_major != S5_PLUGIN_ABI_MAJOR)
        return -1;
    s_api = api;

    /* Discover all physically present SD *.S5L files (up to 256, zero missing slots!) */
    scan_sd_luts();
    s_mode = (s_catalog_cnt > 0u) ? 1 : MODE_OFF;

    /* 打开本插件 KV，并恢复“上次使用的 LUT 槽位”（缺失或越界则回落 1） */
    s_kv = api->kv_open_self();
    rt_hk_load(api);
    if (s_catalog_cnt > 0u && s_kv != S5_KV_INVALID_HANDLE) {
        int32_t saved = 1;
        if (api->kv_get_i32(s_kv, "lut_mode", &saved) == S5_KV_OK &&
            saved >= 1 && saved <= (int32_t)s_catalog_cnt)
            s_mode = saved;
    }
    /* 恢复总开关：用户上次关闭时，开机取景/照片都保持关闭，不自动套 LUT */
    if (s_kv != S5_KV_INVALID_HANDLE) {
        int32_t en = 1;
        if (api->kv_get_i32(s_kv, "enabled", &en) == S5_KV_OK)
            s_enabled = en ? 1 : 0;
    }
    apply_current_mode();

    /* Attach Live View style gate BL ONLY at 0x066AE7C4 (never global inline 0x066A07F4!) */
    if (api->hook_bl(VA_LV_STYLE_GATE_CALL, (void *)lut17_lv_style_gate,
                     &s_id_style, (void **)&s_next_style) != S5_HOOK_OK)
        return -2;

    /* Attach CDU Hardware JPEG Encoder Pass-1 hooks in static 03_program (0B PB3 touch!) */
    (void)api->hook_bl(VA_CDU_ENC_CALL_A, (void *)lut17_cdu_hook_a,
                       &s_id_cdu_a, (void **)&s_next_cdu_a);
    (void)api->hook_bl(VA_CDU_ENC_CALL_B, (void *)lut17_cdu_hook_b,
                       &s_id_cdu_b, (void **)&s_next_cdu_b);

    /* Register clean L1-only menu tab ("LUT") — hides L2 rail for wide readable layout */
    S5UiHandle l1 = api->ui_add_l1_tab("LUT", FOURCC_LUT17);
    if (l1 < 0)
        return -3;
    s_page_l1 = l1;

    /* 已在上方打开 KV 并恢复热键，这里不再重复 */

    /* ---- 实时LUT悬浮条：菜单入口 / 热键状态 / 诊断（置于页首便于操作） ---- */
    static const S5UiItemSpec it_rt = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 12u, .kind = S5_UI_ACTION,
        .flags = 0u,
        .label = "实时LUT悬浮条",
        .on_action = on_rt_open,
    };
    static const S5UiItemSpec it_prebake = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 18u, .kind = S5_UI_TOGGLE,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "预烘估算帧",
        .ctx = &s_est_prebake, .get_val = get_i32, .set_val = set_est_prebake,
    };
    static const S5UiItemSpec it_hl = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 19u, .kind = S5_UI_TOGGLE,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "高光中性保护",
        .ctx = &s_hl_neutral, .get_val = get_i32, .set_val = set_hl_neutral,
    };
    static const S5UiItemSpec it_hlthr = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 20u, .kind = S5_UI_INT,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "高光阈值",
        .int_min = 128, .int_max = 250, .int_step = 10, .int_fast_step = 30,
        .ctx = &s_hl_thr, .get_val = get_i32, .set_val = set_hl_thr,
    };
    static const S5UiItemSpec it_sh = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 21u, .kind = S5_UI_TOGGLE,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "暗部中性保护",
        .ctx = &s_sh_neutral, .get_val = get_i32, .set_val = set_sh_neutral,
    };
    static const S5UiItemSpec it_shthr = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 22u, .kind = S5_UI_INT,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "暗部阈值",
        .int_min = 0, .int_max = 220, .int_step = 10, .int_fast_step = 40,
        .ctx = &s_sh_thr, .get_val = get_i32, .set_val = set_sh_thr,
    };
    static const S5UiItemSpec it_diag = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 16u, .kind = S5_UI_ACTION,
        .flags = 0u,
        .label = "按键诊断(清空)",
        .on_action = on_rt_diag_reset,
    };
    static const S5UiItemSpec it_fn2en = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 17u, .kind = S5_UI_TOGGLE,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "启用Fn2按键",
        .ctx = &s_fn2_en, .get_val = get_i32, .set_val = set_fn2_en,
    };
    /* 增强功能项统一注册在原厂主项之后：必须保持“第 0 行=启用直出LUT”，
     * 否则会破坏 QEMU Test 11 以第 0 行为基准的按键断言。 */
    static const S5UiItemSpec it_en = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 1u, .kind = S5_UI_TOGGLE,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "启用直出LUT",
        .ctx = &s_enabled, .get_val = get_i32, .set_val = set_enabled,
    };
    static S5UiItemSpec it_mode = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 2u, .kind = S5_UI_INT,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "LUT槽位",
        .int_min = 1, .int_max = 0, .int_step = 1, .int_fast_step = 1,
        .ctx = &s_mode, .get_val = get_i32, .set_val = set_mode, .format_val = format_mode,
    };
    it_mode.int_min = (s_catalog_cnt > 0u) ? 1 : 0; /* 有 LUT 时不再提供“关闭/直通”档 */
    it_mode.int_max = (int16_t)s_catalog_cnt;
    it_mode.int_fast_step = (s_catalog_cnt >= 20u) ? 10 : 1;
    static const S5UiItemSpec it_str = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 3u, .kind = S5_UI_INT,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "LUT强度",
        .int_min = 0, .int_max = 100, .int_step = 5, .int_fast_step = 20, .int_unit = "%",
        .ctx = &s_strength, .get_val = get_i32, .set_val = set_strength,
    };
    static const S5UiItemSpec it_dith = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 4u, .kind = S5_UI_TOGGLE,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "Bayer防断层",
        .ctx = &s_dither, .get_val = get_i32, .set_val = set_dither,
    };
    static const S5UiItemSpec it_sty = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 5u, .kind = S5_UI_ENUM,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "生效格调",
        .enum_labels = STYLE_LABELS, .enum_count = 2u,
        .ctx = &s_all_styles, .get_val = get_i32, .set_val = set_all_styles,
    };
    static const S5UiItemSpec it_stamp = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 10u, .kind = S5_UI_INT,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON | S5_UI_FLAG_LIVE,
        .refresh_ms = 1000u,
        .label = "时间水印",
        .int_min = 0, .int_max = 6, .int_step = 1, .int_fast_step = 1,
        .ctx = &s_stamp_fmt, .get_val = get_i32, .set_val = set_stamp_fmt,
        .format_val = format_stamp_fmt,
    };
    static const S5UiItemSpec it_stsz = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 11u, .kind = S5_UI_ENUM,
        .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "水印大小",
        .enum_labels = STAMP_SIZE_LABELS, .enum_count = 3u,
        .ctx = &s_stamp_size, .get_val = get_i32, .set_val = set_stamp_size,
    };
    static const S5UiItemSpec it_stat = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 7u, .kind = S5_UI_INFO,
        .flags = S5_UI_FLAG_LIVE, .refresh_ms = 250u,
        .label = "运行状态",
        .format_val = format_status,
    };
    static const S5UiItemSpec it_log = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 8u, .kind = S5_UI_ACTION,
        .flags = 0u,
        .label = "导出诊断日志",
        .on_action = on_export_log,
    };
    static const S5UiItemSpec it_smp = {
        .plugin_fourcc = FOURCC_LUT17, .item_id = 9u, .kind = S5_UI_TOGGLE,
        .flags = S5_UI_FLAG_HIGHLIGHT_ON,
        .label = "多核SMP加速",
        .ctx = &s_smp_en, .get_val = get_i32, .set_val = set_smp_en,
    };

    if (api->ui_register_item(l1, &it_en)    < 0) return -10;
    if (api->ui_register_item(l1, &it_mode)  < 0) return -11;
    if (api->ui_register_item(l1, &it_str)   < 0) return -12;
    if (api->ui_register_item(l1, &it_dith)  < 0) return -13;
    if (api->ui_register_item(l1, &it_sty)   < 0) return -14;
    if (api->ui_register_item(l1, &it_stamp) < 0) return -19;
    if (api->ui_register_item(l1, &it_stsz)  < 0) return -20;
    if (api->ui_register_item(l1, &it_stat)  < 0) return -16;
    if (api->ui_register_item(l1, &it_smp)   < 0) return -18;

    /* 增强功能项（Fn2总开关/悬浮条/诊断）：注册失败仅禁用悬浮条，不影响 LUT 主体 */
    (void)api->ui_register_item(l1, &it_fn2en);
    (void)api->ui_register_item(l1, &it_prebake);
    (void)api->ui_register_item(l1, &it_hl);
    (void)api->ui_register_item(l1, &it_hlthr);
    (void)api->ui_register_item(l1, &it_sh);
    (void)api->ui_register_item(l1, &it_shthr);
    (void)api->ui_register_item(l1, &it_rt);
    (void)api->ui_register_item(l1, &it_diag);
    /* 导出日志置于页面最下方 */
    (void)api->ui_register_item(l1, &it_log);

    /* 注册取景 HUD（仅叠加绘制，不接管取景合成；失败仅禁用悬浮条） */
    static const S5UiHudSpec hud_spec = {
        .plugin_fourcc = FOURCC_LUT17,
        .name = "RTLUT",
        .refresh_ms = 0u,
        .ctx = 0,
        .on_render = rt_hud_render,
        .on_key = rt_hud_key,
    };
    s_hud = api->ui_register_hud(&hud_spec);
    if (s_hud == S5_UI_INVALID_HANDLE)
        api->log_str("[lut17] rt-lut HUD unavailable\n");

    /* 尾插 4 路物理按键分发 Hook（Fn2 触发；失败仅禁用热键） */
    rt_install_hotkey_hooks(api);

    api->log_str("[lut17] initialized (CDU A/B + NEON + 3-Core SMP + PMU Profiler)\n");
    return 0;
}
