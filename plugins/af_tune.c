/* S5_ALLOW_NEON */
/* LUMIX DC-S5 (MC801 V2.90) Video AF-C Anti-Wobble & Micro-Depth Plugin: af_tune.s5p (strict 8.3)
 *
 * Targets Panasonic Video AF-C / State-2 background pulsing (wobbling) via two
 * coordinated, 100% RAM-resident, zero-NAND-patch layers:
 *
 *   Layer 1 — Factory eep_fix RAM Calibration Tuning (0x06300000..0x0631FFFF):
 *     - Scales State-2 Wobble amplitude (0x063058AA/D8, 0x063059E0/E2/E8/EA),
 *       center-shift coefficients (0x063058AC/DA, 0x063059EC/EE), and hardware max
 *       wobble cap (0x063063DE) to break 01010101 limit-cycle pulsing.
 *     - Optional toggle to uncap Video AF Speed +4/+5 plateau (0x06305F7E + 5F60/80/A0).
 *
 *   Layer 2 — State-2 Adaptive Limit-Cycle Wobble Damper (BL hook @ 0x0661148E -> 0x066267B8):
 *     - Covers Video Continuous AF pulsing (drv=4, LENS_CMD 0x1E).
 *     - Detects +0x4A/+0x4B alternating votes or shift sign flips -> exponentially damps
 *       shift -> 0 and amp -> floor; 0-latency release on 3x uni-directional votes.
 *     - Strictly monotonic reduction: NEVER amplifies amp or |shift|.
 *
 * Safety & Lifecycle:
 *   - Verifies 6 eep_fix anchors + exact BL word at 0x0661148E.
 *   - Restores 100% factory eep_fix & removes hooks on dram_sleep (0x0644F9BE) and
 *     DevLink hot-unload (register_deinit + 40ms grace period).
 *   - Zero-FPU, Zero-ARM-BLX, max_stack <= 1024 B, .bss <= 64 KiB.
 */
#include "s5_plugin_abi.h"
#include "s5_prof.h"
#include "s5_depth_weights.h"
#include "s5_microdepth.h"

#define FOURCC_AFTN              0x4E544641u /* "AFTN" */
#define VA_POWER_OFF_DRAM_SLEEP  0x0644F9BEu

/* Verified BL callsites (MC801 V2.90, live-RAM verified) */
#define VA_BL_WOBBLE_CLAMP       0x0661148Eu /* 15 f0 93 f9 : bl #0x66267b8 (State-2 drv=4 wobble) */
#define EXPECTED_BL_WOBBLE       0xF993F015u
#define VA_BL_S2_DECIDE_A        0x0660257Eu /* ff f7 3e fc : bl #0x6601dfe (S2 decider when v_bwd&2 != 0!) */
#define EXPECTED_BL_S2_DECIDE_A  0xFC3EF7FFu
#define VA_BL_S2_DECIDE          0x0660276Au /* ff f7 48 fb : bl #0x6601dfe (S2 decider when v_bwd&2 == 0!) */
#define EXPECTED_BL_S2_DECIDE    0xFB48F7FFu
#define VA_AF_ZONE_COUNT         0x08B30D26u /* u8: 0x08B30D20+6 live active 49-zone count (e.g. 11 in 0x2001) */
#define VA_BL_S4_EXIT_MULTI      0x065FE542u /* ff f7 59 fd : bl #0x65fdff8 (S4 0x2001 exit check) */
#define EXPECTED_BL_S4_MULTI     0xFD59F7FFu
#define VA_BL_S4_EXIT_SINGLE     0x065FE57Eu /* ff f7 3b fd : bl #0x65fdff8 (S4 single/face exit check) */
#define EXPECTED_BL_S4_SINGLE    0xFD3BF7FFu
#define VA_BL_S4_EXIT_TRACK      0x065FE5BCu /* ff f7 1c fd : bl #0x65fdff8 (S4 dd0==1 track exit check) */
#define EXPECTED_BL_S4_TRACK     0xFD1CF7FFu
#define VA_BL_S4_MASTER          0x06606A18u /* f7 f7 52 fc : bl #0x65fe2c0 (S4 master 60Hz tick, ALL AF modes!) */
#define EXPECTED_BL_S4_MASTER    0xFC52F7F7u
#define VA_AF_S4_SUBMODE         0x08B30DD0u /* u8: 0/3 skips 0x065FDFF8 in Video AF-C; 1/2/4/5 runs it */
#define VA_BL_S3_LENS_CMD        0x066115DEu /* ff f7 dc fe : bl #0x661139a (State-3 LENS_CMD 0x1D) */
#define EXPECTED_BL_S3_CMD       0xFEDCF7FFu
#define VA_BL_S3_PEAK_EVAL       0x065FEF2Eu /* 24 f0 21 fc : bl #0x6623774 (State-3 60Hz peak eval) */
#define EXPECTED_BL_S3_PEAK      0xFC21F024u

/* Live firmware AF/Wobble runtime addresses (MC801 V2.90, real-HW verified) */
#define VA_AF_MAIN_STATE         0x08A94940u /* u8: 0=IDLE, 2=WOBBLE, 3=SEARCH/DFD, 4=LOCK */
#define VA_AF_S3_DFD_DONE        0x08A9495Du /* u8: 0x08A94940+0x1D State-3 one-shot DFD query done flag */
#define VA_AF_ACTIVE_ZONE_SM     0x08A9495Eu /* u8: 0x08A94940+0x1E active 49-zone idx (0..48) */
#define VA_AF_LENS_FAR_LIMIT     0x08B25CCCu /* s32: 0x08B25CAC+0x20 live attached lens far limit (0x0665D1FC(0)) */
#define VA_AF_LENS_NEAR_LIMIT    0x08B25CD0u /* s32: 0x08B25CAC+0x24 live attached lens near limit (0x0665D1FC(0xB)) */
#define VA_AF_ACTIVE_ZONE_CTX    0x08B25D2Au /* u8: 0x08B25CAC+0x7E active 49-zone idx (0..48) */
#define VA_AF_DRV_SPD_CACHE      0x08B26200u /* u32: 0x08B25CAC+0x554 cached State-3 motor speed */
#define VA_AF_DFD_TGT1           0x08B26210u /* s32: 0x08B25CAC+0x564 DFD target focus pos */
#define VA_AF_CAM_MS             0x08B26380u /* u32: 0x08B25CAC+0x6D4 1 kHz AF tick counter */
#define VA_AF_49ZONE_BASE        0x08B26450u /* 49 x 0x248 B per-zone contrast (+0x22 HF, +0xB6 LF) */
#define AF_ZONE_STRIDE           0x248u
#define VA_WOBBLE_AMP            0x08B30E10u /* s16: wobble amplitude (steps) */
#define VA_WOBBLE_SHIFT          0x08B30E14u /* s16: wobble center shift (steps) */
#define VA_WOBBLE_VOTE_FWD       0x08B30E5Au /* u8: 8-frame forward vote bitmask (+0x4A) */
#define VA_WOBBLE_VOTE_BWD       0x08B30E5Bu /* u8: 8-frame backward vote bitmask (+0x4B) */
#define VA_WOBBLE_VOTE_HOLD      0x08B30E5Cu /* u8: 8-frame in-focus hold bitmask (+0x4C) */
#define VA_BUS_HALF_SHUTTER      0x090C6094u /* u32: 0x090C5D30+0x364 (0=Video/Standby, !=0=AF-ON/Half) */
#define VA_BUS_DRV_TGT           0x090C60C0u /* s32: 0x090C5D30+0x390 LENS_CMD 0x1D target pos */
#define VA_BUS_DRV_SPD           0x090C60CCu /* u32: 0x090C5D30+0x39C LENS_CMD 0x1D speed (st/s) */
#define VA_BUS_FOCUS_POS         0x090C6134u /* s32: 0x090C5D30+0x404 live lens focus encoder pos */
#define VA_BUS_CDNN_X1           0x090C663Cu /* s32: 0x090C5D30+0x90C live CDNN subject box x1 (320x212) */
#define VA_BUS_CDNN_Y1           0x090C6640u /* s32: 0x090C5D30+0x910 live CDNN subject box y1 */
#define VA_BUS_CDNN_X2           0x090C6644u /* s32: 0x090C5D30+0x914 live CDNN subject box x2 */
#define VA_BUS_CDNN_Y2           0x090C6648u /* s32: 0x090C5D30+0x918 live CDNN subject box y2 */
#define VA_BUS_CDNN_FLAG         0x090C664Du /* u8:  0x090C5D30+0x91D live CDNN subject valid flag */
#define VA_CFG_VID_AF_SPEED      0x090C941Fu /* u8:  0x090C9408+0x17 Video AF Speed idx (0..10 = -5..+5) */

/* eep_fix RAM tuning addresses (0x06300000..0x0631FFFF, cold-boot reloaded from NAND) */
#define VA_EEP_AMP_NORM          0x063058AAu /* stock: 256 */
#define VA_EEP_SHIFT_NORM        0x063058ACu /* stock: 256 */
#define VA_EEP_AMP_TRK           0x063058D8u /* stock: 256 */
#define VA_EEP_SHIFT_TRK         0x063058DAu /* stock: 256 */
#define VA_EEP_AMP_VID_LO        0x063059E0u /* stock: 128 (24/30p) */
#define VA_EEP_AMP_VID_HI        0x063059E2u /* stock: 179 (60p) */
#define VA_EEP_AMP_VID_TRK_LO    0x063059E8u /* stock: 128 */
#define VA_EEP_AMP_VID_TRK_HI    0x063059EAu /* stock: 179 */
#define VA_EEP_SHIFT_VID_LO      0x063059ECu /* stock: 128 */
#define VA_EEP_SHIFT_VID_HI      0x063059EEu /* stock: 179 */
#define VA_EEP_AMP_HW_PCT        0x063063DEu /* stock: 90 (%) */

/* Video AF Speed (-5..+5) override switch & 3 FPS tables */
#define VA_EEP_VID_SPD_OVR       0x06305F7Eu /* u8: 0=ROM default, 1=use RAM tables below */
#define VA_EEP_VID_SPD_T0        0x06305F60u /* 11 x u16: +3/+4/+5 stock = 2200,2200,2200 */
#define VA_EEP_VID_SPD_T1        0x06305F80u /* 11 x u16: +3/+4/+5 stock = 1255,1255,1255 */
#define VA_EEP_VID_SPD_T2        0x06305FA0u /* 11 x u16: +3/+4/+5 stock =  930, 930, 930 */

typedef enum {
    AFT_MODE_OFF      = 0, /* 100% factory stock */
    AFT_MODE_MILD     = 1, /* Gentle reduction, high sensitivity */
    AFT_MODE_BALANCED = 2, /* Iter-1 hand-tuned LI-Hyst-Slew */
    AFT_MODE_CINEMA   = 3, /* Maximum lock stability */
    AFT_MODE_RL       = 4, /* Stage-A Zero-FPU INT8 Tiny-RNN (S2 only, factory eep_fix) */
    AFT_MODE_STAGE_B  = 5, /* Stage-B Dual-Head INT8 RL (S2 + S3 Brake + S4 Lock-Hold) */
    AFT_MODE_COUNT    = 6
} AftMode;

typedef struct {
    uint32_t addr;
    uint16_t stock;
    uint16_t vals[AFT_MODE_COUNT];
} AftU16Entry;

typedef struct {
    uint32_t magic;            /* 0x4E544641 ("AFTN") — inspectable via DevLink mem read */
    uint32_t wobble_calls;     /* State-2 drv=4 hook invocations */
    uint32_t limit_cycle_hits; /* State-2 0101/reversal limit-cycle detections */
    uint32_t damped_frames;    /* State-2 attenuated frames */
    uint32_t fast_releases;    /* State-2 tracking releases */
    int16_t  last_raw_amp;
    int16_t  last_out_amp;
    int16_t  last_raw_shift;
    int16_t  last_out_shift;
    uint8_t  damp_lvl;
    uint8_t  anchors_ok;
    uint8_t  mode;
    uint8_t  damper_on;
    int32_t  last_c_now;       /* Active 49-zone peak contrast (HF + LF) */
    uint16_t last_rl_u0;       /* RL amp gate Q8 [0..256] */
    uint16_t last_rl_u1;       /* RL shift gate Q8 [0..256] */
    uint8_t  last_zone_idx;    /* Peak 49-zone index (0..48) */
    uint8_t  last_video_gate;  /* 1=Video AF-C active, 0=half-shutter/AF-ON bypass */
    uint16_t last_s4_scale_q8; /* Stage-B State-4 lock-band scale Q8 */
    uint32_t s4_band_calls;    /* Stage-B State-4 lock-band widen invocations */
    uint32_t s3_cmd_calls;     /* Stage-B State-3 0x1D drive invocations */
    uint32_t s3_braked_frames; /* Stage-B State-3 anti-overshoot braked frames */
    uint32_t last_s3_raw_spd;  /* Last State-3 factory speed (st/s) */
    uint32_t last_s3_out_spd;  /* Last State-3 modulated speed (st/s) */
    uint32_t s3_peak_calls;    /* Stage-C 60Hz State-3 peak observer calls */
    uint32_t s3_dfd_revives;   /* Stage-C mid-sweep official DFD re-query revivals */
    uint32_t s3_boosted_frames;/* Stage-C certified +3 safe transit boosted frames */
    uint32_t s4_subj_wakes;    /* Stage-C asymmetric Fast-In subject-arrival wakeups */
    uint32_t depth_runs;       /* Stage-D completed 4-slice S5MicroDepthNet inferences */
    uint32_t depth_guides;     /* Stage-D depth-guided S2->S3 launches */
    uint32_t depth_vetoes;     /* Stage-D wrong-way blind-sweep vetoes/reversals saved */
    int32_t  last_depth_du_q8; /* Stage-D last signed normalized du_q8 (+NEAR, -FAR) */
    uint32_t prof_dcache_cyc;  /* PMU cycles: dcache_clean_inv(138KB) */
    uint32_t prof_ds_cyc;      /* PMU cycles: downsample 406x270->96x64 */
    uint32_t prof_sh_cyc;      /* PMU cycles: sharp_8x12 histogram p90 */
    uint32_t prof_s0_cyc;      /* PMU cycles: Slice 0 */
    uint32_t prof_s1_cyc;      /* PMU cycles: Slice 1 */
    uint32_t prof_s2_cyc;      /* PMU cycles: Slice 2 */
    uint32_t prof_s3_cyc;      /* PMU cycles: Slice 3 + finalize */
    uint32_t prof_tot_ms;      /* RTOS 1ms tick elapsed for full 1-shot bench */
    uint32_t prof_y_par;       /* MMU PAR of y_ptr (0x0FF73580 / 0x0FFB7680) */
    uint32_t prof_ws_par;      /* MMU PAR of s_depth_ws (0x10F2xxxx) */
    uint32_t prof_core_id;     /* MPIDR core ID of AF task */
} AftTelemetry;

static AftTelemetry g_aft_telem;

static const S5CoreApi *s_api = 0;
static S5DepthWork *s_depth_ws = 0;
static int32_t s_mode = AFT_MODE_STAGE_B;
static int32_t s_damper_on = 1;
static int32_t s_depth_on = 1;
static int32_t s_speed_uncap = 0;
static int32_t s_s3_launch_abs_du = 256; /* default high -> allow Phase-1 boost when depth inactive */
static uint8_t s_anchors_ok = 0u;
static uint8_t s_applied_eep = 0u;
static uint8_t s_applied_spd = 0u;

static S5HookId s_hk_wobble = -1;
static void (*s_next_wobble)(void) = 0;
static S5HookId s_hk_s2_decide_a = -1;
static uint32_t (*s_next_s2_decide_a)(void) = 0;
static S5HookId s_hk_s2_decide = -1;
static uint32_t (*s_next_s2_decide)(void) = 0;
static S5HookId s_hk_s4_multi = -1;
static uint32_t (*s_next_s4_multi)(uint32_t, uint32_t) = 0;
static S5HookId s_hk_s4_single = -1;
static uint32_t (*s_next_s4_single)(uint32_t, uint32_t) = 0;
static S5HookId s_hk_s4_track = -1;
static uint32_t (*s_next_s4_track)(uint32_t, uint32_t) = 0;
static S5HookId s_hk_s4_master = -1;
static uint32_t (*s_next_s4_master)(void) = 0;
static S5HookId s_hk_s3_cmd = -1;
static void (*s_next_s3_cmd)(uint32_t) = 0;
static S5HookId s_hk_s3_peak = -1;
static uint32_t (*s_next_s3_peak)(uint32_t) = 0;
static S5HookId s_hk_power_off = -1;
static void (*s_next_power_off)(void) = 0;

/* Layer 2 (State-2 Wobble) LI-Hyst-Slew fixed-point Q8 damper state */
typedef struct {
    int16_t  th_lo;
    int16_t  th_hi;
    int16_t  hyst_drop;
    uint16_t soft_init_osc;
    uint16_t osc_beta_q8;
    int16_t  amp_min_pct;
    int16_t  amp_floor;
    int16_t  slew_shift;
} AftDamperCfg;

static const AftDamperCfg k_damper_cfg[AFT_MODE_COUNT] = {
    /* OFF      */ {   0,   1,  0,   0u,   0u, 100,  0,  0 },
    /* MILD     */ {  72, 144, 48, 144u, 128u,  26, 25, 96 },
    /* BALANCED */ { 120, 192, 32, 176u, 128u,  26, 24, 96 },
    /* CINEMA   */ { 136, 208, 24, 192u, 144u,  20, 20, 72 },
    /* RL-A     */ {   0,   1,  0,   0u,   0u, 100,  0,  0 },
    /* RL-B     */ {   0,   1,  0,   0u,   0u, 100,  0,  0 },
};

static uint32_t s_prev_cam_ms = 0u;
static int16_t  s_prev_raw_shift = 0;
static int16_t  s_prev_out_shift = 0;
static int16_t  s_mom = 0;       /* leaky directional momentum [-256..+256] */
static uint16_t s_osc = 0u;      /* oscillation energy [0..256] */
static uint8_t  s_tracking = 0u; /* hysteresis latch: 0=QUIET, 1=TRACKING */
static uint8_t  s_damp_lvl = 0u; /* 0..8 telemetry indicator */

/* Stage-A Zero-FPU INT8 Leaky-RNN (10 -> 12 -> 4, 340 bytes in .rodata)
 * Trained via Domain-Randomized QAT OpenAI-ES (rl_af_trainer.c, Score=84.1/89.6). */
#define RL_N_IN   10
#define RL_N_HID  12
#define RL_N_OUT  4

typedef struct {
    int16_t  h[RL_N_HID];
    int16_t  prev_raw_shift;
    int16_t  prev_out_shift;
    int16_t  last_raw_amp;
    uint32_t prev_ms;
    int32_t  prev_pos;
    int32_t  anchor_pos;
    int32_t  c_prev;
    int32_t  c_ref;
    int32_t  c_ema;
    int32_t  sharp_ema;   /* Q8 spectral sharpness EMA: HF*256/(HF+LF+1) */
    int32_t  glob_ema;    /* Global 49-zone contrast sum EMA for common-mode rejection */
    int32_t  noise_q8;    /* Online adaptive relative jitter EMA [4..96] (1.5%..37.5%) */
    int32_t  last_dfd_tgt;/* Last observed VA_AF_DFD_TGT1 to detect frozen/stale DFD */
    uint32_t dfd_upd_ms;  /* Timestamp when VA_AF_DFD_TGT1 last actually changed */
    uint8_t  dfd_inited;  /* 1=last_dfd_tgt initialized */
    uint8_t  inited;
    uint8_t  prev_zone;
    uint8_t  uni_streak;
    uint8_t  full_amp_cnt;/* consecutive frames with >=75% raw_amp (DFD direction SNR ready) */
    uint8_t  opt_defocus; /* 1=physically confirmed optical defocus (flicker-immune) */
} AftRlState;

static AftRlState s_rl;

static const int8_t k_rl_stage_a_w[340] = {
     1,  3,  0,  1, -4, 10,  4, -1, -2,  5,  6, -1,  2, -4, -7,-10,  0, 11,  0, -5,
    -5,  4, 11, -3, -3,  3,  0, -8, -2, -2, -2, -5,  1, -2,  3,  3, -4,  2, -3, -3,
     2,  2,  0,  1, -3, 17, -1, -7, -3, -8,  2,  1,  1, -1,  6,  9, -3,-13,  1, 12,
    -4,  6, -3,  2,  2,  9, -4, -6, -3,  4,  0,  0, -4, -4,  7, 15, -4, -3, -2,  4,
     3,  3,  7, -1,  5,  2,  8, -6,  7, -6,-10,  0, -1,  1, -1, 16,  2,  1, -8, -2,
    -7,  4, -2,  2, -8,  4,  3, -5, -1,  4,  6,  2,  2, -4, -2, 20, -1, -6,-10,  4,
     4,  0, -4, -2, 10,  5,  0, -1, -6, -3,  6,  4, -1, 10,  0, -3, -7, -7, -5, -9,
    -7, -3, -9, -4,  5, -2,  4, -8,  3, -1,  8,  2,  5, -6,  0,  5,  7, -2, -3,  1,
    -1,  6,  3, -2,  5,  3,  8, -1,  1,-11,  5, -2,  5,  3,  5,  9, -1,  7,  7,  0,
     3, -4,  6, -1,  5, 11,  0,  2, -2, 11,  2,  3,  3, -9,  4,  3, 12,  1,  5,  6,
    -1,  8,  2,  2,  3,-14, -1,  4, -1, 12,  2, -2,  0, -4,  7, -4, -7, -5, -2,  4,
     2, -6,  1,  2, -2,  7,  5, -1, -2, -2, 10,  2,  7,  1,  2, -2, 10,  6,  0,  3,
     1,  2, -4,  4,  5,  4,  5, -2, -7, -6, -1,  4,  1,  1,-10, -1,  5,  2,  0,  5,
     0,  4, 12,  6, -7, -2, -7, -3, -5,-11,-10, -4,  5,  2, -7, -7, -9,  1, 11, -4,
    -1,-10, -4, -6, -6, -3,  4,  4,  7, -2,  8, 13,  9, 17, 13, 10,  3,  5, -1, 12,
     7,-16,  0,  1, 13, 15, 17,  8,  9,  9,  4, 14,  2,  5,  3,  7, -2, -3,  5, -2,
    -6,  1, -5,  5,  5,  2, -6, -4,  2,  5,  2,  0,  1, -1,  2,  6,-33,  8, -7, -2,
};

/* Generalized State-3 / State-4 / S2->S3 closed-loop observer state */
static uint32_t s_s3_prev_ms = 0u;
static uint32_t s_s3_peak_ms = 0u;
static uint32_t s_s3_dfd_try_ms = 0u;
static int32_t  s_s3_dfd_try_pos = 0;
static int32_t  s_s3_start_c = 0;
static int32_t  s_s3_peak_c = 0;
static int32_t  s_s3_prev_c = 0;
static uint8_t  s_s3_climbing = 0u;
static uint8_t  s_s3_post_peak = 0u;
static uint8_t  s_s3_fall_cnt = 0u;
static uint8_t  s_s3_dfd_retries = 0u;
static int8_t   s_s3_init_dir = 0;
static uint8_t  s_s3_reversed = 0u;
static uint32_t s_s4_prev_ms = 0u;
static uint32_t s_s4_breakout_ms = 0u;
static uint8_t  s_s4_subj_wake = 0u;    /* 1=last S4 breakout triggered by new/switched CDNN subject */
static uint8_t  s_s4_had_subj = 0u;     /* 1=CDNN subject was present at S4 lock entry */
static uint8_t  s_s4_subj_in_cnt = 0u;  /* consecutive 60Hz frames of new/shifted CDNN subject */
static int16_t  s_s4_subj_cx = 0;       /* locked CDNN subject center X (320x212) */
static int16_t  s_s4_subj_cy = 0;       /* locked CDNN subject center Y (320x212) */
static uint32_t s_s4_subj_obs_ms = 0xFFFFFFFFu;
static int32_t  s_s4_pre_c = 0;
static int32_t  s_s4_pre_sharp = 0;
static int32_t  s_s4_lock_peak_c = 0;
static int32_t  s_s4_lock_peak_sharp = 0;
static uint32_t s_s4_depth_poll_ms = 0u;
static uint16_t s_rl_quiet_cnt = 0u;
static int32_t  s_s4_lock_glob = 0;
static int32_t  s_s4_noise_q8 = 8;
static uint8_t  s_s4_lock_nact = 0u;
static uint32_t s_s4_obs_ms = 0xFFFFFFFFu;
static int32_t  s_s4_obs_glob = 0;
static int32_t  s_s4_obs_spread = 0; /* max(r_z) - min(r_z) across latched active zones */
static uint8_t  s_s4_obs_nact = 0u;
static uint16_t s_s4_lock_c[49];     /* Latched HF+LF contrast on State-4 entry */
static uint16_t s_s4_lock_sharp[49]; /* Latched Q8 HF/(HF+LF) spectral sharpness */
static uint16_t s_s4_prev_c[49];     /* Previous frame HF+LF for online noise MAD */
static int8_t   s_s4_drop_cnt[49];   /* Signed consecutive same-direction optical-defocus frames */
static uint32_t s_dec_prev_ms = 0u;
static uint32_t s_last_s3_jump_ms = 0u;
static uint8_t  s_dec_last_dir = 0u; /* 4=fwd, 5=bwd */
static uint8_t  s_dec_streak = 0u;   /* consecutive clean unidirectional 4/5 decisions */

static const AftU16Entry k_wobble_eep[] = {
    /* addr                   stock  OFF   MILD  BAL   CINEMA RL-A  RL-B */
    { VA_EEP_AMP_NORM,         256u, { 256u, 180u, 144u, 112u, 256u, 256u } },
    { VA_EEP_SHIFT_NORM,       256u, { 256u, 168u, 128u,  96u, 256u, 256u } },
    { VA_EEP_AMP_TRK,          256u, { 256u, 180u, 144u, 112u, 256u, 256u } },
    { VA_EEP_SHIFT_TRK,        256u, { 256u, 168u, 128u,  96u, 256u, 256u } },
    { VA_EEP_AMP_VID_LO,       128u, { 128u,  96u,  80u,  64u, 128u, 128u } },
    { VA_EEP_AMP_VID_HI,       179u, { 179u, 128u, 104u,  80u, 179u, 179u } },
    { VA_EEP_AMP_VID_TRK_LO,   128u, { 128u,  96u,  80u,  64u, 128u, 128u } },
    { VA_EEP_AMP_VID_TRK_HI,   179u, { 179u, 128u, 104u,  80u, 179u, 179u } },
    { VA_EEP_SHIFT_VID_LO,     128u, { 128u,  96u,  76u,  60u, 128u, 128u } },
    { VA_EEP_SHIFT_VID_HI,     179u, { 179u, 120u,  96u,  72u, 179u, 179u } },
    { VA_EEP_AMP_HW_PCT,        90u, {  90u,  65u,  52u,  40u,  90u,  90u } },
};

typedef struct {
    uint32_t addr;
    uint16_t stock;
    uint16_t uncap;
} AftSpdPatch;

static const AftSpdPatch k_vid_spd_patches[] = {
    { VA_EEP_VID_SPD_T0 + 18u, 2200u, 2800u },
    { VA_EEP_VID_SPD_T0 + 20u, 2200u, 3600u },
    { VA_EEP_VID_SPD_T1 + 18u, 1255u, 1650u },
    { VA_EEP_VID_SPD_T1 + 20u, 1255u, 2100u },
    { VA_EEP_VID_SPD_T2 + 18u,  930u, 1250u },
    { VA_EEP_VID_SPD_T2 + 20u,  930u, 1600u },
};

static inline uint16_t rd16(uint32_t addr) { return *(volatile uint16_t *)addr; }
static inline void     wr16(uint32_t addr, uint16_t v) { *(volatile uint16_t *)addr = v; }
static inline uint8_t  rd8(uint32_t addr)  { return *(volatile uint8_t *)addr; }
static inline void     wr8(uint32_t addr, uint8_t v)  { *(volatile uint8_t *)addr = v; }
static inline uint32_t rd32(uint32_t addr) { return *(volatile uint32_t *)addr; }

static int aft_verify_anchors(void) {
    uint8_t ok = 0u;
    if (rd16(VA_EEP_VID_SPD_T0) == 120u) ok++;
    if (rd16(VA_EEP_VID_SPD_T1) == 85u)  ok++;
    if (rd16(VA_EEP_VID_SPD_T2) == 74u)  ok++;
    if (rd16(0x063058AEu) == 80u)        ok++;
    if (rd16(0x06306200u) == 1u)         ok++;
    if (rd16(0x063066A0u) == 2u)         ok++;
    s_anchors_ok = ok;
    g_aft_telem.anchors_ok = ok;
    return (ok == 6u) ? 1 : 0;
}

static void aft_apply_eep(int32_t mode) {
    if (!s_anchors_ok) return;
    if (mode < 0 || mode >= AFT_MODE_COUNT) mode = AFT_MODE_OFF;
    uint32_t n = (uint32_t)(sizeof(k_wobble_eep) / sizeof(k_wobble_eep[0]));
    for (uint32_t i = 0u; i < n; ++i)
        wr16(k_wobble_eep[i].addr, k_wobble_eep[i].vals[mode]);
    if (s_api) {
        s_api->dcache_clean(0x063058A0u, 0x0180u);
        s_api->dcache_clean(0x063063C0u, 0x0040u);
    }
    s_applied_eep = (mode != AFT_MODE_OFF && mode != AFT_MODE_RL && mode != AFT_MODE_STAGE_B) ? 1u : 0u;
    g_aft_telem.mode = (uint8_t)mode;
}

static void aft_apply_speed_uncap(int enable) {
    if (!s_anchors_ok) return;
    uint32_t n = (uint32_t)(sizeof(k_vid_spd_patches) / sizeof(k_vid_spd_patches[0]));
    if (enable) {
        for (uint32_t i = 0u; i < n; ++i)
            wr16(k_vid_spd_patches[i].addr, k_vid_spd_patches[i].uncap);
        wr8(VA_EEP_VID_SPD_OVR, 1u);
        s_applied_spd = 1u;
    } else {
        wr8(VA_EEP_VID_SPD_OVR, 0u);
        for (uint32_t i = 0u; i < n; ++i)
            wr16(k_vid_spd_patches[i].addr, k_vid_spd_patches[i].stock);
        s_applied_spd = 0u;
    }
    if (s_api)
        s_api->dcache_clean(0x06305F60u, 0x0080u);
}

static void aft_reset_damper_state(void) {
    s_prev_cam_ms = 0u;
    s_prev_raw_shift = 0;
    s_prev_out_shift = 0;
    s_mom = 0;
    s_osc = 0u;
    s_tracking = 0u;
    s_damp_lvl = 0u;
    g_aft_telem.damp_lvl = 0u;
    for (int i = 0; i < RL_N_HID; ++i) s_rl.h[i] = 0;
    s_rl.prev_raw_shift = 0;
    s_rl.prev_out_shift = 0;
    s_rl.last_raw_amp = 100;
    s_rl.prev_ms = 0u;
    s_rl.prev_pos = 0;
    s_rl.anchor_pos = 0;
    s_rl.c_prev = 0;
    s_rl.c_ref = 0;
    s_rl.c_ema = 0;
    s_rl.sharp_ema = 0;
    s_rl.glob_ema = 0;
    s_rl.noise_q8 = 8;
    s_rl.last_dfd_tgt = 0;
    s_rl.dfd_upd_ms = 0u;
    s_rl.dfd_inited = 0u;
    s_rl.inited = 0u;
    s_rl.prev_zone = 0xFFu;
    s_rl.uni_streak = 0u;
    s_rl.full_amp_cnt = 0u;
    s_rl.opt_defocus = 0u;
    s_s3_prev_ms = 0u;
    s_s3_peak_ms = 0u;
    s_s3_dfd_try_ms = 0u;
    s_s3_dfd_try_pos = 0;
    s_s3_start_c = 0;
    s_s3_peak_c = 0;
    s_s3_prev_c = 0;
    s_s3_climbing = 0u;
    s_s3_post_peak = 0u;
    s_s3_fall_cnt = 0u;
    s_s3_dfd_retries = 0u;
    s_s3_init_dir = 0;
    s_s3_reversed = 0u;
    s_s4_prev_ms = 0u;
    s_s4_breakout_ms = 0u;
    s_s4_subj_wake = 0u;
    s_s4_had_subj = 0u;
    s_s4_subj_in_cnt = 0u;
    s_s4_subj_cx = 0;
    s_s4_subj_cy = 0;
    s_s4_subj_obs_ms = 0xFFFFFFFFu;
    s_s4_pre_c = 0;
    s_s4_pre_sharp = 0;
    s_s4_lock_peak_c = 0;
    s_s4_lock_peak_sharp = 0;
    s_s4_depth_poll_ms = 0u;
    s_rl_quiet_cnt = 0u;
    s_s4_lock_glob = 0;
    if (s_depth_ws) {
        s_depth_ws->y_ref_valid  = 0u;
        s_depth_ws->sad_valid    = 0u;
        s_depth_ws->fg_s4_streak = 0u;
        s_depth_ws->roi_sad      = 0;
        s_depth_ws->border_sad   = 0;
    }
    s_s4_noise_q8 = 8;
    s_s4_lock_nact = 0u;
    s_s4_obs_ms = 0xFFFFFFFFu;
    s_s4_obs_glob = 0;
    s_s4_obs_spread = 0;
    s_s4_obs_nact = 0u;
    for (int i = 0; i < 49; ++i) {
        s_s4_lock_c[i] = 0u;
        s_s4_lock_sharp[i] = 0u;
        s_s4_prev_c[i] = 0u;
        s_s4_drop_cnt[i] = 0u;
    }
    s_dec_prev_ms = 0u;
    s_last_s3_jump_ms = 0u;
    s_dec_last_dir = 0u;
    s_dec_streak = 0u;
    s_s3_launch_abs_du = 256;
    if (s_depth_ws && s_depth_ws->ready) {
        s_depth_ws->slice = 4u;
        s_depth_ws->res_valid = 0u;
    }
}

static inline int32_t rl_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline int32_t rl_popcount8(uint8_t x) {
    int32_t c = 0;
    while (x) { c += (int32_t)(x & 1u); x >>= 1; }
    return c;
}

static inline int16_t rl_q8_tanh(int32_t x) {
    if (x >= 512) return 256;
    if (x <= -512) return -256;
    if (x > 128)  return (int16_t)(128 + ((x - 128) / 3));
    if (x < -128) return (int16_t)(-128 + ((x + 128) / 3));
    return (int16_t)x;
}

static inline int32_t rl_q8_sigmoid(int32_t x) {
    return rl_clamp_i32(128 + (x >> 1), 0, 256);
}

static void rl_run_net_i8(const int8_t *w, int16_t h[RL_N_HID],
                          const int16_t x[RL_N_IN], int32_t out_u[RL_N_OUT]) {
    const int8_t *wx   = w;
    const int8_t *wh   = wx + (RL_N_HID * RL_N_IN);
    const int8_t *bh   = wh + (RL_N_HID * RL_N_HID);
    const int8_t *leak = bh + RL_N_HID;
    const int8_t *wo   = leak + RL_N_HID;
    const int8_t *bo   = wo + (RL_N_OUT * RL_N_HID);

    int16_t h_new[RL_N_HID];
    for (int i = 0; i < RL_N_HID; ++i) {
        int32_t acc = ((int32_t)bh[i]) << 2;
        const int8_t *r_wx = wx + i * RL_N_IN;
        const int8_t *r_wh = wh + i * RL_N_HID;
        for (int j = 0; j < RL_N_IN; ++j)
            acc += ((int32_t)r_wx[j] * (int32_t)x[j]) >> 6;
        for (int j = 0; j < RL_N_HID; ++j)
            acc += ((int32_t)r_wh[j] * (int32_t)h[j]) >> 6;
        int16_t cand = rl_q8_tanh(acc);
        int32_t alpha = rl_clamp_i32(128 + (int32_t)leak[i], 24, 240);
        h_new[i] = (int16_t)(((256 - alpha) * (int32_t)h[i] + alpha * (int32_t)cand) >> 8);
    }
    for (int i = 0; i < RL_N_HID; ++i) h[i] = h_new[i];

    for (int k = 0; k < RL_N_OUT; ++k) {
        int32_t acc = ((int32_t)bo[k]) << 2;
        const int8_t *r_wo = wo + k * RL_N_HID;
        for (int i = 0; i < RL_N_HID; ++i)
            acc += ((int32_t)r_wo[i] * (int32_t)h_new[i]) >> 6;
        out_u[k] = rl_q8_sigmoid(acc);
    }
}

static inline int32_t aft_sharp_q8(int32_t hf, int32_t lf) {
    int32_t tot = hf + lf;
    if (tot < 64) return 0;
    return (hf << 8) / (tot + 1);
}

/* Dynamic lens encoder bounds from Panasonic AF runtime (0x0661500C -> 0x0665D1FC).
 * Works across ALL L-Mount primes, zooms, focus-limiter ranges, and inverted encoders. */
static int aft_read_lens_bounds(int32_t *out_lo, int32_t *out_hi,
                                int32_t *out_stroke, int32_t *out_near_sign) {
    int32_t far_lim  = (int32_t)rd32(VA_AF_LENS_FAR_LIMIT);
    int32_t near_lim = (int32_t)rd32(VA_AF_LENS_NEAR_LIMIT);
    int32_t lo = far_lim;
    int32_t hi = near_lim;
    int32_t nsign = 1;
    if (lo > hi) {
        int32_t tmp = lo;
        lo = hi;
        hi = tmp;
        nsign = -1;
    }
    int32_t stroke = hi - lo;
    if (stroke < 200 || stroke > 1048576 || lo < -524288 || hi > 1048576)
        return 0;
    if (out_lo) *out_lo = lo;
    if (out_hi) *out_hi = hi;
    if (out_stroke) *out_stroke = stroke;
    if (out_near_sign) *out_near_sign = nsign;
    return 1;
}

typedef struct {
    int32_t  peak_c;     /* max(HF+LF) across all 49 zones */
    int32_t  peak_hf;    /* HF of peak zone */
    int32_t  peak_sharp; /* Q8 spectral sharpness of peak zone: HF*256/(HF+LF+1) */
    int32_t  glob_c;     /* sum(HF+LF) across all active zones (HF+LF >= 128) */
    uint32_t peak_zbase; /* RAM base address of peak zone */
    uint8_t  peak_z;     /* index of peak zone (0..48) */
    uint8_t  n_active;   /* count of active zones (HF+LF >= 128) */
} AftZoneObs;

/* Single-pass O(n_zones) multi-cue optical observer (<1 us, zero FPU).
 * Strictly scans ONLY Panasonic's live active zones [0..n_zones-1] (0x08B30D26), eliminating
 * stale frozen garbage zones (e.g. zone 27=5590) that previously blinded opt_defocus! */
static void aft_observe_49zones(AftZoneObs *obs) {
    uint8_t nz = rd8(VA_AF_ZONE_COUNT);
    if (nz == 0u || nz > 49u) nz = 49u;

    uint8_t best_z = rd8(VA_AF_ACTIVE_ZONE_SM);
    if (best_z >= nz) best_z = rd8(VA_AF_ACTIVE_ZONE_CTX);
    if (best_z >= nz) best_z = 0u;
    uint32_t best_zb = VA_AF_49ZONE_BASE + (uint32_t)best_z * AF_ZONE_STRIDE;
    int32_t best_hf = (int32_t)rd16(best_zb + 0x22u);
    int32_t best_lf = (int32_t)rd16(best_zb + 0xB6u);
    int32_t best_c  = best_hf + best_lf;
    int32_t glob_c  = 0;
    uint8_t n_act   = 0u;

    for (uint32_t zi = 0u; zi < (uint32_t)nz; ++zi) {
        uint32_t zb = VA_AF_49ZONE_BASE + zi * AF_ZONE_STRIDE;
        int32_t hf = (int32_t)rd16(zb + 0x22u);
        int32_t lf = (int32_t)rd16(zb + 0xB6u);
        int32_t cz = hf + lf;
        if (cz >= 128) {
            glob_c += cz;
            n_act++;
        }
        if (cz > best_c) {
            best_c  = cz;
            best_hf = hf;
            best_lf = lf;
            best_z  = (uint8_t)zi;
            best_zb = zb;
        }
    }
    obs->peak_c     = best_c;
    obs->peak_hf    = best_hf;
    obs->peak_sharp = aft_sharp_q8(best_hf, best_lf);
    obs->glob_c     = glob_c;
    obs->peak_zbase = best_zb;
    obs->peak_z     = best_z;
    obs->n_active   = n_act;
}

/* Photometric-invariant & noise-adaptive optical defocus classifier:
 * Rejects uniform 50/60Hz LED flicker & AE brightness steps (global & peak move together
 * with invariant HF/LF ratio), while rapidly detecting real optical blur & localized occlusion. */
static int aft_eval_opt_defocus(const AftZoneObs *obs) {
    if (obs->peak_c < 64 || s_rl.c_ema < 400)
        return 0;

    int32_t pk_ratio   = (obs->peak_c << 8) / s_rl.c_ema;
    int32_t glob_ratio = (s_rl.glob_ema >= 800 && obs->glob_c > 0)
                         ? ((obs->glob_c << 8) / s_rl.glob_ema) : pk_ratio;
    int32_t sdiff_q8   = pk_ratio - glob_ratio;
    if (sdiff_q8 < 0) sdiff_q8 = -sdiff_q8;

    int32_t sharp_drop = (s_rl.sharp_ema > obs->peak_sharp)
                         ? (s_rl.sharp_ema - obs->peak_sharp) : 0;

    /* Pure global flicker / exposure step veto (moderate uniform shifts ONLY):
     * NEVER veto a deep sustained >=42% collapse (pk_ratio < 148)! */
    int32_t g_dev = glob_ratio - 256;
    if (g_dev < 0) g_dev = -g_dev;
    if (obs->n_active >= 2u && s_rl.glob_ema >= 800 &&
        pk_ratio >= 148 && g_dev >= 42 && sdiff_q8 < 24 && sharp_drop < 16) {
        return 0;
    }

    int32_t noise = rl_clamp_i32(s_rl.noise_q8, 4, 96);

    /* Cue 1: Statistical k-sigma contrast drop below adaptive EMA (16.4% in clean light) */
    int32_t def_th_q8 = rl_clamp_i32(noise * 5, 42, 128);
    if (pk_ratio < (256 - def_th_q8))
        return 1;

    /* Cue 2: Photometric-invariant spectral optical blur (HF collapses faster than LF) */
    int32_t sharp_th = rl_clamp_i32(noise * 2, 20, 48);
    if (s_rl.sharp_ema >= 64 && sharp_drop >= sharp_th && pk_ratio < 230)
        return 1;

    /* Cue 3: Spatial-differential foreground occlusion (peak drops while frame holds steady) */
    int32_t sdiff_th = rl_clamp_i32(noise * 4, 38, 112);
    if (obs->n_active >= 2u && s_rl.glob_ema >= 800 && (pk_ratio + sdiff_th) < glob_ratio)
        return 1;

    return 0;
}

/* Universal CDNN subject-bus reader (0x090C5D30 + 0x90C..0x91D, 320x212 space).
 * Subject-agnostic: reads ONLY presence & box center (person/face/animal/bird).
 * ZERO geometric size-to-distance assumptions! */
static int aft_read_cdnn_subject(int16_t *out_cx, int16_t *out_cy) {
    uint8_t flg = rd8(VA_BUS_CDNN_FLAG);
    if (flg == 0u) return 0;
    int32_t x1 = (int32_t)rd32(VA_BUS_CDNN_X1);
    int32_t y1 = (int32_t)rd32(VA_BUS_CDNN_Y1);
    int32_t x2 = (int32_t)rd32(VA_BUS_CDNN_X2);
    int32_t y2 = (int32_t)rd32(VA_BUS_CDNN_Y2);
    int32_t w = x2 - x1;
    int32_t h = y2 - y1;
    if (x1 < 0 || y1 < 0 || x2 > 320 || y2 > 212 || w < 12 || h < 12)
        return 0;
    if (out_cx) *out_cx = (int16_t)((x1 + x2) >> 1);
    if (out_cy) *out_cy = (int16_t)((y1 + y2) >> 1);
    return 1;
}

/* ============================================================================
 * Stage-D: Async Core-2 Low-Priority SMP Worker + Event-Gated Depth Scheduler
 *   - Real 3-core DC-S5 HW: runs off Core 0 on Core 2 (low pri=180, ZERO AF/REC stall!)
 *   - Single-core QEMU    : auto-falls back to 4-slice synchronous path (1 slice/tick max)
 *   - Reads DC-S5 ping-pong full-frame 406x270 Y-plane (0x08D30DEC/E14 & 0x08D30E20/E48).
 * ============================================================================ */
#define ADDR_RTOS_MAX_TID      0x08AA7FD4u
#define ADDR_RTOS_TCB_TBL      0x08E15798u
#define FN_CRE_TSK             0x063BF4ADu
#define FN_SET_TSK_AFFINITY    0x06479F67u
#define FN_STA_TSK             0x0647ED1Du
#define FN_WUP_TSK             0x0674E755u
#define FN_TSLP_TSK            0x066F2485u
#define FN_TER_TSK             0x0658E419u

typedef struct {
    uint32_t tskatr;
    uint32_t exinf;
    void    *task;
    uint32_t itskpri;
    uint32_t stksz;
    void    *stk;
} AftCtsk;

typedef int32_t (*aft_cre_tsk_fn)(int32_t tid, const AftCtsk *pk_ctsk);
typedef int32_t (*aft_set_aff_fn)(int32_t tid, uint32_t cpu_mask);
typedef int32_t (*aft_sta_tsk_fn)(int32_t tid, uint32_t stacd);
typedef int32_t (*aft_wup_tsk_fn)(int32_t tid);
typedef int32_t (*aft_tslp_tsk_fn)(int32_t tmout_ms);
typedef int32_t (*aft_ter_tsk_fn)(int32_t tid);

static int32_t s_depth_tid = 0;

static uint32_t aft_depth_pick_live_y(uint32_t *out_seq) {
    uint32_t seq_a = rd32(VA_S5D_DESC_A_SEQ);
    uint32_t ptr_a = rd32(VA_S5D_DESC_A_PTR);
    uint32_t seq_b = rd32(VA_S5D_DESC_B_SEQ);
    uint32_t ptr_b = rd32(VA_S5D_DESC_B_PTR);
    int ok_a = (ptr_a >= 0x0E000000u && ptr_a <= 0x0FFD0000u && (ptr_a & 3u) == 0u) ? 1 : 0;
    int ok_b = (ptr_b >= 0x0E000000u && ptr_b <= 0x0FFD0000u && (ptr_b & 3u) == 0u) ? 1 : 0;
    if (ok_b && (!ok_a || (int32_t)(seq_b - seq_a) >= 0)) {
        if (out_seq) *out_seq = seq_b;
        return ptr_b;
    }
    if (ok_a) {
        if (out_seq) *out_seq = seq_a;
        return ptr_a;
    }
    return 0u;
}

static void aft_depth_compute_roi(int32_t *r0, int32_t *r1, int32_t *c0, int32_t *c1) {
    *r0 = 2; *r1 = 6; *c0 = 3; *c1 = 9;
    int16_t cx = 0, cy = 0;
    if (aft_read_cdnn_subject(&cx, &cy)) {
        int32_t cc = ((int32_t)cx * 12) / 320;
        int32_t cr = ((int32_t)cy * 8) / 212;
        *c0 = rl_clamp_i32(cc - 1, 0, 10);
        *c1 = rl_clamp_i32(cc + 2, *c0 + 1, 12);
        *r0 = rl_clamp_i32(cr - 1, 0, 6);
        *r1 = rl_clamp_i32(cr + 2, *r0 + 1, 8);
    }
}

static void aft_depth_worker_entry(uint32_t exinf) {
    (void)exinf;
    S5DepthWork *ws = s_depth_ws;
    if (!ws) return;
    aft_tslp_tsk_fn fn_tslp = (aft_tslp_tsk_fn)(uintptr_t)FN_TSLP_TSK;
    ws->worker_core  = s5_prof_core_id();
    ws->worker_alive = 1u;
    __asm__ volatile("dsb sy" ::: "memory");

    while (!ws->worker_stop) {
        if (ws->job_req == ws->job_done) {
            (void)fn_tslp(-1);
            continue;
        }
        if (ws->worker_stop) break;

        uint32_t req   = ws->job_req;
        uint32_t y_ptr = ws->job_y_ptr;
        int32_t  r0    = ws->job_r0;
        int32_t  r1    = ws->job_r1;
        int32_t  c0    = ws->job_c0;
        int32_t  c1    = ws->job_c1;
        int32_t  jpos  = ws->job_pos;
        uint8_t  jmode = ws->job_mode;
        ws->worker_busy = 1u;
        __asm__ volatile("dmb sy" ::: "memory");

        if (y_ptr >= 0x0E000000u && y_ptr <= 0x0FFD0000u && ws->ready) {
            if (s_api && s_api->dcache_clean_inv)
                s_api->dcache_clean_inv(y_ptr, (uint32_t)(S5D_LIVE_Y_STRIDE * S5D_LIVE_Y_H));
            const uint8_t *y_src = (const uint8_t *)y_ptr;
            s5d_downsample_y_96x64(y_src, S5D_LIVE_Y_STRIDE, S5D_LIVE_Y_H, S5D_LIVE_Y_W, ws);

            int need_nn = 1;
            if (jmode == 2u) {
                /* Settled background snapshot: capture y_ref & baseline du_ref_q8 */
                s5d_compute_sharp_8x12(y_src, S5D_LIVE_Y_STRIDE, S5D_LIVE_Y_H, S5D_LIVE_Y_W, ws);
                ws->slice = 0u;
                (void)s5d_step_slice(ws);
                (void)s5d_step_slice(ws);
                (void)s5d_step_slice(ws);
                (void)s5d_step_slice(ws);
                s5d_finalize_du(ws, r0, r1, c0, c1);
                uint32_t t_done = rd32(VA_AF_CAM_MS);
                ws->done_ms = t_done;
                g_aft_telem.depth_runs++;
                g_aft_telem.last_depth_du_q8 = ws->du_q8;
                s5d_snapshot_ref(ws, jpos, ws->du_q8);
                need_nn = 0;
            } else if (jmode == 1u) {
                /* Fast State-4 watch: if no ref yet, snapshot; else compute DC-invariant SAD
                 * (~0.03 ms) and ONLY run 4-slice NN when something actually entered center ROI! */
                if (!ws->y_ref_valid) {
                    s5d_compute_sharp_8x12(y_src, S5D_LIVE_Y_STRIDE, S5D_LIVE_Y_H, S5D_LIVE_Y_W, ws);
                    ws->slice = 0u;
                    (void)s5d_step_slice(ws);
                    (void)s5d_step_slice(ws);
                    (void)s5d_step_slice(ws);
                    (void)s5d_step_slice(ws);
                    s5d_finalize_du(ws, r0, r1, c0, c1);
                    ws->done_ms = rd32(VA_AF_CAM_MS);
                    g_aft_telem.depth_runs++;
                    g_aft_telem.last_depth_du_q8 = ws->du_q8;
                    s5d_snapshot_ref(ws, jpos, ws->du_q8);
                    need_nn = 0;
                } else {
                    s5d_compute_roi_sad(ws);
                    ws->sad_ms = rd32(VA_AF_CAM_MS);
                    if (ws->roi_sad < 12)
                        need_nn = 0; /* Static background -> <1.1ms Core-2 cost, skip NN! */
                }
            } else if (ws->y_ref_valid) {
                /* Mode 0 (active State-2 depth): also update DC-invariant ROI SAD */
                s5d_compute_roi_sad(ws);
                ws->sad_ms = rd32(VA_AF_CAM_MS);
            }

            if (need_nn) {
                s5d_compute_sharp_8x12(y_src, S5D_LIVE_Y_STRIDE, S5D_LIVE_Y_H, S5D_LIVE_Y_W, ws);
                ws->slice = 0u;
                (void)s5d_step_slice(ws);
                (void)s5d_step_slice(ws);
                (void)s5d_step_slice(ws);
                (void)s5d_step_slice(ws);
                s5d_finalize_du(ws, r0, r1, c0, c1);
                ws->done_ms = rd32(VA_AF_CAM_MS);
                g_aft_telem.depth_runs++;
                g_aft_telem.last_depth_du_q8 = ws->du_q8;
            }
            __asm__ volatile("dmb sy" ::: "memory");
        }

        ws->job_done    = req;
        ws->worker_busy = 0u;
        __asm__ volatile("dsb sy" ::: "memory");
    }

    ws->worker_busy  = 0u;
    ws->worker_alive = 0u;
    __asm__ volatile("dsb sy" ::: "memory");
}

static void aft_depth_worker_init(void) {
    if (s_depth_tid > 0 || !s_depth_ws || !s_depth_ws->ready)
        return;
    uint32_t max_tid = rd32(ADDR_RTOS_MAX_TID);
    if (max_tid < 16u || max_tid > 2048u)
        return; /* Single-core QEMU: use synchronous 4-slice fallback cleanly */

    volatile uint32_t *tcb_tbl = (volatile uint32_t *)(uintptr_t)ADDR_RTOS_TCB_TBL;
    int32_t free_tid = 0;
    for (int32_t tid = (int32_t)max_tid; tid >= 1; --tid) {
        if (tcb_tbl[tid - 1] == 0u) {
            free_tid = tid;
            break;
        }
    }
    /* Reclaim our own DORMANT worker TCB across DevLink hot-reloads (zero TID leak!) */
    if (free_tid <= 0) {
        for (int32_t tid = (int32_t)max_tid; tid >= 1; --tid) {
            uint32_t tcb_va = tcb_tbl[tid - 1];
            if (tcb_va >= 0x08000000u && tcb_va < 0x0A000000u && (tcb_va & 3u) == 0u) {
                uint32_t exinf = rd32(tcb_va + 0xD4u);
                uint32_t task  = rd32(tcb_va + 0xD8u);
                uint32_t pri   = rd32(tcb_va + 0xDCu);
                uint32_t stksz = rd32(tcb_va + 0xE0u);
                uint32_t st    = rd32(tcb_va + 0xECu);
                if (st == 0x10u &&
                    (exinf == FOURCC_AFTN ||
                     (pri == 180u && stksz == (uint32_t)sizeof(s_depth_ws->worker_stk) &&
                      task >= 0x07200000u && task < 0x07280000u))) {
                    tcb_tbl[tid - 1] = 0u;
                    __asm__ volatile("dsb sy" ::: "memory");
                    free_tid = tid;
                    break;
                }
            }
        }
    }
    if (free_tid <= 0) return;

    aft_cre_tsk_fn fn_cre = (aft_cre_tsk_fn)(uintptr_t)FN_CRE_TSK;
    aft_set_aff_fn fn_aff = (aft_set_aff_fn)(uintptr_t)FN_SET_TSK_AFFINITY;
    aft_sta_tsk_fn fn_sta = (aft_sta_tsk_fn)(uintptr_t)FN_STA_TSK;

    AftCtsk ctsk;
    ctsk.tskatr  = 0u; /* TA_HLNG */
    ctsk.exinf   = FOURCC_AFTN; /* Signature for zero-leak hot-reload TCB cleanup */
    ctsk.task    = (void *)(uintptr_t)aft_depth_worker_entry;
    ctsk.itskpri = 180u; /* Low background priority (never preempts AF/Video/ISP/SD!) */
    ctsk.stksz   = (uint32_t)sizeof(s_depth_ws->worker_stk);
    ctsk.stk     = (void *)s_depth_ws->worker_stk;

    s_depth_ws->worker_stop  = 0u;
    s_depth_ws->worker_alive = 0u;
    s_depth_ws->worker_busy  = 0u;
    s_depth_ws->job_req      = 0u;
    s_depth_ws->job_done     = 0u;
    __asm__ volatile("dsb sy" ::: "memory");

    if (fn_cre(free_tid, &ctsk) != 0)
        return;
    /* Pin strictly OFF Core 0: prefer Core 2, fallback Core 1 */
    if (fn_aff(free_tid, (1u << 2)) != 0 && fn_aff(free_tid, (1u << 1)) != 0) {
        ((aft_ter_tsk_fn)(uintptr_t)FN_TER_TSK)(free_tid);
        return;
    }
    if (fn_sta(free_tid, 0u) != 0) {
        ((aft_ter_tsk_fn)(uintptr_t)FN_TER_TSK)(free_tid);
        return;
    }
    s_depth_tid = free_tid;
}

static void aft_depth_worker_shutdown(void) {
    if (s_depth_tid <= 0 || !s_depth_ws)
        return;
    s_depth_ws->worker_stop = 1u;
    __asm__ volatile("dmb sy" ::: "memory");
    ((aft_wup_tsk_fn)(uintptr_t)FN_WUP_TSK)(s_depth_tid);

    for (uint32_t w = 0u; (s_depth_ws->worker_alive != 0u || s_depth_ws->worker_busy != 0u) && w < 200u; w += 2u) {
        if (s_api && s_api->yield_ms)
            s_api->yield_ms(2u);
    }
    if (s_depth_ws->worker_alive != 0u || s_depth_ws->worker_busy != 0u) {
        (void)((aft_ter_tsk_fn)(uintptr_t)FN_TER_TSK)(s_depth_tid);
    }
    if (s_api && s_api->yield_ms) {
        s_api->yield_ms(20u);
    }
    /* Release our own DORMANT TCB slot so repeated hot-reloads never exhaust max_tid! */
    volatile uint32_t *tcb_tbl = (volatile uint32_t *)(uintptr_t)ADDR_RTOS_TCB_TBL;
    uint32_t max_tid = rd32(ADDR_RTOS_MAX_TID);
    if (s_depth_tid >= 1 && (uint32_t)s_depth_tid <= max_tid && max_tid <= 2048u) {
        uint32_t tcb_va = tcb_tbl[s_depth_tid - 1];
        if (tcb_va >= 0x08000000u && tcb_va < 0x0A000000u && (tcb_va & 3u) == 0u &&
            rd32(tcb_va + 0xECu) == 0x10u && rd32(tcb_va + 0xD4u) == FOURCC_AFTN) {
            tcb_tbl[s_depth_tid - 1] = 0u;
            __asm__ volatile("dsb sy" ::: "memory");
        }
    }
    s_depth_tid = 0;
}

static void aft_depth_kick_ex(uint32_t now_ms, int force_new, uint8_t job_mode) {
    if (!s_depth_on || !s_depth_ws || !s_depth_ws->ready)
        return;
    uint32_t min_gap = (job_mode == 1u) ? 120u : 150u;
    if (!force_new && s_depth_ws->start_ms != 0u && (now_ms - s_depth_ws->start_ms) < min_gap)
        return;
    uint32_t seq = 0u;
    uint32_t y_ptr = aft_depth_pick_live_y(&seq);
    if (y_ptr == 0u || (!force_new && seq == s_depth_ws->last_seq))
        return;

    /* Async Core-2 worker path on real 3-core DC-S5 hardware (~2 us on Core 0 = ZERO stall!) */
    if (s_depth_tid > 0) {
        if (s_depth_ws->worker_busy != 0u || s_depth_ws->job_req != s_depth_ws->job_done)
            return;
        int32_t r0, r1, c0, c1;
        aft_depth_compute_roi(&r0, &r1, &c0, &c1);
        s_depth_ws->job_y_ptr   = y_ptr;
        s_depth_ws->job_y_seq   = seq;
        s_depth_ws->job_kick_ms = now_ms;
        s_depth_ws->job_r0      = r0;
        s_depth_ws->job_r1      = r1;
        s_depth_ws->job_c0      = c0;
        s_depth_ws->job_c1      = c1;
        s_depth_ws->job_pos     = (int32_t)rd32(VA_BUS_FOCUS_POS);
        s_depth_ws->job_mode    = job_mode;
        s_depth_ws->start_ms    = now_ms;
        s_depth_ws->last_seq    = seq;
        __asm__ volatile("dmb sy" ::: "memory");
        s_depth_ws->job_req++;
        __asm__ volatile("dmb sy" ::: "memory");
        (void)((aft_wup_tsk_fn)(uintptr_t)FN_WUP_TSK)(s_depth_tid);
        return;
    }

    /* Single-core QEMU synchronous fallback (strictly <= 1 slice/tick) */
    if (s_depth_ws->slice < 4u)
        return;
    if (s_api && s_api->dcache_clean_inv)
        s_api->dcache_clean_inv(y_ptr, (uint32_t)(S5D_LIVE_Y_STRIDE * S5D_LIVE_Y_H));

    const uint8_t *y_src = (const uint8_t *)y_ptr;
    s5d_downsample_y_96x64(y_src, S5D_LIVE_Y_STRIDE, S5D_LIVE_Y_H, S5D_LIVE_Y_W, s_depth_ws);
    if (job_mode == 2u) {
        s5d_snapshot_ref(s_depth_ws, (int32_t)rd32(VA_BUS_FOCUS_POS), s_depth_ws->du_q8);
        s_depth_ws->start_ms = now_ms;
        s_depth_ws->last_seq = seq;
        return;
    }
    if (s_depth_ws->y_ref_valid) {
        s5d_compute_roi_sad(s_depth_ws);
        s_depth_ws->sad_ms = now_ms;
    }
    s5d_compute_sharp_8x12(y_src, S5D_LIVE_Y_STRIDE, S5D_LIVE_Y_H, S5D_LIVE_Y_W, s_depth_ws);
    s_depth_ws->slice        = 0u;
    s_depth_ws->start_ms     = now_ms;
    s_depth_ws->last_step_ms = now_ms;
    s_depth_ws->last_seq     = seq;
}

static void aft_depth_kick(uint32_t now_ms, int force_new) {
    aft_depth_kick_ex(now_ms, force_new, 0u);
}

static void aft_depth_step_if_active(uint32_t now_ms) {
    /* On real 3-core HW, Core-2 worker executes asynchronously -> ZERO Core-0 work! */
    if (s_depth_tid > 0)
        return;
    if (!s_depth_on || !s_depth_ws || !s_depth_ws->ready || s_depth_ws->slice >= 4u)
        return;
    if (s_depth_ws->last_step_ms == now_ms)
        return; /* Never run 2 slices in the same AF tick! */
    s_depth_ws->last_step_ms = now_ms;
    if (s5d_step_slice(s_depth_ws)) {
        int32_t r0, r1, c0, c1;
        aft_depth_compute_roi(&r0, &r1, &c0, &c1);
        s5d_finalize_du(s_depth_ws, r0, r1, c0, c1);
        s_depth_ws->done_ms = now_ms;
        g_aft_telem.depth_runs++;
        g_aft_telem.last_depth_du_q8 = s_depth_ws->du_q8;
    }
}

/* Detect whether VA_AF_DFD_TGT1 is genuinely live & freshly updated.
 * In Portrait/Face-Detect mode (0x4001), Panasonic leaves VA_AF_DFD_TGT1 frozen at a stale
 * position; trusting stale DFD values poisons both RNN x[9] and S2->S3 jump direction! */
static int aft_check_fresh_dfd(uint32_t now_ms, int32_t dfd_tgt,
                               int32_t lim_lo, int32_t lim_hi, int bounds_ok) {
    if (bounds_ok) {
        if (dfd_tgt < lim_lo || dfd_tgt > lim_hi) return 0;
    } else if (dfd_tgt < -524288 || dfd_tgt > 1048576) {
        return 0;
    }
    if (!s_rl.dfd_inited) {
        s_rl.last_dfd_tgt = dfd_tgt;
        s_rl.dfd_upd_ms   = 0u;
        s_rl.dfd_inited   = 1u;
        return 0;
    }
    if (dfd_tgt != s_rl.last_dfd_tgt) {
        s_rl.last_dfd_tgt = dfd_tgt;
        s_rl.dfd_upd_ms   = now_ms;
    }
    return (s_rl.dfd_upd_ms != 0u && (now_ms - s_rl.dfd_upd_ms) <= 250u) ? 1 : 0;
}

/* Generalized Lens-Agnostic, SNR-Adaptive Zero-FPU INT8 Leaky-RNN Wobble Controller */
static void aft_rl_step_wobble(
    uint8_t main_st,
    uint32_t cam_ms,
    int32_t raw_amp,
    int32_t raw_shift,
    uint8_t v_fwd,
    uint8_t v_bwd,
    uint8_t v_hold,
    int32_t *out_amp,
    int32_t *out_shift
) {
    AftZoneObs obs;
    aft_observe_49zones(&obs);
    int32_t c_now = obs.peak_c;
    int c_valid = (c_now >= 64) ? 1 : 0;

    int32_t lim_lo = 0, lim_hi = 0, stroke = 0, near_sign = 1;
    int bounds_ok = aft_read_lens_bounds(&lim_lo, &lim_hi, &stroke, &near_sign);

    int32_t bus_pos = (int32_t)rd32(VA_BUS_FOCUS_POS);
    int32_t raw_dfd = (int32_t)rd32(VA_AF_DFD_TGT1);
    int dfd_fresh = aft_check_fresh_dfd(cam_ms, raw_dfd, lim_lo, lim_hi, bounds_ok);
    int32_t dfd_tgt = dfd_fresh ? raw_dfd : bus_pos;

    if (raw_amp > 0) s_rl.last_raw_amp = (int16_t)raw_amp;

    uint32_t dt = cam_ms - s_rl.prev_ms;
    s_rl.prev_ms = cam_ms;
    if (!s_rl.inited || dt > 120u) {
        if (!s_rl.inited) {
            for (int i = 0; i < RL_N_HID; ++i) s_rl.h[i] = 0;
            s_rl.noise_q8 = 8;
        } else {
            for (int i = 0; i < RL_N_HID; ++i)
                s_rl.h[i] = (int16_t)(s_rl.h[i] >> 1);
        }
        int32_t ref_s4 = ((int32_t)rd16(obs.peak_zbase + 0x2Eu) + (int32_t)rd16(obs.peak_zbase + 0x30u) +
                          (int32_t)rd16(obs.peak_zbase + 0xC2u) + (int32_t)rd16(obs.peak_zbase + 0xC4u)) >> 1;
        s_rl.prev_pos = bus_pos;
        s_rl.anchor_pos = bus_pos;
        s_rl.c_prev = c_valid ? c_now : 0;

        /* If we JUST exited State 4 into State 2 (<300ms) — whether via our hook OR Panasonic's
         * own 1-frame S4 exit — inherit the pre-exit locked sharp reference so State-2 immediately
         * sees optical defocus AND kicks Core-2 depth + DC-invariant SAD! */
        int recent_s4_break = (s_s4_breakout_ms != 0u && (cam_ms - s_s4_breakout_ms) <= 250u &&
                               s_s4_pre_c >= 400) ? 1 : 0;
        int recent_s4_any   = (s_s4_prev_ms != 0u && (cam_ms - s_s4_prev_ms) <= 300u &&
                               s_s4_lock_peak_c >= 400) ? 1 : 0;
        if (recent_s4_break) {
            s_rl.c_ref = s_s4_pre_c;
            s_rl.c_ema = s_s4_pre_c;
            s_rl.sharp_ema = (s_s4_pre_sharp > 0) ? s_s4_pre_sharp : obs.peak_sharp;
            s_rl.noise_q8 = rl_clamp_i32(s_s4_noise_q8, 4, 96);
        } else if (recent_s4_any) {
            s_rl.c_ref = s_s4_lock_peak_c;
            s_rl.c_ema = s_s4_lock_peak_c;
            s_rl.sharp_ema = (s_s4_lock_peak_sharp > 0) ? s_s4_lock_peak_sharp : obs.peak_sharp;
            s_rl.noise_q8 = rl_clamp_i32(s_s4_noise_q8, 4, 96);
        } else {
            s_rl.c_ref = (c_valid && ref_s4 > 400) ? ref_s4 : (c_valid ? c_now : 0);
            s_rl.c_ema = c_valid ? c_now : 0;
            s_rl.sharp_ema = c_valid ? obs.peak_sharp : 0;
        }
        s_rl.glob_ema = obs.glob_c;
        s_rl.prev_raw_shift = (int16_t)raw_shift;
        s_rl.prev_out_shift = 0;
        s_rl.prev_zone = obs.peak_z;
        s_rl.uni_streak = 0u;
        s_rl.full_amp_cnt = 0u;
        s_rl.opt_defocus = 0u;
        s_rl_quiet_cnt = 0u;
        s_rl.inited = 1u;
        if (recent_s4_any && s_mode == AFT_MODE_STAGE_B && s_depth_on && s_depth_ws && s_depth_ws->ready) {
            aft_depth_kick_ex(cam_ms, 1, 0u);
        }
    } else if (c_valid && s_rl.c_ref < 64) {
        s_rl.c_prev = c_now;
        s_rl.c_ref = c_now;
        s_rl.c_ema = c_now;
        s_rl.sharp_ema = obs.peak_sharp;
        s_rl.glob_ema = obs.glob_c;
    }

    int32_t sign_flip = ((raw_shift > 0 && s_rl.prev_raw_shift < 0) ||
                         (raw_shift < 0 && s_rl.prev_raw_shift > 0)) ? 1 : 0;
    int32_t alt_4f = (((v_fwd & 0x0Fu) != 0u) && ((v_bwd & 0x0Fu) != 0u)) ? 1 : 0;
    int32_t same_dir_shift = ((raw_shift > 0 && s_rl.prev_raw_shift > 0) ||
                              (raw_shift < 0 && s_rl.prev_raw_shift < 0)) ? 1 : 0;
    if (same_dir_shift && !alt_4f) {
        if (s_rl.uni_streak < 16u) s_rl.uni_streak++;
    } else if (sign_flip || alt_4f || raw_shift == 0) {
        s_rl.uni_streak = 0u;
    }
    s_rl.prev_raw_shift = (int16_t)raw_shift;

    /* Smoothly track settled focus plane during oscillation */
    if (alt_4f || sign_flip) {
        s_rl.anchor_pos = (s_rl.anchor_pos * 7 + bus_pos) >> 3;
    }

    /* Online adaptive noise-floor estimator (EMA of frame-to-frame contrast jitter
     * during settled frames). Automatically widens DFD floor in high-ISO dark scenes! */
    if (c_valid && s_rl.c_ema >= 256 && s_rl.c_prev >= 64 &&
        (alt_4f || sign_flip || s_rl.uni_streak == 0u)) {
        int32_t dc = c_now - s_rl.c_prev;
        if (dc < 0) dc = -dc;
        int32_t jit_q8 = (dc << 8) / s_rl.c_ema;
        if (jit_q8 < 96) {
            s_rl.noise_q8 = rl_clamp_i32((s_rl.noise_q8 * 15 + jit_q8) >> 4, 4, 96);
        }
    }

    /* Lens-normalized RNN input features (normalized by factory optical DOF unit raw_amp) */
    int32_t amp_scale = (raw_amp >= 40) ? raw_amp : 40;
    int32_t c_den = (c_now > 1000) ? c_now : 1000;
    int32_t r_den = (s_rl.c_ref > 1000) ? s_rl.c_ref : 1000;

    int16_t x[RL_N_IN];
    x[0] = (main_st == 2u) ? 128 : ((main_st == 3u) ? 256 : -128);
    x[1] = (int16_t)rl_clamp_i32((raw_shift * 100) / amp_scale, -256, 256);
    x[2] = (int16_t)rl_clamp_i32(((bus_pos - s_rl.prev_pos) * 200) / amp_scale, -256, 256);
    x[3] = (int16_t)rl_clamp_i32(((bus_pos - s_rl.anchor_pos) * 50) / amp_scale, -256, 256);
    if (c_valid && s_rl.c_ref >= 64) {
        x[4] = (int16_t)rl_clamp_i32(((c_now - s_rl.c_prev) * 1024) / c_den, -256, 256);
        x[5] = (int16_t)rl_clamp_i32(((s_rl.c_ref - c_now) * 1024) / r_den, -256, 256);
    } else {
        x[4] = 0;
        x[5] = 0;
    }
    x[6] = (int16_t)((rl_popcount8(v_fwd) - rl_popcount8(v_bwd)) * 32);
    x[7] = (int16_t)((alt_4f ? 128 : 0) + (sign_flip ? 128 : 0));
    x[8] = (int16_t)(rl_popcount8((uint8_t)(v_hold & 0x0Fu)) * 64);
    x[9] = (int16_t)rl_clamp_i32(((dfd_tgt - bus_pos) * 12) / amp_scale, -256, 256);

    int32_t u[RL_N_OUT];
    rl_run_net_i8(k_rl_stage_a_w, s_rl.h, x, u);

    int opt_defocus = aft_eval_opt_defocus(&obs);
    s_rl.opt_defocus = (uint8_t)opt_defocus;

    /* Stage-D v13.0 Core-2 Background Depth & Settled Reference Scheduler (~2us Core-0!):
     *   - Active: refreshes depth + DC-invariant ROI SAD on defocus, >=18% contrast drop below
     *     peak c_ref, fresh S4 exit, or unidirectional crawl (uni_streak >= 2).
     *   - Settled: after 24 frames (~400ms) of quiet oscillation in State 2, snapshots y_ref +
     *     du_ref_q8 so a newly appearing foreground object is caught in ~150-200ms even if
     *     Panasonic never entered State 4! */
    int c_drop_18 = (c_valid && s_rl.c_ref >= 500 && (c_now * 100) < (s_rl.c_ref * 82)) ? 1 : 0;
    if (alt_4f && !opt_defocus && s_rl.uni_streak == 0u) {
        if (s_rl_quiet_cnt < 600u) s_rl_quiet_cnt++;
    } else {
        s_rl_quiet_cnt = 0u;
    }

    if (s_mode == AFT_MODE_STAGE_B && s_depth_on && s_depth_ws && s_depth_ws->ready) {
        if (s_depth_tid == 0 && s_depth_ws->slice < 4u) {
            aft_depth_step_if_active(cam_ms);
        } else if (opt_defocus || c_drop_18 || s_rl.uni_streak >= 2u ||
                   (s_s4_prev_ms != 0u && (cam_ms - s_s4_prev_ms) <= 350u) ||
                   (s_s4_breakout_ms != 0u && (cam_ms - s_s4_breakout_ms) <= 350u)) {
            aft_depth_kick_ex(cam_ms, 0, 0u);
        } else if (s_rl_quiet_cnt >= 24u) {
            int32_t dpos_ref = bus_pos - s_depth_ws->y_ref_pos;
            if (dpos_ref < 0) dpos_ref = -dpos_ref;
            if (!s_depth_ws->y_ref_valid || dpos_ref > 800) {
                aft_depth_kick_ex(cam_ms, 1, 2u); /* Snapshot settled background ref on Core 2 (1-shot) */
            }
        }
    }

    /* Stage-D v12.0 Zero-Sludge State-2 Control (in AFT_MODE_STAGE_B):
     *   - Preserve 100% FULL raw_amp (full native DFD/CDAF direction SNR -> ZERO sluggishness!).
     *   - Only gently damp raw_shift (50%) on pure static 0101 alternating limit-cycle ticks
     *     when NOT defocused (eliminates visible static pumping without EVER slowing real tracking!).
     *   - Keep full Stage-A RNN heavy damping intact for AFT_MODE_RL (Cinema lock mode). */
    int recent_subj_wake = (s_mode == AFT_MODE_STAGE_B && s_s4_subj_wake != 0u &&
                            s_s4_breakout_ms != 0u && (cam_ms - s_s4_breakout_ms) <= 250u) ? 1 : 0;
    int32_t oa, os, gs;
    if (s_mode == AFT_MODE_STAGE_B) {
        oa = raw_amp; /* 100% native DFD/CDAF probe SNR! */
        if (s_rl.full_amp_cnt < 16u) s_rl.full_amp_cnt++;
        if (alt_4f && !opt_defocus && !recent_subj_wake && s_rl.uni_streak == 0u) {
            gs = 128; /* Gentle 50% shift stabilization ONLY on pure static 0101 oscillation */
            os = raw_shift / 2;
        } else {
            gs = 256; /* 100% full speed tracking & launch! */
            os = raw_shift;
        }
        u[0] = 256;
        u[1] = gs;
    } else {
        int32_t abs_shift = (raw_shift < 0) ? -raw_shift : raw_shift;
        if (s_rl.uni_streak >= 3u || recent_subj_wake ||
            (s_rl.uni_streak >= 2u && abs_shift >= raw_amp && raw_amp > 0)) {
            u[0] = 256;
            u[1] = 256;
        } else if (opt_defocus) {
            u[0] = 256;
            if (u[1] < 192) u[1] = 192;
        }

        int32_t excess_noise = (s_rl.noise_q8 > 16) ? (s_rl.noise_q8 - 16) : 0;
        int32_t snr_floor_q8 = rl_clamp_i32(72 + (excess_noise * 2), 72, 148);
        int32_t floor_a = (raw_amp * snr_floor_q8) >> 8;
        int32_t min_phys_a = (raw_amp < 26) ? raw_amp : 26;
        if (floor_a < min_phys_a) floor_a = min_phys_a;
        if (bounds_ok && raw_amp >= 24) {
            int32_t end_margin = raw_amp * 6;
            int32_t pct_margin = stroke >> 6;
            if (pct_margin > end_margin) end_margin = pct_margin;
            if (bus_pos <= (lim_lo + end_margin) || bus_pos >= (lim_hi - end_margin)) {
                int32_t esc_a = (raw_amp * 5) >> 3;
                if (esc_a > floor_a) floor_a = esc_a;
            }
        }
        if (floor_a > raw_amp) floor_a = raw_amp;

        oa = floor_a + (((raw_amp - floor_a) * u[0]) >> 8);
        oa = rl_clamp_i32(oa, 0, raw_amp);

        if (raw_amp > 0 && (oa * 4) >= (raw_amp * 3)) {
            if (s_rl.full_amp_cnt < 16u) s_rl.full_amp_cnt++;
        } else {
            s_rl.full_amp_cnt = 0u;
        }

        gs = (u[1] <= 24) ? 0 : (((u[1] - 24) * 256) / (256 - 24));
        os = (raw_shift * gs) / 256;
        if (raw_shift >= 0) os = rl_clamp_i32(os, 0, raw_shift);
        else                os = rl_clamp_i32(os, raw_shift, 0);
    }

    s_rl.prev_pos = bus_pos;
    if (c_valid) {
        s_rl.c_prev = c_now;
        if (c_now > s_rl.c_ref) s_rl.c_ref = c_now;
        else if (alt_4f || sign_flip) s_rl.c_ref = (s_rl.c_ref * 31 + c_now) >> 5;
        s_rl.c_ema     = (s_rl.c_ema > 0) ? ((s_rl.c_ema * 31 + c_now) >> 5) : c_now;
        s_rl.sharp_ema = (s_rl.sharp_ema > 0) ? ((s_rl.sharp_ema * 31 + obs.peak_sharp) >> 5) : obs.peak_sharp;
        if (obs.glob_c > 0)
            s_rl.glob_ema = (s_rl.glob_ema > 0) ? ((s_rl.glob_ema * 31 + obs.glob_c) >> 5) : obs.glob_c;
    }
    s_rl.prev_out_shift = (int16_t)os;

    if (sign_flip || alt_4f)
        g_aft_telem.limit_cycle_hits++;
    if (gs >= 200)
        g_aft_telem.fast_releases++;

    g_aft_telem.last_c_now       = c_now;
    g_aft_telem.last_rl_u0       = (uint16_t)u[0];
    g_aft_telem.last_rl_u1       = (uint16_t)u[1];
    g_aft_telem.last_zone_idx    = obs.peak_z;
    g_aft_telem.last_s4_scale_q8 = (uint16_t)s_rl.noise_q8;
    s_damp_lvl = (uint8_t)((256 - gs) >> 5);
    g_aft_telem.damp_lvl = s_damp_lvl;

    *out_amp = oa;
    *out_shift = os;
}

static void aft_restore_all(void) {
    if (s_applied_eep)
        aft_apply_eep(AFT_MODE_OFF);
    if (s_applied_spd)
        aft_apply_speed_uncap(0);
    aft_reset_damper_state();
}

static void aft_deinit(void) {
    s_mode = AFT_MODE_OFF;
    s_damper_on = 0;
    if (s_api) {
        if (s_hk_wobble >= 0) {
            (void)s_api->hook_remove(s_hk_wobble);
            s_hk_wobble = -1;
            s_next_wobble = 0;
        }
        if (s_hk_s2_decide_a >= 0) {
            (void)s_api->hook_remove(s_hk_s2_decide_a);
            s_hk_s2_decide_a = -1;
            s_next_s2_decide_a = 0;
        }
        if (s_hk_s2_decide >= 0) {
            (void)s_api->hook_remove(s_hk_s2_decide);
            s_hk_s2_decide = -1;
            s_next_s2_decide = 0;
        }
        if (s_hk_s4_multi >= 0) {
            (void)s_api->hook_remove(s_hk_s4_multi);
            s_hk_s4_multi = -1;
            s_next_s4_multi = 0;
        }
        if (s_hk_s4_single >= 0) {
            (void)s_api->hook_remove(s_hk_s4_single);
            s_hk_s4_single = -1;
            s_next_s4_single = 0;
        }
        if (s_hk_s4_track >= 0) {
            (void)s_api->hook_remove(s_hk_s4_track);
            s_hk_s4_track = -1;
            s_next_s4_track = 0;
        }
        if (s_hk_s4_master >= 0) {
            (void)s_api->hook_remove(s_hk_s4_master);
            s_hk_s4_master = -1;
            s_next_s4_master = 0;
        }
        if (s_hk_s3_cmd >= 0) {
            (void)s_api->hook_remove(s_hk_s3_cmd);
            s_hk_s3_cmd = -1;
            s_next_s3_cmd = 0;
        }
        if (s_hk_s3_peak >= 0) {
            (void)s_api->hook_remove(s_hk_s3_peak);
            s_hk_s3_peak = -1;
            s_next_s3_peak = 0;
        }
        if (s_hk_power_off >= 0) {
            (void)s_api->hook_remove(s_hk_power_off);
            s_hk_power_off = -1;
            s_next_power_off = 0;
        }
        s_api->yield_ms(40u);
        aft_depth_worker_shutdown();
        if (s_depth_ws && s_api->heap_free) {
            s_api->heap_free(s_depth_ws);
            s_depth_ws = 0;
        }
    }
    aft_restore_all();
}

static void aft_hook_power_off(void) {
    void (*next_fn)(void) = s_next_power_off;
    aft_depth_worker_shutdown();
    aft_restore_all();
    if (next_fn) next_fn();
}

/* ============================================================================
 * Stage-B Layer 2B: Dual-Condition Lens-Agnostic S2 -> S3 Fast-Jump (0x0660276A)
 * Wraps 0x06601DFE() (State-2 decision: 4=fwd, 5=bwd, 6=hold, 8=S3_FWD, 9=S3_BWD).
 * Principled promotion rule (ZERO mid-settle false jumps!):
 *   - NEVER forces S3 when already near focus peak (opt_defocus==0 && !dfd_far).
 *   - Promotes 4->8 / 5->9 ONLY when directional certainty (clean unidirectional votes
 *     with 0 opposing bits in 4-frame mask) AND physical defocus (photometric/noise-
 *     cleared opt_defocus, recent State-4 optical breakout, or DFD target >6% stroke away)
 *     BOTH agree, inside dynamic lens_desc bounds (zero hardcoded lens limits!).
 * ============================================================================ */
static uint32_t aft_s2_decide_common(uint32_t (*next_fn)(void)) {
    uint32_t dec = next_fn ? next_fn() : 6u;
    if (s_mode != AFT_MODE_STAGE_B || !s_damper_on || rd32(VA_BUS_HALF_SHUTTER) != 0u)
        return dec;

    uint32_t now_ms = rd32(VA_AF_CAM_MS);
    if ((now_ms - s_dec_prev_ms) > 120u) {
        s_dec_streak = 0u;
        s_dec_last_dir = 0u;
    }
    s_dec_prev_ms = now_ms;

    uint8_t v_fwd = rd8(VA_WOBBLE_VOTE_FWD);
    uint8_t v_bwd = rd8(VA_WOBBLE_VOTE_BWD);

    /* Advance active 4-slice depth inference (at most 1 slice = ~1.0ms per tick) */
    if (s_depth_on && s_depth_ws && s_depth_ws->ready && s_depth_ws->slice < 4u) {
        aft_depth_step_if_active(now_ms);
    }

    int32_t lim_lo = 0, lim_hi = 0, stroke = 0, near_sign = 1;
    int bounds_ok = aft_read_lens_bounds(&lim_lo, &lim_hi, &stroke, &near_sign);
    int32_t bus_pos = (int32_t)rd32(VA_BUS_FOCUS_POS);
    int32_t amp_unit = (s_rl.last_raw_amp >= 20) ? (int32_t)s_rl.last_raw_amp : 80;
    int32_t jump_margin = amp_unit * 8;
    if (bounds_ok && (stroke >> 5) > jump_margin) jump_margin = stroke >> 5;
    int can_fwd = !bounds_ok || (near_sign > 0 ? (bus_pos < lim_hi - jump_margin)
                                               : (bus_pos > lim_lo + jump_margin));
    int can_bwd = !bounds_ok || (near_sign > 0 ? (bus_pos > lim_lo + jump_margin)
                                               : (bus_pos < lim_hi - jump_margin));

    /* Stage-D v11.0 Action 1A ONLY: Zero-False-Jump Wrong-Way Blind-Sweep Veto!
     *   - NEVER initiates an autonomous State-3 jump from monocular depth alone (eliminates
     *     the low-texture-foreground vs high-texture-background false-jump blind spot!).
     *   - ONLY fires when Panasonic ITSELF has already decided to launch State-3 (dec==8/9)
     *     in the WRONG direction opposite to our fresh Core-2 depth prior:
     *       * dec==9 (FAR) while du >= +36 (NEAR) -> flip immediately to 8 (NEAR)
     *       * dec==8 (NEAR) while du <= -28 (FAR) -> flip immediately to 9 (FAR)
     *   - Works identically for normal (near_sign=+1) and inverted-encoder (near_sign=-1) lenses! */
    int depth_fresh = (s_depth_on && s_depth_ws && s_depth_ws->ready &&
                       s_depth_ws->res_valid != 0u && (now_ms - s_depth_ws->done_ms) <= 450u) ? 1 : 0;
    int32_t du_enc = depth_fresh ? s_depth_ws->du_q8 : 0;
    int32_t abs_du = (du_enc < 0) ? -du_enc : du_enc;

    if (depth_fresh && (dec == 8u || dec == 9u)) {
        if (dec == 9u && du_enc >= 36 && can_fwd) {
            s_last_s3_jump_ms = now_ms;
            s_s3_launch_abs_du = abs_du;
            g_aft_telem.depth_vetoes++;
            return 8u; /* Veto wrong-way FAR sweep -> direct NEAR! */
        }
        if (dec == 8u && du_enc <= -28 && can_bwd) {
            s_last_s3_jump_ms = now_ms;
            s_s3_launch_abs_du = abs_du;
            g_aft_telem.depth_vetoes++;
            return 9u; /* Veto wrong-way NEAR sweep -> direct FAR! */
        }
    }

    /* Stage-D v13.0 Temporal Foreground-Entry Fast-Launch ("FG_APPEAR"):
     *   Fixes the 1.5s confused State-2 wobble when a NEW object enters in front of a sharp
     *   background (where State-2's tiny +/-150-step wobble cannot see the bokeh foreground
     *   while background edges keep voting 0101).
     *   ZERO static matte-foreground false jumps because ALL 5 invariants must hold:
     *     1) Fresh Core-2 depth & DC-invariant temporal ROI SAD against settled y_ref
     *     2) Lens still near locked background plane (|bus_pos - y_ref_pos| <= 1600) & can_fwd
     *     3) Real new visual appearance in center ROI (roi_sad >= 14, localized vs border)
     *     4) Optical contrast drop (>=28% below c_ref / opt_defocus) + du >= +42,
     *        OR strong positive depth jump (du >= +56 & du - du_ref >= +24 & roi_sad >= 18)
     *     5) Strictly one-shot: immediately invalidates y_ref_valid on launch! */
    AftZoneObs obs;
    aft_observe_49zones(&obs);
    int opt_defocus = (aft_eval_opt_defocus(&obs) || s_rl.opt_defocus != 0u) ? 1 : 0;
    int c_drop_28   = (obs.peak_c >= 64 && s_rl.c_ref >= 500 && (obs.peak_c * 100) < (s_rl.c_ref * 72)) ? 1 : 0;

    if (depth_fresh && s_depth_ws->y_ref_valid != 0u && s_depth_ws->sad_valid != 0u &&
        (now_ms - s_depth_ws->sad_ms) <= 350u && can_fwd &&
        (now_ms - s_last_s3_jump_ms) >= 600u &&
        (s_s3_prev_ms == 0u || (now_ms - s_s3_prev_ms) >= 400u)) {
        int32_t dpos_bg = bus_pos - s_depth_ws->y_ref_pos;
        if (dpos_bg < 0) dpos_bg = -dpos_bg;
        int32_t rsad = s_depth_ws->roi_sad;
        int32_t bsad = s_depth_ws->border_sad;
        int32_t d_du = du_enc - s_depth_ws->du_ref_q8;
        int localized_entry = (rsad >= 14 && (rsad >= 18 || (rsad * 2) >= (bsad * 3))) ? 1 : 0;
        int fg_near_ev = (((opt_defocus || c_drop_28) && du_enc >= 42) ||
                          (du_enc >= 56 && d_du >= 24 && rsad >= 18)) ? 1 : 0;
        if (dpos_bg <= 1600 && localized_entry && fg_near_ev) {
            s_depth_ws->y_ref_valid = 0u; /* Strictly one-shot! */
            s_last_s3_jump_ms = now_ms;
            s_dec_streak = 0u;
            s_s4_subj_wake = 0u;
            s_s3_launch_abs_du = abs_du;
            g_aft_telem.depth_guides++;
            return 8u; /* Immediate NEAR State-3 jump onto newly arrived foreground object! */
        }
    }

    /* Strict clean unidirectional vote check: ZERO opposing bits in 4-frame window */
    int fwd_clean = (dec == 4u && (v_bwd & 0x0Fu) == 0u && rl_popcount8((uint8_t)(v_fwd & 0x0Fu)) >= 3);
    int bwd_clean = (dec == 5u && (v_fwd & 0x0Fu) == 0u && rl_popcount8((uint8_t)(v_bwd & 0x0Fu)) >= 3);

    if (fwd_clean) {
        if (s_dec_last_dir == 4u) {
            if (s_dec_streak < 16u) s_dec_streak++;
        } else {
            s_dec_last_dir = 4u;
            s_dec_streak = 1u;
        }
    } else if (bwd_clean) {
        if (s_dec_last_dir == 5u) {
            if (s_dec_streak < 16u) s_dec_streak++;
        } else {
            s_dec_last_dir = 5u;
            s_dec_streak = 1u;
        }
    } else {
        s_dec_streak = 0u;
        s_dec_last_dir = 0u;
        return dec;
    }

    /* Post-S3 Refractory Guard (250 ms): prevents S2<->S3 limit cycles while enabling
     * snappy rapid back-and-forth near<->far pulls! */
    if (s_s3_prev_ms != 0u && (now_ms - s_s3_prev_ms) < 250u)
        return dec;

    int32_t dfd_tgt = (int32_t)rd32(VA_AF_DFD_TGT1);
    int recent_s4 = ((s_s4_breakout_ms != 0u && (now_ms - s_s4_breakout_ms) <= 300u) ||
                     (s_s4_prev_ms != 0u && (now_ms - s_s4_prev_ms) <= 250u)) ? 1 : 0;

    int dfd_far = 0;
    int dfd_fresh = aft_check_fresh_dfd(now_ms, dfd_tgt, lim_lo, lim_hi, bounds_ok);
    if (dfd_fresh && bounds_ok) {
        int32_t signed_d = dfd_tgt - bus_pos;
        int same_dir = 0;
        if (dec == 4u)
            same_dir = (near_sign > 0) ? (signed_d > 0) : (signed_d < 0);
        else
            same_dir = (near_sign > 0) ? (signed_d < 0) : (signed_d > 0);
        int32_t abs_d = (signed_d < 0) ? -signed_d : signed_d;
        int32_t far_th = amp_unit * 10;
        int32_t stroke_th = stroke >> 4; /* 6.25% of lens stroke */
        if (stroke_th > far_th) far_th = stroke_th;
        if (same_dir && abs_d >= far_th) dfd_far = 1;
    }

    /* Stage-D v13.0 Sustained-Crawl Fast-Jump (eliminates 0.66s..2.29s State-2 crawls!):
     *   A) 6-frame pure unidirectional votes (0x3F / 0x00) + verified lens displacement
     *      >= max(220, 2*amp_unit) in the exact vote direction -> unconditional S2->S3 launch!
     *   B) 4-frame pure unidirectional votes (0x0F / 0x00) corroborated by agreeing Core-2 depth
     *      (du>=+24 for NEAR, du<=-20 for FAR) -> 67ms ultra-fast S2->S3 launch! */
    int32_t moved_s = bus_pos - s_rl.anchor_pos;
    int32_t move_min = amp_unit * 2;
    if (move_min < 220) move_min = 220;
    int pure3_fwd = (dec == 4u && (v_fwd & 0x07u) == 0x07u && (v_bwd & 0x07u) == 0u);
    int pure3_bwd = (dec == 5u && (v_bwd & 0x07u) == 0x07u && (v_fwd & 0x07u) == 0u);
    int pure4_fwd = (dec == 4u && (v_fwd & 0x0Fu) == 0x0Fu && (v_bwd & 0x0Fu) == 0u);
    int pure4_bwd = (dec == 5u && (v_bwd & 0x0Fu) == 0x0Fu && (v_fwd & 0x0Fu) == 0u);
    int pure6_fwd = (dec == 4u && (v_fwd & 0x3Fu) == 0x3Fu && (v_bwd & 0x3Fu) == 0u);
    int pure6_bwd = (dec == 5u && (v_bwd & 0x3Fu) == 0x3Fu && (v_fwd & 0x3Fu) == 0u);
    int moved_fwd = (near_sign > 0) ? (moved_s >= move_min) : (moved_s <= -move_min);
    int moved_bwd = (near_sign > 0) ? (moved_s <= -move_min) : (moved_s >= move_min);
    int depth_agree_fwd = (depth_fresh && du_enc >= 24) ? 1 : 0;
    int depth_agree_bwd = (depth_fresh && du_enc <= -20) ? 1 : 0;
    int depth_strong_fwd = (depth_fresh && du_enc >= 40) ? 1 : 0;
    int depth_strong_bwd = (depth_fresh && du_enc <= -32) ? 1 : 0;

    int crawl_promote = ((pure6_fwd && moved_fwd) || (pure6_bwd && moved_bwd) ||
                         (pure4_fwd && depth_agree_fwd) || (pure4_bwd && depth_agree_bwd) ||
                         (pure3_fwd && depth_strong_fwd && (moved_fwd || recent_s4)) ||
                         (pure3_bwd && depth_strong_bwd && (moved_bwd || recent_s4))) ? 1 : 0;

    if (!opt_defocus && !recent_s4 && !dfd_far && !crawl_promote)
        return dec;

    int snr_ready = (!s_rl.inited || s_rl.full_amp_cnt >= 2u || dfd_far || crawl_promote ||
                     (recent_s4 && s_s4_subj_wake != 0u)) ? 1 : 0;
    if (!snr_ready)
        return dec;

    uint8_t req = (crawl_promote || opt_defocus || recent_s4) ? 2u : 3u;
    if ((crawl_promote || s_dec_streak >= req) && (now_ms - s_last_s3_jump_ms) >= 300u) {
        if (dec == 4u && can_fwd) {
            s_last_s3_jump_ms = now_ms;
            s_dec_streak = 0u;
            s_s4_subj_wake = 0u;
            s_s3_launch_abs_du = depth_fresh ? abs_du : 256;
            g_aft_telem.fast_releases++;
            return 8u; /* Immediate State-3 Forward Focus Jump */
        }
        if (dec == 5u && can_bwd) {
            s_last_s3_jump_ms = now_ms;
            s_dec_streak = 0u;
            s_s4_subj_wake = 0u;
            s_s3_launch_abs_du = depth_fresh ? abs_du : 256;
            g_aft_telem.fast_releases++;
            return 9u; /* Immediate State-3 Backward Focus Jump */
        }
    }
    return dec;
}

static uint32_t aft_hook_s2_decide_a(void) {
    return aft_s2_decide_common(s_next_s2_decide_a);
}

static uint32_t aft_hook_s2_decide(void) {
    return aft_s2_decide_common(s_next_s2_decide);
}

/* ============================================================================
 * Stage-B Layer 3A: Photometric-Invariant & Noise-Adaptive State-4 Breakout
 * Hooked at 0x065FE542 (multi-area) & 0x065FE57E (single-area) -> 0x065FDFF8.
 * Genuinely improves upon Panasonic's 20..60f debounce & -67% noise floor WITHOUT
 * sacrificing LED flicker or high-ISO noise immunity:
 *   1) Photometric Invariant: HF/(HF+LF) ratio is invariant to 50/60Hz LED flicker &
 *      AE gain steps, but collapses sharply under optical bokeh (low-pass filter).
 *   2) Common-Mode Spatial Rejection: compares locked zone ratio vs 49-zone global
 *      energy ratio. Pure global flicker moves both together -> vetoed!
 *      Localized foreground/center entry drops zone while background holds -> 50ms exit!
 *   3) Online Adaptive Noise Floor (s_s4_noise_q8): tight & fast in clean light,
 *      automatically widens threshold in ISO 51200 dark scenes -> zero false wakeups.
 * ============================================================================ */
static uint32_t aft_s4_pdaf_check(uint32_t zone_idx, uint32_t raw_frames,
                                  uint32_t (*next_fn)(uint32_t, uint32_t)) {
    if (s_mode != AFT_MODE_STAGE_B || !s_damper_on ||
        rd32(VA_BUS_HALF_SHUTTER) != 0u || zone_idx >= 49u) {
        return next_fn ? next_fn(zone_idx, raw_frames) : 0u;
    }

    uint32_t now_ms = rd32(VA_AF_CAM_MS);
    if ((now_ms - s_s4_prev_ms) > 120u) {
        /* Fresh State-4 lock session: latch multi-zone baseline & CDNN subject presence */
        for (int i = 0; i < 49; ++i) {
            s_s4_lock_c[i] = 0u;
            s_s4_lock_sharp[i] = 0u;
            s_s4_prev_c[i] = 0u;
            s_s4_drop_cnt[i] = 0u;
        }
        AftZoneObs init_obs;
        aft_observe_49zones(&init_obs);
        s_s4_lock_glob       = init_obs.glob_c;
        s_s4_lock_nact       = init_obs.n_active;
        s_s4_lock_peak_c     = init_obs.peak_c;
        s_s4_lock_peak_sharp = init_obs.peak_sharp;
        s_s4_obs_ms     = now_ms;
        s_s4_obs_glob   = init_obs.glob_c;
        s_s4_obs_spread = 0;
        s_s4_obs_nact   = init_obs.n_active;
        s_s4_noise_q8   = rl_clamp_i32(s_rl.noise_q8, 6, 48);
        if (s_depth_ws) {
            s_depth_ws->fg_s4_streak = 0u;
            int32_t cur_pos = (int32_t)rd32(VA_BUS_FOCUS_POS);
            int32_t dpos = cur_pos - s_depth_ws->y_ref_pos;
            if (dpos < 0) dpos = -dpos;
            /* Preserve valid y_ref if lens is on the SAME focus plane (fixes Event-1 wipe!);
             * otherwise invalidate & immediately snapshot on Frame 1! */
            if (!s_depth_ws->y_ref_valid || dpos > 800) {
                s_depth_ws->y_ref_valid = 0u;
                aft_depth_kick_ex(now_ms, 1, 2u);
            }
        }

        int16_t init_cx = 0, init_cy = 0;
        if (aft_read_cdnn_subject(&init_cx, &init_cy)) {
            s_s4_had_subj = 1u;
            s_s4_subj_cx  = init_cx;
            s_s4_subj_cy  = init_cy;
        } else {
            s_s4_had_subj = 0u;
            s_s4_subj_cx  = 0;
            s_s4_subj_cy  = 0;
        }
        s_s4_subj_in_cnt = 0u;
        s_s4_subj_obs_ms = now_ms;
    }
    s_s4_prev_ms = now_ms;

    /* Asymmetric Subject-Arrival Wakeup ("Fast-In, Patient-Out", checked once per frame):
     *   - Fast-In  (background -> new CDNN subject arrives, OR subject switches >=64px):
     *     breaks out of State 4 in 3-4 frames (~50-67ms) with ZERO face-size geometry!
     *   - Patient-Out (locked subject blinks / turns head / passerby occludes -> flag==0):
     *     DOES NOT force breakout -> preserves full ~0.8-1.2s stability! */
    if (s_s4_subj_obs_ms != now_ms) {
        s_s4_subj_obs_ms = now_ms;
        int16_t cx = 0, cy = 0;
        int has_subj = aft_read_cdnn_subject(&cx, &cy);
        int subj_trigger = 0;
        if (!s_s4_had_subj && has_subj) {
            if (s_s4_subj_in_cnt < 16u) s_s4_subj_in_cnt++;
            if (s_s4_subj_in_cnt >= 3u) subj_trigger = 1;
        } else if (s_s4_had_subj && has_subj) {
            int32_t dx = (int32_t)cx - (int32_t)s_s4_subj_cx;
            int32_t dy = (int32_t)cy - (int32_t)s_s4_subj_cy;
            if (dx < 0) dx = -dx;
            if (dy < 0) dy = -dy;
            if (dx >= 64 || dy >= 48) {
                if (s_s4_subj_in_cnt < 16u) s_s4_subj_in_cnt++;
                if (s_s4_subj_in_cnt >= 4u) subj_trigger = 1;
            } else {
                s_s4_subj_in_cnt = 0u;
                /* Smoothly track gradual subject pan without false breakout */
                s_s4_subj_cx = (int16_t)(((int32_t)s_s4_subj_cx * 7 + (int32_t)cx) >> 3);
                s_s4_subj_cy = (int16_t)(((int32_t)s_s4_subj_cy * 7 + (int32_t)cy) >> 3);
            }
        } else {
            /* Patient-Out: locked subject vanished (head turn/blink) -> reset counter, DO NOT unlock! */
            s_s4_subj_in_cnt = 0u;
        }
        if (subj_trigger) {
            g_aft_telem.s4_band_calls++;
            g_aft_telem.s4_subj_wakes++;
            s_s4_breakout_ms = now_ms;
            s_s4_subj_wake   = 1u;
            s_s4_pre_c       = (int32_t)s_s4_lock_c[zone_idx];
            s_s4_pre_sharp   = (int32_t)s_s4_lock_sharp[zone_idx];
            s_s4_subj_in_cnt = 0u;
            s_s4_had_subj    = 1u;
            s_s4_subj_cx     = cx;
            s_s4_subj_cy     = cy;
            aft_depth_kick(now_ms, 1);
            return 1u;
        }
    }

    uint32_t zb = VA_AF_49ZONE_BASE + zone_idx * AF_ZONE_STRIDE;
    int32_t hf = (int32_t)rd16(zb + 0x22u);
    int32_t lf = (int32_t)rd16(zb + 0xB6u);
    int32_t c_now = hf + lf;
    if (c_now > 65535) c_now = 65535;
    int32_t sharp_now = aft_sharp_q8(hf, lf);

    if (s_s4_lock_c[zone_idx] == 0u) {
        s_s4_lock_c[zone_idx]     = (uint16_t)(c_now > 0 ? c_now : 1);
        s_s4_lock_sharp[zone_idx] = (uint16_t)sharp_now;
        s_s4_prev_c[zone_idx]     = (uint16_t)c_now;
        s_s4_drop_cnt[zone_idx]   = 0u;
        return next_fn ? next_fn(zone_idx, raw_frames) : 0u;
    }

    int32_t c_ref     = (int32_t)s_s4_lock_c[zone_idx];
    int32_t sharp_ref = (int32_t)s_s4_lock_sharp[zone_idx];
    int32_t prev_c    = (int32_t)s_s4_prev_c[zone_idx];
    s_s4_prev_c[zone_idx] = (uint16_t)c_now;

    /* Update online State-4 noise estimator on non-step frames (ignores sudden hand-in!) */
    if (c_ref >= 300) {
        int32_t step_d = c_now - prev_c;
        if (step_d < 0) step_d = -step_d;
        int32_t step_q8 = (step_d << 8) / c_ref;
        if (step_q8 < 72) {
            s_s4_noise_q8 = rl_clamp_i32((s_s4_noise_q8 * 15 + step_q8) >> 4, 4, 80);
        }
    }

    /* Cache 49-zone global sum AND cross-zone spatial ratio spread once per frame */
    if (s_s4_obs_ms != now_ms) {
        AftZoneObs cur_obs;
        aft_observe_49zones(&cur_obs);
        int32_t min_r = 10000;
        int32_t max_r = 0;
        uint8_t n_latched = 0u;
        for (uint32_t zi = 0u; zi < 49u; ++zi) {
            int32_t ref_i = (int32_t)s_s4_lock_c[zi];
            if (ref_i >= 500) {
                uint32_t zbi = VA_AF_49ZONE_BASE + zi * AF_ZONE_STRIDE;
                int32_t ci = (int32_t)rd16(zbi + 0x22u) + (int32_t)rd16(zbi + 0xB6u);
                int32_t ri = (ci << 8) / ref_i;
                if (ri > 1024) ri = 1024;
                if (ri < min_r) min_r = ri;
                if (ri > max_r) max_r = ri;
                n_latched++;
            }
        }
        s_s4_obs_ms     = now_ms;
        s_s4_obs_glob   = cur_obs.glob_c;
        s_s4_obs_spread = (n_latched >= 2u && max_r >= min_r) ? (max_r - min_r) : 0;
        s_s4_obs_nact   = cur_obs.n_active;
    }

    int32_t diff = c_now - c_ref;
    if (diff < 0) diff = -diff;
    int32_t rel_q8 = (c_ref >= 300) ? ((diff << 8) / c_ref) : 0;

    int32_t dsharp_q8 = sharp_now - sharp_ref;
    if (dsharp_q8 < 0) dsharp_q8 = -dsharp_q8;

    int32_t sdiff_q8 = 0;
    int pure_flicker = 0;
    if (c_ref >= 300 && s_s4_lock_glob >= 800 && s_s4_lock_nact >= 2u && s_s4_obs_nact >= 2u) {
        int32_t z_ratio = (c_now << 8) / c_ref;
        int32_t g_ratio = (s_s4_obs_glob << 8) / s_s4_lock_glob;
        sdiff_q8 = z_ratio - g_ratio;
        if (sdiff_q8 < 0) sdiff_q8 = -sdiff_q8;
        int32_t g_dev = g_ratio - 256;
        if (g_dev < 0) g_dev = -g_dev;
        /* True global LED flicker / AE exposure step requires ALL 4 physical invariants:
         *  1) Moderate amplitude (<45%): deep sustained hand-in drops are NEVER vetoed
         *  2) Global scene shifted >=16%
         *  3) Frame-wide spatial uniformity: ALL active zones scaled in lockstep
         *     (sdiff < 9% AND cross-zone max-min spread < 14%)
         *  4) Photometric-invariant HF/(HF+LF) sharpness preserved (< 6% shift) */
        if (rel_q8 < 115 && g_dev >= 42 && sdiff_q8 < 24 &&
            s_s4_obs_spread < 36 && dsharp_q8 < 16) {
            pure_flicker = 1;
        }
    }

    /* Adaptive k-sigma noise-gated physical defocus evidence:
     * Clean bright light (noise_q8~4 = 1.5%): th_rel=36 (14% = 9*sigma), th_sdiff=32 (12.5%)
     * -> right outside Panasonic's bright ±10% band with 0 false static triggers!
     * High-ISO 51200 dark (noise_q8~25 = 10%): th_rel=125 (49%), th_sdiff=100 (39%) -> 0 false wakeups! */
    int32_t noise    = s_s4_noise_q8;
    int32_t th_rel   = rl_clamp_i32(noise * 4, 32, 96);
    int32_t th_sdiff = rl_clamp_i32(noise * 3, 28, 96);
    int32_t th_sharp = rl_clamp_i32(noise * 2, 20, 56);

    int confirmed_defocus = 0;
    if (!pure_flicker && c_ref >= 300) {
        if (rel_q8 >= th_rel ||
            sdiff_q8 >= th_sdiff ||
            (dsharp_q8 >= th_sharp && rel_q8 >= 24)) {
            confirmed_defocus = 1;
        }
    }

    if (confirmed_defocus) {
        int8_t dir = (c_now >= c_ref) ? 1 : -1;
        int8_t cur = s_s4_drop_cnt[zone_idx];
        if (dir > 0)
            cur = (cur > 0) ? (int8_t)((cur < 16) ? (cur + 1) : 16) : 1;
        else
            cur = (cur < 0) ? (int8_t)((cur > -16) ? (cur - 1) : -16) : -1;
        s_s4_drop_cnt[zone_idx] = cur;
        int8_t req_f = (rel_q8 >= 72) ? 2 : 3; /* Deep >=28% blur wakes in 33ms (2f), else 50ms (3f) */
        if (cur >= req_f || cur <= -req_f) {
            /* Immediate verified optical breakout! */
            g_aft_telem.s4_band_calls++;
            g_aft_telem.last_s4_scale_q8 = (uint16_t)rel_q8;
            s_s4_breakout_ms = now_ms;
            s_s4_subj_wake   = 0u;
            s_s4_pre_c       = c_ref;
            s_s4_pre_sharp   = sharp_ref;
            s_s4_drop_cnt[zone_idx] = 0;
            s_s4_lock_c[zone_idx]   = 0u;
            aft_depth_kick(now_ms, 1);
            return 1u;
        }
    } else {
        s_s4_drop_cnt[zone_idx] = 0;
    }

    /* NEVER slow down Panasonic's State-4 exit on normal scenes! Only extend on verified pure LED flicker! */
    uint32_t adj = raw_frames;
    if (pure_flicker && raw_frames > 0u && raw_frames <= 60u) {
        adj = raw_frames + (raw_frames >> 1);
        if (adj > 90u) adj = 90u;
    }
    return next_fn ? next_fn(zone_idx, adj) : 0u;
}

static uint32_t aft_hook_s4_exit_multi(uint32_t zone_idx, uint32_t raw_frames) {
    return aft_s4_pdaf_check(zone_idx, raw_frames, s_next_s4_multi);
}

static uint32_t aft_hook_s4_exit_single(uint32_t zone_idx, uint32_t raw_frames) {
    return aft_s4_pdaf_check(zone_idx, raw_frames, s_next_s4_single);
}

static uint32_t aft_hook_s4_exit_track(uint32_t zone_idx, uint32_t raw_frames) {
    return aft_s4_pdaf_check(zone_idx, raw_frames, s_next_s4_track);
}

/* Universal Master State-4 60Hz Hook (0x06606A18 -> 0x065FE2C0, ALL Video AF Area modes!):
 * When *(uint8_t *)0x08B30DD0 is 0 or 3 (Video AF-C Multi/1-Area/Zone!), Panasonic skips
 * 0x065FE542/57E/5BC completely. This master hook closes that blind spot cleanly:
 * delegates to 0x065FE2C0 first; if Panasonic stays in State 4 (ret==4) in Video AF-C,
 * runs our exact flicker-immune & asymmetric Fast-In/Patient-Out evaluator and returns 0
 * (immediate ST 4->0->2 wakeup in 50ms) ONLY on verified optical blur or subject entry! */
static uint32_t aft_hook_s4_master(void) {
    uint32_t ret = s_next_s4_master ? s_next_s4_master() : 4u;
    if (ret != 4u || s_mode != AFT_MODE_STAGE_B || !s_damper_on ||
        rd32(VA_BUS_HALF_SHUTTER) != 0u) {
        return ret;
    }
    uint32_t now_ms = rd32(VA_AF_CAM_MS);

    /* Stage-D v13.0 Core-2 Lightweight State-4 Foreground Watch (ALL AF modes, ~1.1ms on Core 2!):
     * Catches a newly appearing center foreground object even when Panasonic's 11 monitored zones
     * (0..10) sit on the unoccluded background! Requires localized center change (roi_sad >= 16 &
     * roi_sad*2 >= border_sad*3, DC-invariant -> immune to AE/flicker/panning) + near depth! */
    if (s_depth_on && s_depth_ws && s_depth_ws->ready) {
        if ((now_ms - s_s4_depth_poll_ms) >= 120u) {
            s_s4_depth_poll_ms = now_ms;
            aft_depth_kick_ex(now_ms, 0, 1u);
        }
        if (s_depth_ws->y_ref_valid != 0u && s_depth_ws->sad_valid != 0u &&
            (now_ms - s_depth_ws->sad_ms) <= 300u &&
            s_depth_ws->res_valid != 0u && (now_ms - s_depth_ws->done_ms) <= 350u) {
            int32_t rsad = s_depth_ws->roi_sad;
            int32_t bsad = s_depth_ws->border_sad;
            if (rsad >= 16 && (rsad * 2) >= (bsad * 3) && s_depth_ws->du_q8 >= 48) {
                if (s_depth_ws->fg_s4_streak < 8u) s_depth_ws->fg_s4_streak++;
                if (s_depth_ws->fg_s4_streak >= 2u) {
                    s_depth_ws->fg_s4_streak = 0u;
                    g_aft_telem.s4_band_calls++;
                    s_s4_breakout_ms = now_ms;
                    s_s4_subj_wake   = 0u;
                    s_s4_pre_c       = s_s4_lock_peak_c;
                    s_s4_pre_sharp   = s_s4_lock_peak_sharp;
                    return 0u; /* Immediate ST 4->0->2 wakeup onto newly appeared center object! */
                }
            } else {
                s_depth_ws->fg_s4_streak = 0u;
            }
        }
    }

    uint8_t s4_sub = rd8(VA_AF_S4_SUBMODE);
    if (s4_sub == 1u || s4_sub == 2u || s4_sub == 4u || s4_sub == 5u) {
        return ret; /* Already handled natively by 0x065FE542/57E/5BC inside 0x065FE2C0 */
    }

    /* Latch ALL active zones on fresh State-4 entry so cross-zone flicker spread & localized
     * occlusion detection work identically to Panasonic's multi-zone loop (0x065FE53C..62)! */
    int need_prime = (s_s4_prev_ms == 0u || (now_ms - s_s4_prev_ms) > 200u) ? 1 : 0;
    if (need_prime) {
        AftZoneObs obs;
        aft_observe_49zones(&obs);
        uint32_t seed_z = (obs.peak_z < 49u) ? (uint32_t)obs.peak_z : 0u;
        (void)aft_s4_pdaf_check(seed_z, 40u, 0);
        for (uint32_t zi = 0u; zi < 49u; ++zi) {
            if (s_s4_lock_c[zi] == 0u) {
                uint32_t zbi = VA_AF_49ZONE_BASE + zi * AF_ZONE_STRIDE;
                int32_t hfi = (int32_t)rd16(zbi + 0x22u);
                int32_t lfi = (int32_t)rd16(zbi + 0xB6u);
                int32_t ci  = hfi + lfi;
                if (ci >= 500) {
                    if (ci > 65535) ci = 65535;
                    s_s4_lock_c[zi]     = (uint16_t)ci;
                    s_s4_lock_sharp[zi] = (uint16_t)aft_sharp_q8(hfi, lfi);
                    s_s4_prev_c[zi]     = (uint16_t)ci;
                }
            }
        }
        return 4u;
    }

    /* Evaluate every latched active zone (1 zone in 1-Area, ~11 in Multi-Area -> <15 us!) */
    uint32_t checked = 0u;
    for (uint32_t zi = 0u; zi < 49u; ++zi) {
        if (s_s4_lock_c[zi] >= 300u) {
            checked++;
            if (aft_s4_pdaf_check(zi, 40u, 0) != 0u)
                return 0u; /* Verified 50ms breakout: ST 4 -> 0 -> 2! */
        }
    }
    if (checked == 0u) {
        AftZoneObs obs;
        aft_observe_49zones(&obs);
        if (aft_s4_pdaf_check((obs.peak_z < 49u) ? (uint32_t)obs.peak_z : 0u, 40u, 0) != 0u)
            return 0u;
    }
    return 4u;
}

/* ============================================================================
 * Stage-C Layer 3C: 60Hz State-3 Real-Time Peak Observer & Official DFD Revival
 * Hooked at 0x065FEF2E (BL #0x06623774, called every 60Hz frame in Video State 3).
 *   1) Contract-Safe: ALWAYS delegates to & returns Panasonic's 0x06623774 unmodified
 *      so internal peak_pos (+0x80) / peak_zone (+0x7A) state stays 100% intact.
 *   2) 60Hz Optical Tracking: feeds s_s3_climbing & s_s3_post_peak at 16.7ms cadence
 *      (eliminating the 150-250ms blind gap between LENS_CMD 0x1D speed updates).
 *   3) Mid-Sweep Official DFD Revival: clears Panasonic's one-shot [0x08A94940+0x1D]
 *      flag (max 2x per sweep, after >=12.5% stroke or >=220ms) when DFD_TGT1 is stale,
 *      letting hardware dfd_zm + native lens PSF LUT re-solve mid-sweep!
 * ============================================================================ */
static void aft_s3_sync_session(uint32_t now_ms, int32_t bus_pos, int32_t c_now) {
    uint32_t last_s3 = (s_s3_peak_ms > s_s3_prev_ms) ? s_s3_peak_ms : s_s3_prev_ms;
    int fresh_s3 = 0;
    if (last_s3 == 0u || (now_ms - last_s3) > 1500u) {
        fresh_s3 = 1;
    } else if ((s_rl.prev_ms != 0u && (int32_t)(s_rl.prev_ms - last_s3) > 0) ||
               (s_s4_prev_ms != 0u && (int32_t)(s_s4_prev_ms - last_s3) > 0)) {
        fresh_s3 = 1;
    }
    if (fresh_s3) {
        s_s3_start_c     = c_now;
        s_s3_peak_c      = c_now;
        s_s3_prev_c      = c_now;
        s_s3_climbing    = 0u;
        s_s3_post_peak   = 0u;
        s_s3_fall_cnt    = 0u;
        s_s3_dfd_retries = 0u;
        s_s3_init_dir    = 0;
        s_s3_reversed    = 0u;
        s_s3_dfd_try_ms  = now_ms;
        s_s3_dfd_try_pos = bus_pos;
    } else if (c_now > s_s3_peak_c) {
        s_s3_peak_c = c_now;
        s_s3_fall_cnt = 0u;
        s_s3_post_peak = 0u;
    }
}

static uint32_t aft_hook_s3_peak(uint32_t mode) {
    uint32_t ret = s_next_s3_peak ? s_next_s3_peak(mode) : 0u;
    if (s_mode != AFT_MODE_STAGE_B || !s_damper_on ||
        rd32(VA_BUS_HALF_SHUTTER) != 0u || rd8(VA_AF_MAIN_STATE) != 3u) {
        return ret;
    }

    uint32_t now_ms = rd32(VA_AF_CAM_MS);
    int32_t bus_pos = (int32_t)rd32(VA_BUS_FOCUS_POS);
    AftZoneObs obs;
    aft_observe_49zones(&obs);
    int32_t c_now = obs.peak_c;

    aft_s3_sync_session(now_ms, bus_pos, c_now);
    s_s3_peak_ms = now_ms;
    g_aft_telem.s3_peak_calls++;

    /* 60Hz climb & peak-crest tracking (noise-gated so high-ISO jitter never triggers!) */
    int32_t rise_req = s_s3_start_c >> 2;
    if (rise_req < 256) rise_req = 256;
    if (s_s3_peak_c >= 600 && s_s3_peak_c > (s_s3_start_c + rise_req)) {
        s_s3_climbing = 1u;
        int32_t noise = rl_clamp_i32(s_rl.noise_q8, 4, 64);
        int32_t drop_q8 = rl_clamp_i32(noise * 3, 20, 72); /* 8%..28% below peak */
        int32_t crest_th = (s_s3_peak_c * (256 - drop_q8)) >> 8;
        if (c_now < crest_th && c_now < s_s3_prev_c) {
            if (s_s3_fall_cnt < 8u) s_s3_fall_cnt++;
            if (s_s3_fall_cnt >= 2u) s_s3_post_peak = 1u;
        } else if (c_now >= s_s3_prev_c) {
            s_s3_fall_cnt = 0u;
        }
    }
    s_s3_prev_c = c_now;

    /* Mid-Sweep Official Hardware DFD Revival:
     * If Panasonic's one-shot DFD gate ([0x08A94940+0x1D]==1) locked out early while
     * heavily defocused and DFD_TGT1 is still stale, re-arm it once after >=12.5% stroke
     * or >=220ms so hardware dfd_zm + lens PSF LUT can re-solve mid-sweep! */
    if (ret == 0u && s_s3_dfd_retries < 2u && rd8(VA_AF_S3_DFD_DONE) != 0u) {
        int32_t lim_lo = 0, lim_hi = 0, stroke = 0;
        int bounds_ok = aft_read_lens_bounds(&lim_lo, &lim_hi, &stroke, 0);
        int32_t raw_dfd = (int32_t)rd32(VA_AF_DFD_TGT1);
        int dfd_fresh = aft_check_fresh_dfd(now_ms, raw_dfd, lim_lo, lim_hi, bounds_ok);
        if (!dfd_fresh) {
            int32_t moved = bus_pos - s_s3_dfd_try_pos;
            if (moved < 0) moved = -moved;
            int32_t move_th = bounds_ok ? (stroke >> 3) : 3000;
            if (move_th < 400) move_th = 400;
            if (moved >= move_th || (now_ms - s_s3_dfd_try_ms) >= 220u) {
                wr8(VA_AF_S3_DFD_DONE, 0u);
                s_s3_dfd_retries++;
                s_s3_dfd_try_ms  = now_ms;
                s_s3_dfd_try_pos = bus_pos;
                g_aft_telem.s3_dfd_revives++;
            }
        }
    }

    return ret;
}

/* ============================================================================
 * Stage-C Layer 3B: Two-Phase Certified-Safe Video Transit + Kinematic S3 Brake
 * Intercepts LENS_CMD 0x1D strictly in Video AF-C State 3 (half_shutter == 0):
 *   - Phase 1 (Far Transit): when user's Video AF Speed menu is default/mid (0..+2,
 *     idx 5..7) and focus is far from peak (!climbing && !post_peak && dist > d_brake),
 *     smoothly elevates transit speed within Panasonic's certified +3 Video envelope
 *     (<= min(2.25x raw_spd, 1.5x stroke/s, 65000 st/s)). Slow-cinema menu (-5..-1)
 *     is 100% respected with ZERO boost!
 *   - Phase 2 (Low-Smear Kinematic Landing): on entering D_brake OR 60Hz climb/peak,
 *     immediately drops boost and applies constant-deceleration v ~ sqrt(dist/D_brake)
 *     down to [0.50x..1.00x] raw_spd so 60fps peak stop lands with ZERO overshoot!
 * ============================================================================ */
static void aft_hook_s3_lens_cmd(uint32_t cmd_id) {
    if (cmd_id == 0x1Du && s_mode == AFT_MODE_STAGE_B && s_damper_on &&
        rd32(VA_BUS_HALF_SHUTTER) == 0u && rd8(VA_AF_MAIN_STATE) == 3u) {
        uint32_t raw_spd = rd32(VA_BUS_DRV_SPD);
        if (raw_spd >= 200u && raw_spd <= 250000u) {
            uint32_t now_ms = rd32(VA_AF_CAM_MS);
            int32_t bus_pos = (int32_t)rd32(VA_BUS_FOCUS_POS);
            int32_t tgt_pos = (int32_t)rd32(VA_BUS_DRV_TGT);

            AftZoneObs obs;
            aft_observe_49zones(&obs);
            int32_t c_now = obs.peak_c;

            int32_t lim_lo = 0, lim_hi = 0, stroke = 0;
            int bounds_ok = aft_read_lens_bounds(&lim_lo, &lim_hi, &stroke, 0);

            aft_s3_sync_session(now_ms, bus_pos, c_now);
            s_s3_prev_ms = now_ms;

            int is_hard_stop = 0;
            if (bounds_ok) {
                int32_t stop_tol = stroke >> 8; /* ~0.4% of lens stroke */
                if (stop_tol < 128) stop_tol = 128;
                if (tgt_pos <= (lim_lo + stop_tol) || tgt_pos >= (lim_hi - stop_tol))
                    is_hard_stop = 1;
            }

            /* Compact transit-drop horizon: ~6% stroke (clamped [256..2000] steps).
             * On non-reversed forward legs we NEVER brake below Panasonic's raw_spd (Panasonic's
             * native peak-stop lands with 0..56 steps overshoot at 62,640 st/s!); we simply drop
             * boost cleanly back to 1.0x raw_spd when approaching d_brake or post-peak! */
            int32_t d_brake = bounds_ok ? rl_clamp_i32(stroke >> 4, 256, 2000) : 1200;

            int32_t signed_dist = tgt_pos - bus_pos;
            int32_t dist = (signed_dist < 0) ? -signed_dist : signed_dist;
            int8_t cur_dir = (signed_dist > 64) ? 1 : (signed_dist < -64) ? -1 : 0;
            if (cur_dir != 0) {
                if (s_s3_init_dir == 0)
                    s_s3_init_dir = cur_dir;
                else if (cur_dir != s_s3_init_dir)
                    s_s3_reversed = 1u; /* Reversal leg detected: lock transit boost OFF! */
            }

            /* Fallback climb/crest update in case 0x065FEF2E hasn't run yet on this tick */
            int32_t rise_req = s_s3_start_c >> 2;
            if (rise_req < 256) rise_req = 256;
            int crest_drop = (s_s3_peak_c >= 600 && s_s3_peak_c > (s_s3_start_c + rise_req) &&
                              c_now < ((s_s3_peak_c * 15) >> 4) && c_now < s_s3_prev_c) ? 1 : 0;
            if (s_s3_peak_c >= 600 && s_s3_peak_c > (s_s3_start_c + rise_req))
                s_s3_climbing = 1u;
            if (crest_drop)
                s_s3_post_peak = 1u;

            uint32_t out_spd = raw_spd;

            if (s_s3_reversed) {
                /* Gentle 0.78x damping ONLY on confirmed reversal legs to prevent double overshoot */
                out_spd = (raw_spd * 200u) >> 8;
                uint32_t min_spd = raw_spd >> 1;
                if (min_spd < 200u) min_spd = 200u;
                if (out_spd < min_spd) out_spd = min_spd;
                if (out_spd > raw_spd) out_spd = raw_spd;
            } else if (!s_s3_post_peak && !crest_drop && bounds_ok &&
                       (is_hard_stop || dist >= d_brake)) {
                /* Stage-D v13.0 Full-Envelope Certified Transit Boost:
                 * Eliminates Panasonic's 400ms half-speed (27k st/s) ramp-up by lifting slow
                 * forward commands up to Panasonic's certified 62k st/s envelope (100% respecting
                 * slow-cinema menu -5..-1 -> idx < 5 with ZERO boost!). */
                uint8_t spd_idx = rd8(VA_CFG_VID_AF_SPEED);
                uint32_t boost_q8 = 256u;
                if (spd_idx == 5u)      boost_q8 = 576u; /* 2.25x snappy transit */
                else if (spd_idx == 6u) boost_q8 = 448u; /* 1.75x */
                else if (spd_idx >= 7u && spd_idx <= 10u) boost_q8 = 346u; /* 1.35x */
                if (boost_q8 > 256u) {
                    uint32_t cand = (raw_spd * boost_q8) >> 8;
                    uint32_t safe_cap = (uint32_t)rl_clamp_i32(stroke * 2, 16000, 62000);
                    if (cand > safe_cap) cand = safe_cap;
                    if (cand > raw_spd)  out_spd = cand;
                }
            }
            s_s3_prev_c = c_now;

            if (out_spd != raw_spd) {
                *(volatile uint32_t *)VA_BUS_DRV_SPD = out_spd;
                if (out_spd < raw_spd) g_aft_telem.s3_braked_frames++;
                else                   g_aft_telem.s3_boosted_frames++;
            }
            s_rl.prev_pos = bus_pos;
            if (c_now >= 64) s_rl.c_prev = c_now;

            g_aft_telem.s3_cmd_calls++;
            g_aft_telem.last_s3_raw_spd = raw_spd;
            g_aft_telem.last_s3_out_spd = out_spd;
        }
    }
    if (s_next_s3_cmd)
        s_next_s3_cmd(cmd_id);
}

/* ============================================================================
 * Layer 2: State-2 Fixed-Point Q8 Leaky-Integrator + Hysteresis + Slew Damper
 * Hooked at 0x0661148E (sole BL callsite of 0x066267B8, void fn(void))
 * Verified across 10-seed x 6-scenario AF-Sim & QEMU Cortex-A7 AF-SIL.
 * ============================================================================ */
static void aft_hook_wobble_clamp(void) {
    if (s_next_wobble)
        s_next_wobble();

    volatile int16_t *p_amp   = (volatile int16_t *)VA_WOBBLE_AMP;
    volatile int16_t *p_shift = (volatile int16_t *)VA_WOBBLE_SHIFT;

    int32_t raw_amp   = (int32_t)(*p_amp);
    int32_t raw_shift = (int32_t)(*p_shift);

    g_aft_telem.wobble_calls++;
    g_aft_telem.last_raw_amp   = (int16_t)raw_amp;
    g_aft_telem.last_raw_shift = (int16_t)raw_shift;

    uint32_t half_shutter = rd32(VA_BUS_HALF_SHUTTER);
    g_aft_telem.last_video_gate = (half_shutter == 0u) ? 1u : 0u;

    if (s_mode <= AFT_MODE_OFF || s_mode >= AFT_MODE_COUNT || !s_damper_on || half_shutter != 0u) {
        s_mom = 0;
        s_osc = 0u;
        s_tracking = 0u;
        s_damp_lvl = 0u;
        s_prev_out_shift = (int16_t)raw_shift;
        g_aft_telem.last_out_amp   = (int16_t)raw_amp;
        g_aft_telem.last_out_shift = (int16_t)raw_shift;
        g_aft_telem.damp_lvl = 0u;
        return;
    }

    uint32_t now_ms  = rd32(VA_AF_CAM_MS);
    uint8_t  main_st = rd8(VA_AF_MAIN_STATE);
    uint8_t  v_fwd   = rd8(VA_WOBBLE_VOTE_FWD);
    uint8_t  v_bwd   = rd8(VA_WOBBLE_VOTE_BWD);
    uint8_t  v_hold  = rd8(VA_WOBBLE_VOTE_HOLD);

    uint32_t dt_ms = now_ms - s_prev_cam_ms;
    s_prev_cam_ms = now_ms;
    if (main_st != 2u) {
        s_mom = 0;
        s_osc = 0u;
        s_tracking = 0u;
        s_damp_lvl = 0u;
        s_prev_raw_shift = (int16_t)raw_shift;
        s_prev_out_shift = (int16_t)raw_shift;
        g_aft_telem.last_out_amp   = (int16_t)raw_amp;
        g_aft_telem.last_out_shift = (int16_t)raw_shift;
        g_aft_telem.damp_lvl = 0u;
        return;
    }

    /* Stage-A / Stage-B Zero-FPU INT8 Tiny-RNN branch (factory eep_fix) */
    if (s_mode == AFT_MODE_RL || s_mode == AFT_MODE_STAGE_B) {
        int32_t rl_amp = raw_amp;
        int32_t rl_shift = raw_shift;
        aft_rl_step_wobble(main_st, now_ms, raw_amp, raw_shift,
                           v_fwd, v_bwd, v_hold, &rl_amp, &rl_shift);
        if (rl_amp != raw_amp || rl_shift != raw_shift) {
            *p_amp   = (int16_t)rl_amp;
            *p_shift = (int16_t)rl_shift;
            g_aft_telem.damped_frames++;
        }
        g_aft_telem.last_out_amp   = (int16_t)rl_amp;
        g_aft_telem.last_out_shift = (int16_t)rl_shift;
        return;
    }

    const AftDamperCfg *cfg = &k_damper_cfg[s_mode];

    /* Soft-start on State-2 re-entry (e.g. State 4 -> State 2 focus check):
     * Pre-load oscillation guard so Frame 1 probes quietly without kicking
     * a locked lens 400-500 steps off focus. */
    if (dt_ms > 80u) {
        s_mom = 0;
        s_osc = cfg->soft_init_osc;
        s_tracking = 0u;
        s_prev_raw_shift = (int16_t)raw_shift;
        s_prev_out_shift = 0;
    }

    /* Instantaneous signed direction v in {-1, 0, +1} */
    int32_t v = 0;
    if (raw_shift > 0) {
        v = 1;
    } else if (raw_shift < 0) {
        v = -1;
    } else if ((v_fwd & 1u) != 0u && (v_bwd & 1u) == 0u) {
        v = 1;
    } else if ((v_bwd & 1u) != 0u && (v_fwd & 1u) == 0u) {
        v = -1;
    }

    int sign_flip = ((raw_shift > 0 && s_prev_raw_shift < 0) ||
                     (raw_shift < 0 && s_prev_raw_shift > 0));
    int alt_recent = (((v_fwd & 0x0Fu) != 0u) && ((v_bwd & 0x0Fu) != 0u));
    int uni4 = ((((v_fwd & 0x0Fu) == 0x0Fu) && ((v_bwd & 0x0Fu) == 0u)) ||
                (((v_bwd & 0x0Fu) == 0x0Fu) && ((v_fwd & 0x0Fu) == 0u)));
    s_prev_raw_shift = (int16_t)raw_shift;

    /* Leaky directional momentum integrator [-256..+256]:
     * Same-sign votes leak gently (7/8) + 32*v; opposing single-frame noise blips
     * subtract 32*v without extra 7/8 decay so slow-walk tracking never stutters. */
    int32_t mom = (int32_t)s_mom;
    if (v == 0) {
        mom = (mom * 3) / 4;
    } else if ((mom > 0 && v < 0) || (mom < 0 && v > 0)) {
        mom = mom + (32 * v);
    } else {
        mom = (mom * 7) / 8 + (32 * v);
    }
    if (mom > 256) mom = 256;
    if (mom < -256) mom = -256;
    s_mom = (int16_t)mom;

    /* Oscillation energy EMA [0..256] */
    int32_t osc = (int32_t)s_osc;
    if (sign_flip || alt_recent) {
        g_aft_telem.limit_cycle_hits++;
        osc += 44;
        if (osc > 256) osc = 256;
    } else if (uni4) {
        osc -= 40;
        if (osc < 0) osc = 0;
    } else if (((v_hold & 0x03u) == 0x03u) || v == 0) {
        osc += 16;
        if (osc > 256) osc = 256;
    } else {
        osc -= 20;
        if (osc < 0) osc = 0;
    }
    s_osc = (uint16_t)osc;

    /* Effective directional confidence C = |mom| - (osc * beta >> 8) */
    int32_t abs_mom = (mom < 0) ? -mom : mom;
    int32_t penalty = (osc * (int32_t)cfg->osc_beta_q8) >> 8;
    int32_t conf = abs_mom - penalty;

    /* Hysteresis latch keeps slow-walk tracking smooth without chatter */
    int32_t th_lo = (int32_t)cfg->th_lo - (s_tracking ? (int32_t)cfg->hyst_drop : 0);
    int32_t th_hi = (int32_t)cfg->th_hi - (s_tracking ? (int32_t)cfg->hyst_drop : 0);
    if (th_hi < th_lo + 16) th_hi = th_lo + 16;

    if (!s_tracking && conf >= (int32_t)cfg->th_lo) {
        s_tracking = 1u;
        g_aft_telem.fast_releases++;
    } else if (s_tracking && conf < th_lo) {
        s_tracking = 0u;
    }

    /* Continuous proportional shift gain g_s in [0..256] */
    int32_t g_s;
    if (conf <= th_lo) {
        g_s = 0;
    } else if (conf >= th_hi) {
        g_s = 256;
    } else {
        g_s = ((conf - th_lo) * 256) / (th_hi - th_lo);
    }

    int32_t out_shift = (raw_shift * g_s) / 256;
    if (cfg->slew_shift > 0) {
        int32_t prev_os = (int32_t)s_prev_out_shift;
        int32_t ds = out_shift - prev_os;
        int32_t cap = (int32_t)cfg->slew_shift;
        if (ds > cap) out_shift = prev_os + cap;
        else if (ds < -cap) out_shift = prev_os - cap;
    }
    /* Strictly monotonic: NEVER amplify |shift| beyond factory command */
    if (raw_shift >= 0) {
        if (out_shift < 0) out_shift = 0;
        if (out_shift > raw_shift) out_shift = raw_shift;
    } else {
        if (out_shift > 0) out_shift = 0;
        if (out_shift < raw_shift) out_shift = raw_shift;
    }
    s_prev_out_shift = (int16_t)out_shift;

    /* Continuous proportional wobble amp: [min_amp .. raw_amp] */
    int32_t min_amp = (raw_amp * (int32_t)cfg->amp_min_pct) / 100;
    if (min_amp < (int32_t)cfg->amp_floor) min_amp = (int32_t)cfg->amp_floor;
    if (min_amp > raw_amp) min_amp = raw_amp;
    int32_t out_amp = min_amp + (((raw_amp - min_amp) * g_s) >> 8);
    if (out_amp < 0) out_amp = 0;
    if (out_amp > raw_amp) out_amp = raw_amp;

    if (g_s < 256) {
        *p_amp   = (int16_t)out_amp;
        *p_shift = (int16_t)out_shift;
        g_aft_telem.damped_frames++;
    }

    s_damp_lvl = (uint8_t)((256 - g_s) >> 5);
    g_aft_telem.last_out_amp   = (int16_t)out_amp;
    g_aft_telem.last_out_shift = (int16_t)out_shift;
    g_aft_telem.damp_lvl = s_damp_lvl;
}

/* ========================= LUMINOL UI MENU CALLBACKS ========================= */

static const char *const k_mode_labels[AFT_MODE_COUNT] = {
    "关闭(原厂)",
    "柔和防抽",
    "均衡防抽",
    "电影锁焦",
    "AI智稳(RL-A)",
    "AI全链(RL-B)",
};

static int32_t aft_get_mode(void *ctx) { (void)ctx; return s_mode; }
static void aft_set_mode(void *ctx, int32_t v) {
    (void)ctx;
    if (v < 0) v = 0;
    if (v >= AFT_MODE_COUNT) v = AFT_MODE_COUNT - 1;
    s_mode = v;
    aft_reset_damper_state();
    aft_apply_eep(s_mode);
    if (s_api && s_api->ui_is_open())
        s_api->ui_toast(k_mode_labels[s_mode], 1200u);
}

static int32_t aft_get_damper(void *ctx) { (void)ctx; return s_damper_on; }
static void aft_set_damper(void *ctx, int32_t v) {
    (void)ctx;
    s_damper_on = (v != 0) ? 1 : 0;
    g_aft_telem.damper_on = (uint8_t)s_damper_on;
    if (!s_damper_on) aft_reset_damper_state();
}

static int32_t aft_get_spd(void *ctx) { (void)ctx; return s_speed_uncap; }
static void aft_set_spd(void *ctx, int32_t v) {
    (void)ctx;
    s_speed_uncap = (v != 0) ? 1 : 0;
    aft_apply_speed_uncap(s_speed_uncap);
}

static int32_t aft_get_depth(void *ctx) { (void)ctx; return s_depth_on; }
static void aft_set_depth(void *ctx, int32_t v) {
    (void)ctx;
    s_depth_on = (v != 0) ? 1 : 0;
    if (!s_depth_on && s_depth_ws) {
        s_depth_ws->slice = 4u;
        s_depth_ws->res_valid = 0u;
    }
}

static void fmt_str(char *buf, uint32_t *pos, uint32_t cap, const char *s) {
    while (*s && *pos + 1u < cap) buf[(*pos)++] = *s++;
    buf[*pos] = '\0';
}

static void fmt_i32(char *buf, uint32_t *pos, uint32_t cap, int32_t v) {
    char tmp[12];
    uint32_t n = 0u;
    uint32_t uv;
    if (v < 0) {
        if (*pos + 1u < cap) buf[(*pos)++] = '-';
        uv = (uint32_t)(-(v + 1)) + 1u;
    } else {
        uv = (uint32_t)v;
    }
    if (uv == 0u) {
        tmp[n++] = '0';
    } else {
        while (uv > 0u && n < sizeof(tmp)) {
            tmp[n++] = (char)('0' + (uv % 10u));
            uv /= 10u;
        }
    }
    while (n > 0u && *pos + 1u < cap)
        buf[(*pos)++] = tmp[--n];
    buf[*pos] = '\0';
}

static void aft_fmt_live(void *ctx, char *buf, uint32_t max_len) {
    (void)ctx;
    if (!buf || max_len == 0u) return;
    uint32_t pos = 0u;
    buf[0] = '\0';
    if (!s_anchors_ok) {
        fmt_str(buf, &pos, max_len, "锚点异常 ");
        fmt_i32(buf, &pos, max_len, (int32_t)s_anchors_ok);
        fmt_str(buf, &pos, max_len, "/6");
        return;
    }
    fmt_str(buf, &pos, max_len, "已阻尼");
    fmt_i32(buf, &pos, max_len, (int32_t)g_aft_telem.damped_frames);
    fmt_str(buf, &pos, max_len, " D");
    fmt_i32(buf, &pos, max_len, (int32_t)g_aft_telem.damp_lvl);
    fmt_str(buf, &pos, max_len, " A");
    fmt_i32(buf, &pos, max_len, (int32_t)g_aft_telem.last_out_amp);
}

static void aft_act_reset_stats(void *ctx) {
    (void)ctx;
    g_aft_telem.wobble_calls = 0u;
    g_aft_telem.limit_cycle_hits = 0u;
    g_aft_telem.damped_frames = 0u;
    g_aft_telem.fast_releases = 0u;
    if (s_api && s_api->ui_is_open())
        s_api->ui_toast("对焦统计已清零", 1000u);
}

__attribute__((section(".text.s5_plugin_init")))
int s5_plugin_init(const S5CoreApi *api) {
    if (!api || api->abi_major != S5_PLUGIN_ABI_MAJOR)
        return -1;
    s_api = api;

    g_aft_telem.magic = FOURCC_AFTN;
    g_aft_telem.damper_on = (uint8_t)s_damper_on;

    if (!aft_verify_anchors()) {
        s_api->log_str("[af_tune] anchor mismatch; staying passive\n");
        return 0;
    }

    aft_apply_eep(s_mode);

    /* Stage-D: Allocate 4-slice S5MicroDepthNet workspace from Managed DRAM Heap (~118 KB) */
    if (api->heap_alloc) {
        s_depth_ws = (S5DepthWork *)api->heap_alloc((uint32_t)sizeof(S5DepthWork), 16u);
        if (s_depth_ws) {
            uint8_t *zb = (uint8_t *)s_depth_ws;
            for (uint32_t zi = 0u; zi < (uint32_t)sizeof(S5DepthWork); ++zi) zb[zi] = 0u;
            if (s5d_parse_blob(s_depth_ws, k_s5_depth_bin, S5_DEPTH_BIN_SIZE) != 0) {
                if (api->heap_free) api->heap_free(s_depth_ws);
                s_depth_ws = 0;
            } else {
                /* 1-shot real-HW PMU micro-benchmark (skipped in QEMU where y_ptr == 0) */
                uint32_t bseq = 0u;
                uint32_t byp = aft_depth_pick_live_y(&bseq);
                if (byp != 0u) {
                    s5_prof_pmu_enable();
                    g_aft_telem.prof_y_par  = s5_prof_mmu_par(byp);
                    g_aft_telem.prof_ws_par = s5_prof_mmu_par((uint32_t)(uintptr_t)s_depth_ws);
                    g_aft_telem.prof_core_id = s5_prof_core_id();
                    uint32_t t0_ms = s5_prof_tick_ms();
                    uint32_t c0 = s5_prof_cyc();
                    if (s_api->dcache_clean_inv)
                        s_api->dcache_clean_inv(byp, (uint32_t)(S5D_LIVE_Y_STRIDE * S5D_LIVE_Y_H));
                    uint32_t c1 = s5_prof_cyc();
                    const uint8_t *ys = (const uint8_t *)byp;
                    s5d_downsample_y_96x64(ys, S5D_LIVE_Y_STRIDE, S5D_LIVE_Y_H, S5D_LIVE_Y_W, s_depth_ws);
                    uint32_t c2 = s5_prof_cyc();
                    s5d_compute_sharp_8x12(ys, S5D_LIVE_Y_STRIDE, S5D_LIVE_Y_H, S5D_LIVE_Y_W, s_depth_ws);
                    uint32_t c3 = s5_prof_cyc();
                    s_depth_ws->slice = 0u;
                    (void)s5d_step_slice(s_depth_ws);
                    uint32_t c4 = s5_prof_cyc();
                    (void)s5d_step_slice(s_depth_ws);
                    uint32_t c5 = s5_prof_cyc();
                    (void)s5d_step_slice(s_depth_ws);
                    uint32_t c6 = s5_prof_cyc();
                    (void)s5d_step_slice(s_depth_ws);
                    s5d_finalize_du(s_depth_ws, 2, 6, 3, 9);
                    uint32_t c7 = s5_prof_cyc();
                    uint32_t t1_ms = s5_prof_tick_ms();
                    g_aft_telem.prof_dcache_cyc = c1 - c0;
                    g_aft_telem.prof_ds_cyc     = c2 - c1;
                    g_aft_telem.prof_sh_cyc     = c3 - c2;
                    g_aft_telem.prof_s0_cyc     = c4 - c3;
                    g_aft_telem.prof_s1_cyc     = c5 - c4;
                    g_aft_telem.prof_s2_cyc     = c6 - c5;
                    g_aft_telem.prof_s3_cyc     = c7 - c6;
                    g_aft_telem.prof_tot_ms     = t1_ms - t0_ms;
                    s_depth_ws->slice     = 4u;
                    s_depth_ws->res_valid = 0u;
                }
                aft_depth_worker_init();
            }
        }
    }

    /* Layer 2: Hook sole BL callsite of 0x066267B8 (State-2 Wobble) */
    if (rd32(VA_BL_WOBBLE_CLAMP) == EXPECTED_BL_WOBBLE) {
        (void)s_api->hook_bl(VA_BL_WOBBLE_CLAMP, (void *)aft_hook_wobble_clamp,
                             &s_hk_wobble, (void **)&s_next_wobble);
    }
    /* Stage-D v14.0 BOTH complementary State-2 -> State-3 decider callsites (0x0660257E + 0x0660276A):
     * 0x0660257E executes whenever (v_bwd & 0x02) != 0 (ALL backward/FAR pulls + half of wobble ticks);
     * 0x0660276A executes whenever (v_bwd & 0x02) == 0. Hooking BOTH gives 100% coverage! */
    if (rd32(VA_BL_S2_DECIDE_A) == EXPECTED_BL_S2_DECIDE_A) {
        (void)s_api->hook_bl(VA_BL_S2_DECIDE_A, (void *)aft_hook_s2_decide_a,
                             &s_hk_s2_decide_a, (void **)&s_next_s2_decide_a);
    }
    if (rd32(VA_BL_S2_DECIDE) == EXPECTED_BL_S2_DECIDE) {
        (void)s_api->hook_bl(VA_BL_S2_DECIDE, (void *)aft_hook_s2_decide,
                             &s_hk_s2_decide, (void **)&s_next_s2_decide);
    }
    /* Stage-B Layer 3A: Non-Linear Dual-Regime State-4 PDAF Trigger (0x065FE542/57E) */
    if (rd32(VA_BL_S4_EXIT_MULTI) == EXPECTED_BL_S4_MULTI) {
        (void)s_api->hook_bl(VA_BL_S4_EXIT_MULTI, (void *)aft_hook_s4_exit_multi,
                             &s_hk_s4_multi, (void **)&s_next_s4_multi);
    }
    if (rd32(VA_BL_S4_EXIT_SINGLE) == EXPECTED_BL_S4_SINGLE) {
        (void)s_api->hook_bl(VA_BL_S4_EXIT_SINGLE, (void *)aft_hook_s4_exit_single,
                             &s_hk_s4_single, (void **)&s_next_s4_single);
    }
    if (rd32(VA_BL_S4_EXIT_TRACK) == EXPECTED_BL_S4_TRACK) {
        (void)s_api->hook_bl(VA_BL_S4_EXIT_TRACK, (void *)aft_hook_s4_exit_track,
                             &s_hk_s4_track, (void **)&s_next_s4_track);
    }
    /* Stage-D v11.0 Universal Master State-4 60Hz Hook (0x06606A18 -> 0x065FE2C0, ALL AF modes!) */
    if (rd32(VA_BL_S4_MASTER) == EXPECTED_BL_S4_MASTER) {
        (void)s_api->hook_bl(VA_BL_S4_MASTER, (void *)aft_hook_s4_master,
                             &s_hk_s4_master, (void **)&s_next_s4_master);
    }
    /* Stage-C Layer 3B: Two-Phase Certified Video Transit + Kinematic Brake (LENS_CMD 0x1D) */
    if (rd32(VA_BL_S3_LENS_CMD) == EXPECTED_BL_S3_CMD) {
        (void)s_api->hook_bl(VA_BL_S3_LENS_CMD, (void *)aft_hook_s3_lens_cmd,
                             &s_hk_s3_cmd, (void **)&s_next_s3_cmd);
    }
    /* Stage-C Layer 3C: 60Hz State-3 Peak Observer & Official DFD Revival (0x065FEF2E) */
    if (rd32(VA_BL_S3_PEAK_EVAL) == EXPECTED_BL_S3_PEAK) {
        (void)s_api->hook_bl(VA_BL_S3_PEAK_EVAL, (void *)aft_hook_s3_peak,
                             &s_hk_s3_peak, (void **)&s_next_s3_peak);
    }

    (void)s_api->hook_inline(VA_POWER_OFF_DRAM_SLEEP, (void *)aft_hook_power_off,
                             &s_hk_power_off, (void **)&s_next_power_off);
    if (s_api->register_deinit)
        (void)s_api->register_deinit(aft_deinit);

    S5UiHandle l1 = api->ui_add_l1_tab("对焦优化", FOURCC_AFTN);
    if (l1 >= 0) {
        static const S5UiItemSpec items[6] = {
            {
                .plugin_fourcc = FOURCC_AFTN, .item_id = 1u, .kind = S5_UI_ENUM,
                .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
                .label = "防抽搐模式",
                .enum_labels = k_mode_labels, .enum_count = AFT_MODE_COUNT,
                .get_val = aft_get_mode, .set_val = aft_set_mode,
            },
            {
                .plugin_fourcc = FOURCC_AFTN, .item_id = 2u, .kind = S5_UI_TOGGLE,
                .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
                .label = "动态防震荡阻尼",
                .get_val = aft_get_damper, .set_val = aft_set_damper,
            },
            {
                .plugin_fourcc = FOURCC_AFTN, .item_id = 6u, .kind = S5_UI_TOGGLE,
                .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
                .label = "AI单帧景深先导",
                .get_val = aft_get_depth, .set_val = aft_set_depth,
            },
            {
                .plugin_fourcc = FOURCC_AFTN, .item_id = 3u, .kind = S5_UI_TOGGLE,
                .flags = S5_UI_FLAG_PERSIST | S5_UI_FLAG_HIGHLIGHT_ON,
                .label = "解锁视频AF速度+5",
                .get_val = aft_get_spd, .set_val = aft_set_spd,
            },
            {
                .plugin_fourcc = FOURCC_AFTN, .item_id = 4u, .kind = S5_UI_INFO,
                .flags = S5_UI_FLAG_LIVE | S5_UI_FLAG_HIGHLIGHT_ON,
                .label = "实时阻尼状态",
                .get_val = aft_get_mode, .format_val = aft_fmt_live,
                .refresh_ms = 100u,
            },
            {
                .plugin_fourcc = FOURCC_AFTN, .item_id = 5u, .kind = S5_UI_ACTION,
                .label = "清零阻尼统计",
                .on_action = aft_act_reset_stats,
            },
        };
        for (uint32_t i = 0u; i < 6u; ++i)
            (void)api->ui_register_item(l1, &items[i]);
    }

    s_api->trace_push('A');
    s_api->log_str("[af_tune] video AF-C anti-wobble eep_fix + S2 damper ready\n");
    return 0;
}
