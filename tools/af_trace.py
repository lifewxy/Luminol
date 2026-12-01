#!/opt/venv/bin/python3
"""Zero-intrusion high-rate live AF telemetry recorder for LUMIX DC-S5 via Luminol DevLink PTP.

Reads AF state machine, DFD flags, lens encoder position, target position, and CDNN counter
at ~300-600 Hz over USB-C PTP without modifying camera memory or firmware.

Usage:
  python3 tools/af_trace.py --duration 8 --out /tmp/af_baseline.csv
  python3 tools/af_trace.py --duration 10 --live
"""
from __future__ import annotations

import argparse
import csv
import math
import struct
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s5_dev

STATE_NAMES = {
    0: "IDLE/MON",
    1: "INIT_AF",
    2: "INIT_SCAN",
    3: "SEARCH/DFD",
    4: "LOCK/DONE",
    5: "DFD_JUMP",
    6: "CONT_WAIT",
    7: "CDAF_1",
    8: "CDAF_2",
    9: "CDAF_WOB",
    10: "DFD_TRK_A",
    11: "DFD_TRK_B",
    12: "DFD_TRK_C",
    13: "HOLD",
    14: "SPEC_A",
    15: "SPEC_B",
}


def rmem(cli: s5_dev.S5PtpClient, addr: int, n: int) -> bytes:
    out = bytearray()
    off = 0
    while off < n:
        c = min(256, n - off)
        _, _, data = cli.transact(s5_dev.OP_MEM_READ, [addr + off, c])
        out.extend(data)
        off += c
    return bytes(out)


def read_camera_banner(cli: s5_dev.S5PtpClient) -> dict:
    lens_tbl = rmem(cli, 0x08E21ED8, 12)
    lens_ptr = struct.unpack_from("<I", lens_tbl, 8)[0]
    lens_name = "UNKNOWN"
    if 0x06000000 <= lens_ptr <= 0x20000000:
        lb = rmem(cli, lens_ptr, 0x44)
        lens_name = lb[8:0x40].decode("ascii", "ignore").strip()
    bus_180 = struct.unpack_from("<H", rmem(cli, 0x090C5D30 + 0x180, 4), 0)[0]
    bus_400 = rmem(cli, 0x090C5D30 + 0x400, 16)
    bus_980 = rmem(cli, 0x090C5D30 + 0x990, 0x50)
    sub_d20 = rmem(cli, 0x08B30D20, 0xC0)
    rec_mode = rmem(cli, 0x090C9408 + 0x160, 8)
    av_raw = struct.unpack_from("<H", bus_980, 4)[0]
    fl_mm = struct.unpack_from("<I", bus_980, 0x40)[0]
    af_fps, sens_fps = struct.unpack_from("<2H", sub_d20, 0x0E)
    return {
        "lens_name": lens_name,
        "focal_mm": fl_mm,
        "av_raw": av_raw,
        "dfd_flags": bus_180,
        "mode_400": bus_400[0],
        "af_drive_mode": sub_d20[0xB0],
        "area_mode": struct.unpack_from("<H", sub_d20, 4)[0],
        "af_fps": af_fps,
        "sens_fps": sens_fps,
        "rec_type_162": rec_mode[2],
    }


def sample_once(cli: s5_dev.S5PtpClient, t0: float) -> dict:
    ts_ms = (time.monotonic() - t0) * 1000.0
    # 5 compact PTP reads (~1.5 ms total -> ~500-650 Hz)
    b_st = rmem(cli, 0x08A94940, 16)
    b_head = rmem(cli, 0x08B25CAC, 0x44)       # +0 dir, +5 dfd_sub, +8 mode, +0x38 cur_pos, +0x3C prev_pos
    b_drv = rmem(cli, 0x08B25CAC + 0x548, 0x28) # +0x54B drv_st, +0x54C drv_sub, +0x564 tgt1, +0x568 tgt2
    b_flg = rmem(cli, 0x08B25CAC + 0x6D4, 0x24) # +0x6D4 cam_ms, +0x6D8..6E6 flags, +0x6F4/6F6
    b_bus = rmem(cli, 0x090C5D30 + 0x400, 0x10) # +0x400 mode_400, +0x404 lens_pos_bus
    b_cdn = rmem(cli, 0x08AA7B70, 0x24)         # +4 busy, +0x20 cb_cnt

    main_st = b_st[0]
    af_dir = struct.unpack_from("<b", b_head, 0)[0]
    dfd_sub = b_head[5]
    cur_pos, prev_pos = struct.unpack_from("<2i", b_head, 0x38)
    drv_st = b_drv[3]
    drv_sub = b_drv[4]
    tgt1, tgt2 = struct.unpack_from("<2i", b_drv, 0x1C)
    cam_ms = struct.unpack_from("<I", b_flg, 0)[0]
    f6d8, f6da, f6dc, f6de, f6e0, f6e2, f6e4 = struct.unpack_from("<7H", b_flg, 4)
    bus_pos = struct.unpack_from("<i", b_bus, 4)[0]
    cdnn_busy = b_cdn[4]
    cdnn_cnt = struct.unpack_from("<I", b_cdn, 0x20)[0]

    return {
        "t_ms": round(ts_ms, 2),
        "cam_ms": cam_ms,
        "main_st": main_st,
        "dfd_sub": dfd_sub,
        "drv_st": drv_st,
        "drv_sub": drv_sub,
        "dir": af_dir,
        "cur_pos": cur_pos,
        "bus_pos": bus_pos,
        "tgt_pos": tgt1,
        "tgt2_pos": tgt2,
        "f6d8": f6d8,
        "f6da": f6da,
        "f6dc": f6dc,
        "f6e0": f6e0,
        "f6e4": f6e4,
        "cdnn_busy": cdnn_busy,
        "cdnn_cnt": cdnn_cnt,
    }


def analyze_trace(rows: list[dict]) -> None:
    if len(rows) < 2:
        print("Too few samples.")
        return
    dur_s = (rows[-1]["t_ms"] - rows[0]["t_ms"]) / 1000.0
    rate = len(rows) / dur_s if dur_s > 0 else 0.0
    positions = [r["bus_pos"] for r in rows]
    p_min, p_max = min(positions), max(positions)

    # Deduplicate consecutive identical bus_pos to count motor steps & reversals (wobble / hunting)
    moves = []
    last_p = positions[0]
    last_dir = 0
    reversals = []
    micro_pulses = 0   # reversal with leg <= 60 steps (classic wobble/pulsing)
    hunt_swings = 0    # reversal with leg > 60 steps (hunting / overshoot)
    leg_start_p = last_p
    leg_start_t = rows[0]["t_ms"]

    for r in rows[1:]:
        p = r["bus_pos"]
        dp = p - last_p
        if dp != 0:
            d = 1 if dp > 0 else -1
            if last_dir != 0 and d != last_dir:
                leg = abs(last_p - leg_start_p)
                reversals.append((r["t_ms"], last_p, leg, r["main_st"]))
                if leg <= 60:
                    micro_pulses += 1
                else:
                    hunt_swings += 1
                leg_start_p = last_p
                leg_start_t = r["t_ms"]
            last_dir = d
            moves.append((r["t_ms"], p, dp, r["main_st"], r["drv_st"], r["tgt_pos"]))
            last_p = p

    # State dwell time
    st_time = Counter()
    st_transitions = []
    prev_st = rows[0]["main_st"]
    for i in range(1, len(rows)):
        dt = rows[i]["t_ms"] - rows[i - 1]["t_ms"]
        st_time[rows[i - 1]["main_st"]] += dt
        if rows[i]["main_st"] != prev_st:
            st_transitions.append((rows[i]["t_ms"], prev_st, rows[i]["main_st"], rows[i]["bus_pos"], rows[i]["tgt_pos"]))
            prev_st = rows[i]["main_st"]

    total_travel = sum(abs(m[2]) for m in moves)
    print(f"\n================ AF TRACE SUMMARY ================")
    print(f"Samples        : {len(rows)} ({rate:.1f} Hz over {dur_s:.2f} s)")
    print(f"Focus Position : min={p_min}, max={p_max}, span={p_max - p_min} steps, total_travel={total_travel} steps")
    print(f"Motor Reversals: total={len(reversals)} (micro_wobble<=60st: {micro_pulses}, hunting/overshoot>60st: {hunt_swings})")
    print(f"CDNN frames    : {rows[-1]['cdnn_cnt'] - rows[0]['cdnn_cnt']} ({(rows[-1]['cdnn_cnt'] - rows[0]['cdnn_cnt'])/max(dur_s,1e-3):.1f} Hz)")
    print(f"\nState Dwell Time:")
    for st, ms in st_time.most_common():
        pct = 100.0 * ms / max(dur_s * 1000.0, 1.0)
        print(f"  State {st:2d} ({STATE_NAMES.get(st, '?'):10s}): {ms:7.1f} ms ({pct:5.1f}%)")

    if st_transitions:
        print(f"\nState Transitions ({len(st_transitions)} total, first 25):")
        for t, s0, s1, p, tgt in st_transitions[:25]:
            print(f"  t={t:7.1f} ms: {s0:2d}({STATE_NAMES.get(s0,'?')}) -> {s1:2d}({STATE_NAMES.get(s1,'?')})  pos={p} tgt={tgt}")

    if reversals:
        print(f"\nMotor Reversals / Pulses ({len(reversals)} total, first 20):")
        for t, p, leg, st in reversals[:20]:
            kind = "WOBBLE" if leg <= 60 else "HUNT  "
            print(f"  t={t:7.1f} ms [{kind}]: apex_pos={p:5d} leg={leg:4d} steps (state={st}:{STATE_NAMES.get(st,'?')})")


def read_aftn_telem(cli: s5_dev.S5PtpClient) -> dict | None:
    """Locate live af_tune.s5p AFTN telemetry block via ledger -> plugin .bss."""
    try:
        rc, _, ldata = cli.transact(s5_dev.OP_LEDGER, [])
        if rc != s5_dev.PTP_RC_OK or not ldata:
            return None
        led = s5_dev.parse_ledger(ldata)
        for rec in led.get("records", []):
            if rec.get("name") == "af_tune.s5p" and rec.get("status") == 0:
                bss_base = rec["load_base"] + rec["payload_size"]
                bss_len = max(rec["bss_size"], 64)
                bss = rmem(cli, bss_base, min(bss_len, 1024))
                idx = bss.find(b"AFTN")
                if idx >= 0 and idx + 32 <= len(bss):
                    magic, calls, lch, damped, rels, ra, oa, rs, os_, dl, anc, mode, don = struct.unpack_from("<5I4h4B", bss, idx)
                    return {
                        "addr": bss_base + idx,
                        "calls": calls,
                        "limit_cycle_hits": lch,
                        "damped_frames": damped,
                        "fast_releases": rels,
                        "raw_amp": ra,
                        "out_amp": oa,
                        "raw_shift": rs,
                        "out_shift": os_,
                        "damp_lvl": dl,
                        "anchors_ok": anc,
                        "mode": mode,
                        "damper_on": don,
                    }
    except Exception:
        return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Live LUMIX DC-S5 AF telemetry recorder")
    ap.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds")
    ap.add_argument("--out", type=Path, default=None, help="Optional CSV output path")
    ap.add_argument("--live", action="store_true", help="Print state/position changes live")
    args = ap.parse_args()

    cli = s5_dev.S5PtpClient()
    cli.open_session()
    try:
        info = read_camera_banner(cli)
        t_start = read_aftn_telem(cli)
        print(
            f"[DC-S5] Lens={info['lens_name']} ({info['focal_mm']}mm, Av=0x{info['av_raw']:04X}) | "
            f"AF_mode={info['af_drive_mode']} mode400={info['mode_400']} rec162={info['rec_type_162']} | "
            f"AF_fps={info['af_fps']}/{info['sens_fps']} DFD=0x{info['dfd_flags']:04X}"
        )
        if t_start:
            print(
                f"[af_tune] ACTIVE @ 0x{t_start['addr']:08X}: mode={t_start['mode']} "
                f"damper={t_start['damper_on']} anchors={t_start['anchors_ok']}/6"
            )
        t0 = time.monotonic()
        rows: list[dict] = []
        last_print = None
        while time.monotonic() - t0 < args.duration:
            r = sample_once(cli, t0)
            rows.append(r)
            if args.live:
                key = (r["main_st"], r["drv_st"], r["bus_pos"] // 2)
                if key != last_print:
                    print(
                        f"t={r['t_ms']:7.1f}ms st={r['main_st']:2d}({STATE_NAMES.get(r['main_st'],'?'):9s}) "
                        f"dfd={r['dfd_sub']} drv={r['drv_st']} pos={r['bus_pos']:5d} tgt={r['tgt_pos']:5d} "
                        f"f6da=0x{r['f6da']:04X} f6e0=0x{r['f6e0']:04X}"
                    )
                    last_print = key
        analyze_trace(rows)
        t_end = read_aftn_telem(cli)
        if t_start and t_end:
            dc = t_end["calls"] - t_start["calls"]
            dlch = t_end["limit_cycle_hits"] - t_start["limit_cycle_hits"]
            dd = t_end["damped_frames"] - t_start["damped_frames"]
            dr = t_end["fast_releases"] - t_start["fast_releases"]
            print(
                f"\n[af_tune Delta] wobble_calls=+{dc}, limit_cycle_hits=+{dlch}, "
                f"damped=+{dd}, fast_releases=+{dr} | "
                f"last amp={t_end['raw_amp']}->{t_end['out_amp']} "
                f"shift={t_end['raw_shift']}->{t_end['out_shift']} damp_lvl={t_end['damp_lvl']}"
            )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"\nSaved {len(rows)} rows to {args.out}")
    finally:
        cli.close()


if __name__ == "__main__":
    main()
