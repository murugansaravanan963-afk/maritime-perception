#!/usr/bin/env python3
"""FPGA board power with a USB power meter: idle vs continuous Mode B load, energy per frame.

  python3 fpga_power_test.py
  python3 fpga_power_test.py --fps 10.8          # load at the full system's real frame rate instead of flat out

Put the USB power meter in the DE10-Lite's USB power cable. The script:
  1. IDLE  (--idle-s, default 30 s): board programmed, no SPI traffic -> read the meter's watts
  2. LOAD  (--load-s, default 60 s): replays the 30 real Hailo frames from ../fpga_vectors to the FPGA
     over SPI, back to back (or at --fps), checking every reply (CRC, status, frame_id) -> read the meter
  3. asks for the two readings (or pass --idle-w / --load-w) and writes fpga_power_results.json:
     energy per frame above idle = (P_load - P_idle) / frames_per_second

Same link as the other scripts: /dev/spidev0.0, mode 0, 20 MHz, RESULT_READY on GPIO25, exact-length reads.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import golden_model as gm
import mode_b_protocol as pb

HERE=Path(__file__).resolve().parent

def countdown(label,seconds,work=None):
    """Run work() repeatedly (or sleep) for `seconds`, printing a countdown. Returns number of work calls."""
    t_end=time.perf_counter()+seconds;n=0;last=-1
    while True:
        left=t_end-time.perf_counter()
        if left<=0:break
        if int(left)!=last:last=int(left);print(f'\r  {label}: {last:3d} s left   ',end='',flush=True)
        if work:work();n+=1
        else:time.sleep(min(0.2,left))
    print(f'\r  {label}: done            ',flush=True)
    return n

def ask(prompt,given):
    if given is not None:return given
    while True:
        try:return float(input(prompt).strip())
        except ValueError:print('  please type a number, e.g. 1.23')

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--vectors',type=Path,default=HERE.parent/'fpga_vectors');ap.add_argument('--spi',default='0.0')
    ap.add_argument('--spi-hz',type=int,default=20_000_000);ap.add_argument('--ready-gpio',type=int,default=25)
    ap.add_argument('--fclk-mhz',type=float,default=100.0)
    ap.add_argument('--idle-s',type=float,default=30);ap.add_argument('--load-s',type=float,default=60)
    ap.add_argument('--fps',type=float,default=0,help='load frame rate; 0 = back to back (maximum load)')
    ap.add_argument('--idle-w',type=float,help='meter reading during IDLE (W); asked for if not given')
    ap.add_argument('--load-w',type=float,help='meter reading during LOAD (W); asked for if not given')
    ap.add_argument('--out',type=Path,default=Path('fpga_power_results.json'))
    a=ap.parse_args()
    import spidev

    # Packets from the 30 real Hailo frames (same bytes the live system sends)
    quant,_,frames=gm.load_real(str(a.vectors))
    prm=gm.make_params(quant,0.25,0.45)
    if prm['q_thr']!=pb.SCORE_Q_THR:raise SystemExit(f"threshold {prm['q_thr']} != RTL {pb.SCORE_Q_THR}")
    # frame_id = frame index (0..29), so every reply can still be matched to its packet
    pk=[pb.build_packet(bq.astype(np.uint8),sq.astype(np.uint8),i,prm['q_thr']) for i,(_,bq,sq) in enumerate(frames)]
    print(f'[power] {len(pk)} real frames, {np.median([p[1] for p in pk]):.0f} candidates median, '
          f'{np.median([len(p[0]) for p in pk]):.0f} B packet median',flush=True)

    bus,dev=(int(v) for v in a.spi.split('.'))
    spi=spidev.SpiDev();spi.open(bus,dev);spi.mode=0;spi.max_speed_hz=a.spi_hz;spi.bits_per_word=8;spi.lsbfirst=False
    ready=pb.ReadyPin(a.ready_gpio)
    if ready.high():spi.xfer2([0]*pb.SPI_READ_BYTES)
    st=dict(k=0,ok=0,err=0,link=[],us=[],next=time.perf_counter())
    period=1/a.fps if a.fps else 0

    def one():
        if period:   # pace to --fps
            d=st['next']-time.perf_counter()
            if d>0:time.sleep(d)
            st['next']=max(st['next']+period,time.perf_counter())
        i=st['k']%len(pk);fid=i;st['k']+=1
        packet,n_cand=pk[i]
        t=time.perf_counter()
        try:
            raw,_=pb.spi_exchange(spi,packet,0.005,ready,0.1,pb.read_bytes_for(n_cand))
            rep=pb.parse_reply(raw)
            if rep['frame_id']!=fid or 'ok' not in rep['flags'] or {'crc_error','format_error'}&set(rep['flags']):raise ValueError(f'bad reply {rep["flags"]} fid {rep["frame_id"]}')
            st['ok']+=1;st['link'].append((time.perf_counter()-t)*1e3);st['us'].append(rep['cycles_last']/a.fclk_mhz)
        except Exception as e:
            st['err']+=1
            if st['err']<=5:print(f'\n  reply error: {type(e).__name__}: {e}',flush=True)
            if ready.high():spi.xfer2([0]*pb.SPI_READ_BYTES)

    print('\n[power] Step 1 - IDLE: board programmed, no SPI traffic. Watch the meter and note the WATTS (W).',flush=True)
    countdown('IDLE',a.idle_s)
    print(f'\n[power] Step 2 - LOAD: sending frames to the FPGA {"back to back" if not a.fps else f"at {a.fps:g} FPS"}. '
          'Note the WATTS (W) once the reading settles.',flush=True)
    t0=time.perf_counter();countdown('LOAD',a.load_s,one);dur=time.perf_counter()-t0
    spi.close();ready.close()
    fps=st['ok']/dur if dur else 0
    print(f'[power] LOAD: {st["ok"]} frames OK, {st["err"]} errors, {fps:.0f} frames/s, '
          f'link {np.median(st["link"]):.3f} ms median, FPGA compute {np.median(st["us"]):.2f} us median\n',flush=True)

    p_idle=ask('Meter reading during IDLE (W): ',a.idle_w)
    p_load=ask('Meter reading during LOAD (W): ',a.load_w)
    dp=p_load-p_idle
    res=dict(spi=f'/dev/spidev{a.spi} {a.spi_hz/1e6:g} MHz, RESULT_READY GPIO{a.ready_gpio}',frames_source=str(a.vectors),
             load_mode='back to back' if not a.fps else f'{a.fps:g} FPS',load_seconds=round(dur,2),
             frames_ok=st['ok'],errors=st['err'],frames_per_s=round(fps,1),
             link_ms_median=round(float(np.median(st['link'])),4) if st['link'] else None,
             fpga_compute_us_median=round(float(np.median(st['us'])),3) if st['us'] else None,
             board_idle_w=p_idle,board_load_w=p_load,board_delta_w=round(dp,4),
             energy_per_frame_above_idle_mJ=round(dp/fps*1e3,5) if fps else None,
             energy_per_frame_total_mJ=round(p_load/fps*1e3,5) if fps else None,
             compute_only_energy_above_idle_uJ=round(dp*float(np.median(st['us'])),5) if st['us'] else None,
             note='Board power from a USB meter on the DE10-Lite USB cable (whole board: MAX 10, regulators, USB-Blaster, LEDs). '
                  'Energy per frame = power / frames per second. Compute-only = delta W x FPGA compute time.')
    a.out.write_text(json.dumps(res,indent=1)+'\n')
    print(json.dumps(res,indent=1));print('Saved',a.out)

if __name__=='__main__':main()
