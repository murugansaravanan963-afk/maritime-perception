#!/usr/bin/env python3
"""Scene understanding on the Pi 5 + Hailo-8L: water mask, horizon line, sea state (+ optional maritime6 detector).

  # the 3 scene models on test images (overlays + timing)
  python3 scene_pi.py --images ../maritime6_pi/test/images --frames 20
  # all 4 models together on a video, with the horizon gate, live window
  python3 scene_pi.py --video ../videos/VIS_Onboard/Videos/MVI_0801_VIS_OB.avi --det-hef ../maritime6_pi/maritime6_960.hef --gate --show
  # same, with the detector's DFL/decode/NMS on the DE10-Lite FPGA (SPI 20 MHz, RESULT_READY on GPIO25)
  python3 scene_pi.py --video ../videos/VIS_Onboard/Videos/MVI_0801_VIS_OB.avi --det-hef ../maritime6_pi/maritime6_960.hef --gate --show --fpga

Formats (SCENE_MODELS.md / scene_meta.json; all inputs uint8 RGB 0-255, ImageNet normalisation is on chip):
  water    384x640 letterbox (pad 114) -> (48,80,3) logits obstacle/water/sky; upsample bilinear to 640x384, argmax
  horizon  same canvas -> (2,) y_left/384, y_right/384 of the water edge at x=0 and x=640 of the canvas
  seastate 331x331 patch of the original frame, >=80% water and below the horizon, centre 224x224 crop
           -> (8,) Beaufort 1..8 logits; calm 1-2, moderate 3-4, rough 5-8 (demo signal: smoothed over frames)
  detector maritime6_960.hef, same decode as pi_baseline.py (conf 0.25, IoU 0.45)

Horizon gate (--gate): only when the water mask's top edge is within 30 canvas px of the line in >= 50% of
columns; then a detection whose bottom edge is more than --gate-margin px above the line is dropped (thin red).

All HEFs share one Hailo-8L through the HailoRT round-robin scheduler.
Writes <out>/results.jsonl (per frame), <out>/summary.json (median ms per model, FPS) and overlay images.
"""
import argparse,contextlib,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
import maritime_post as mp

HERE=Path(__file__).resolve().parent
CW,CH=640,384                                        # scene canvas (W x H)
WATER_CLASSES=('obstacle','water','sky')
WATER_ID=1
MASK_BGR=np.array([(0,0,255),(255,255,0),(255,0,200)],np.uint8)     # obstacle red, water cyan, sky purple (stand out from real sea/sky)
DET_BGR=[(0,200,255),(255,200,0),(0,255,0),(255,0,255),(0,0,255),(200,200,200)]
SEA_CATEGORY=['calm','calm','moderate','moderate','rough','rough','rough','rough']   # index 0..7 = Beaufort 1..8

# ---------------------------------------------------------------- scene geometry (pure numpy, no Hailo)
def letterbox_wh(img,w=CW,h=CH):
    """BGR frame -> RGB uint8 canvas h x w (keep aspect, centre pad 114), scale r, pad (left, top)."""
    ih,iw=img.shape[:2];r=min(w/iw,h/ih);nw,nh=round(iw*r),round(ih*r)
    out=np.full((h,w,3),114,np.uint8);left=(w-nw)//2;top=(h-nh)//2
    out[top:top+nh,left:left+nw]=cv2.resize(img,(nw,nh),interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(out,cv2.COLOR_BGR2RGB),r,(left,top)

def water_mask(logits):
    """(48,80,3) logits -> (384,640) class ids: bilinear upsample of the logits, then argmax."""
    up=cv2.resize(np.asarray(logits,np.float32).reshape(CH//8,CW//8,3),(CW,CH),interpolation=cv2.INTER_LINEAR)
    return up.argmax(2).astype(np.uint8)

def content_box(r,pad,w,h):
    """Canvas region that holds the image (excludes the letterbox padding): x0,y0,x1,y1."""
    return pad[0],pad[1],pad[0]+round(w*r),pad[1]+round(h*r)

def horizon_agreement(mask,yl,yr,box,tol=30):
    """Share of image columns whose first water pixel (top edge of the water) lies within tol px of the line."""
    x0,y0,x1,y1=box;cols=np.arange(x0,x1)
    sub=mask[y0:y1,x0:x1]==WATER_ID
    has=sub.any(0)
    if not has.any():return 0.0
    top=sub.argmax(0)+y0
    line=yl+(yr-yl)*cols/CW
    return float(np.mean(np.abs(top[has]-line[has])<=tol))

def frame_line(yl,yr,r,pad):
    """Canvas line (y at x=0 and x=640) -> function giving the line's y for frame x (frame pixels)."""
    def y_at(xf):
        xc=np.asarray(xf,np.float32)*r+pad[0]
        return (yl+(yr-yl)*xc/CW-pad[1])/r
    return y_at

def mask_to_frame(mask,r,pad,w,h):
    x0,y0,x1,y1=content_box(r,pad,w,h)
    return cv2.resize(mask[y0:y1,x0:x1],(w,h),interpolation=cv2.INTER_NEAREST)

def find_sea_patch(mask,box,yl,yr,r,pad,frame_wh,size=331,min_water=0.8,stride=4):
    """Square patch of the ORIGINAL frame (x, y, size, water share) that is >= min_water water and fully below
    the horizon. Searched on the 640x384 canvas mask (cheap), returned in frame pixels. The most-water
    candidate wins; ties go to the one closest to the horizon. None if no patch qualifies."""
    w,h=frame_wh;s=min(size,w,h);sc=max(1,int(round(s*r)))   # patch side in frame / canvas pixels
    x0,y0,x1,y1=box
    if x1-x0<sc or y1-y0<sc:return None
    ii=np.pad((mask==WATER_ID).astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1)
    xs=np.unique(np.r_[np.arange(x0,x1-sc+1,stride),x1-sc]);ys=np.unique(np.r_[np.arange(y0,y1-sc+1,stride),y1-sc])
    X,Y=np.meshgrid(xs,ys)
    frac=(ii[Y+sc,X+sc]-ii[Y,X+sc]-ii[Y+sc,X]+ii[Y,X])/(sc*sc)
    below=Y>=np.maximum(yl+(yr-yl)*X/CW,yl+(yr-yl)*(X+sc-1)/CW)
    ok=(frac>=min_water)&below
    if not ok.any():return None
    score=np.where(ok,frac,-1.0);best=np.flatnonzero(score==score.max())
    i=best[np.argmin(Y.reshape(-1)[best])]                    # closest to the horizon among the best
    xf=int(np.clip(round((X.reshape(-1)[i]-pad[0])/r),0,w-s));yf=int(np.clip(round((Y.reshape(-1)[i]-pad[1])/r),0,h-s))
    return (xf,yf,s,float(frac.reshape(-1)[i]))

def seastate_input(frame,patch):
    """Patch of the original frame -> 224x224 RGB centre crop (patch resized to 331 first if the frame is small)."""
    x,y,s,_=patch;p=frame[y:y+s,x:x+s]
    if s!=331:p=cv2.resize(p,(331,331),interpolation=cv2.INTER_LINEAR)
    c=(331-224)//2
    return cv2.cvtColor(np.ascontiguousarray(p[c:c+224,c:c+224]),cv2.COLOR_BGR2RGB)

def softmax(z):z=np.asarray(z,np.float64);e=np.exp(z-z.max());return e/e.sum()

class SeaSmoother:
    """Exponential smoothing of the Beaufort probabilities over frames (smooth = weight of the past)."""
    def __init__(self,smooth):self.s=smooth;self.p=None
    def update(self,probs):
        self.p=probs if self.p is None or self.s<=0 else self.s*self.p+(1-self.s)*probs
        return self.p

# ---------------------------------------------------------------- Hailo
class HailoModels:
    """Several HEFs on one Hailo-8L via the HailoRT round-robin scheduler. infer(name, x) -> {output: float32}."""
    def __init__(self,hefs,uint8_outputs=()):
        from hailo_platform import (HEF,VDevice,HailoSchedulingAlgorithm,ConfigureParams,HailoStreamInterface,
                                    InputVStreamParams,OutputVStreamParams,FormatType,InferVStreams)
        self.stack=contextlib.ExitStack()
        p=VDevice.create_params();p.scheduling_algorithm=HailoSchedulingAlgorithm.ROUND_ROBIN
        self.vdev=self.stack.enter_context(VDevice(p))
        self.pipes={};self.inputs={};self.outputs={}
        for name,path in hefs.items():
            hef=HEF(str(path))
            ng=self.vdev.configure(hef,ConfigureParams.create_from_hef(hef,interface=HailoStreamInterface.PCIe))[0]
            ip=InputVStreamParams.make(ng,format_type=FormatType.UINT8)
            op=OutputVStreamParams.make(ng,format_type=FormatType.UINT8 if name in uint8_outputs else FormatType.FLOAT32)   # FPGA needs raw uint8
            self.pipes[name]=self.stack.enter_context(InferVStreams(ng,ip,op))   # scheduler: no activate()
            self.inputs[name]=hef.get_input_vstream_infos()[0];self.outputs[name]=hef.get_output_vstream_infos()
            print(f'[scene] {name}: {Path(path).name}  in {tuple(self.inputs[name].shape)}  out '
                  +', '.join(f'{o.name}{tuple(o.shape)}' for o in self.outputs[name]),flush=True)
    def infer(self,name,x):
        return self.pipes[name].infer({self.inputs[name].name:np.ascontiguousarray(x[None])})
    def close(self):self.stack.close()

# ---------------------------------------------------------------- FPGA (DE10-Lite over SPI, Mode B)
class FpgaLink:
    """Detector post-processing on the FPGA: Pi prefilter -> Y8PP packet -> SPI -> wait RESULT_READY -> exact-length read.
    run(bbox_q, score_q) -> (boxes xyxy in 960 letterbox px, scores 0-1, classes, timing dict)."""
    def __init__(self,a,bos,sos):
        import sys,spidev
        sys.path.insert(0,str(a.fpga_code));import mode_b_protocol as pb,golden_model as gm
        self.pb=pb;self.a=a
        q=dict(bbox_scale=float(bos[0].quant_info.qp_scale),bbox_zp=float(bos[0].quant_info.qp_zp),
               score_scale=float(sos[0].quant_info.qp_scale),score_zp=float(sos[0].quant_info.qp_zp),qbits=8,sbits=8)
        prm=gm.make_params(q,a.conf,a.iou)
        if (prm['q_thr'],prm['iou_num'],prm['iou_den'])!=(pb.SCORE_Q_THR,pb.IOU_NUM,pb.IOU_DEN):
            raise SystemExit(f"conf/IoU give threshold {prm['q_thr']}, IoU {prm['iou_num']}/{prm['iou_den']}; the RTL is built for {pb.SCORE_Q_THR}, {pb.IOU_NUM}/{pb.IOU_DEN}")
        self.q_thr=prm['q_thr']
        bus,dev=(int(v) for v in a.spi.split('.'))
        self.spi=spidev.SpiDev();self.spi.open(bus,dev);self.spi.mode=0;self.spi.max_speed_hz=a.spi_hz;self.spi.bits_per_word=8;self.spi.lsbfirst=False
        self.ready=pb.ReadyPin(a.ready_gpio) if a.ready_gpio is not None and a.ready_gpio>=0 else None
        if self.ready is not None and self.ready.high():self.spi.xfer2([0]*pb.SPI_READ_BYTES)   # drain an old reply
        self.fid=0;self.ok=0;self.err=0;self.us=[];self.spi_ms=[];self.last={}
        print(f'[scene] FPGA: /dev/spidev{a.spi} {a.spi_hz/1e6:g} MHz, '+(f'RESULT_READY GPIO{a.ready_gpio}' if self.ready else 'fixed 5 ms wait'),flush=True)
    def run(self,bq,sq):
        pb=self.pb;fid=self.fid&0xFFFF;self.fid+=1
        if bq.dtype!=np.uint8 or sq.dtype!=np.uint8:raise SystemExit(f'detector outputs are {bq.dtype}/{sq.dtype}, expected uint8')
        t=time.perf_counter();packet,n_cand=pb.build_packet(bq,sq,fid,self.q_thr);pack=(time.perf_counter()-t)*1e3
        t=time.perf_counter()
        try:
            raw,times=pb.spi_exchange(self.spi,packet,0.005,self.ready,self.a.ready_timeout_ms/1e3,pb.read_bytes_for(n_cand))
            rep=pb.parse_reply(raw)
            if rep['frame_id']!=fid:raise ValueError(f"frame_id {rep['frame_id']} != {fid}")
            if 'ok' not in rep['flags'] or {'crc_error','format_error'}&set(rep['flags']):raise ValueError(f"status {rep['flags']}")
            spi=(time.perf_counter()-t)*1e3;us=rep['cycles_last']/self.a.fclk_mhz
            self.ok+=1;self.us.append(us);self.spi_ms.append(spi)
            self.last=dict(ok=True,candidates=n_cand,packet_bytes=len(packet),n_det=rep['n_det'],fpga_us=round(us,2),
                           spi_write_ms=round(times['spi_write_ms'],3),wait_ms=round(times['wait_ms'],3),spi_read_ms=round(times['spi_read_ms'],3))
            d=np.array(rep['dets'],np.float32).reshape(-1,7)
            return d[:,:4]/16,d[:,5]/255,d[:,4].astype(int),dict(pack_ms=pack,spi_ms=spi)
        except Exception as e:
            self.err+=1;self.last=dict(ok=False,candidates=n_cand,error=f'{type(e).__name__}: {e}')
            print(f'[scene] FPGA error: {self.last["error"]}',flush=True)
            if self.ready is not None and self.ready.high():self.spi.xfer2([0]*pb.SPI_READ_BYTES)   # keep frames in step
            return np.zeros((0,4),np.float32),np.zeros(0,np.float32),np.zeros(0,int),dict(pack_ms=pack,spi_ms=(time.perf_counter()-t)*1e3)
    def summary(self):
        md=lambda x:round(float(np.median(x)),3) if x else None
        return dict(link=f'/dev/spidev{self.a.spi} {self.a.spi_hz/1e6:g} MHz',replies_ok=self.ok,errors=self.err,
                    fpga_compute_us_median=md(self.us),fpga_compute_us_max=round(max(self.us),2) if self.us else None,spi_ms_median=md(self.spi_ms))
    def close(self):
        self.spi.close()
        if self.ready is not None:self.ready.close()

# ---------------------------------------------------------------- drawing
def overlay(frame,fmask,line_y,agree,gate_on,patch,sea,dets,dropped,timing,alpha=0.45):
    h,w=frame.shape[:2];out=frame.copy();th=max(2,w//400)   # line widths scale with the frame
    tint=MASK_BGR[fmask];out=cv2.addWeighted(out,1-alpha,tint,alpha,0)
    ys=line_y(np.array([0,w-1]))
    cv2.line(out,(0,int(round(ys[0]))),(w-1,int(round(ys[1]))),(0,255,255),th+1)
    if patch:
        x,y,s,_=patch;cv2.rectangle(out,(x,y),(x+s,y+s),(255,255,255),th)
        cv2.putText(out,'sea-state patch',(x+4*th,y+s-6*th),cv2.FONT_HERSHEY_SIMPLEX,max(.6,w/2200),(255,255,255),th)
    for b,sc,c in dets:
        x1,y1,x2,y2=map(int,b);cv2.rectangle(out,(x1,y1),(x2,y2),DET_BGR[c],th+1)
        cv2.putText(out,f'{mp.NAMES[c]} {sc:.2f}',(x1,max(22,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,max(.7,w/1800),DET_BGR[c],th)
    for b,sc,c in dropped:
        x1,y1,x2,y2=map(int,b);cv2.rectangle(out,(x1,y1),(x2,y2),(0,0,255),max(1,th//2))
    lines=['mask: water = cyan, sky = purple, obstacle = red',f'horizon agreement {agree:.2f}'+('  (gate ON)' if gate_on else '  (gate off)'),
           (f'sea state: {sea["category"]}  Beaufort {sea["beaufort"]}  ({sea["prob"]:.2f})' if sea else 'sea state: no water patch'),
           '  '.join(f'{k} {v:.1f}' for k,v in timing.items())+' ms']
    s=max(.5,w/1600)
    for i,t in enumerate(lines):
        p=(12,int(30*s/.6)+i*int(30*s/.6))
        cv2.putText(out,t,p,cv2.FONT_HERSHEY_SIMPLEX,s,(0,0,0),th*3);cv2.putText(out,t,p,cv2.FONT_HERSHEY_SIMPLEX,s,(255,255,255),th)
    return out

# ---------------------------------------------------------------- main
def frames_from(a):
    if a.images:
        files=sorted(p for p in a.images.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp'))
        for p in files[:a.frames] if a.frames else files:
            img=cv2.imread(str(p))
            if img is not None:yield p.stem,img
    else:
        src=int(a.video) if a.video.isdigit() else a.video
        cap=cv2.VideoCapture(src);k=0
        if not cap.isOpened():raise SystemExit(f'cannot open {a.video}')
        while True:
            ok,img=cap.read()
            if not ok:
                if a.loop and not isinstance(src,int):cap.set(cv2.CAP_PROP_POS_FRAMES,0);continue
                break
            yield f'frame_{k:05d}',img;k+=1
            if a.frames and k>=a.frames:break
        cap.release()

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--images',type=Path);src.add_argument('--video',help='video file, or camera index such as 0')
    ap.add_argument('--models',type=Path,default=HERE,help='folder with water.hef, horizon.hef, seastate.hef')
    ap.add_argument('--det-hef',type=Path,help='also run the maritime6 detector (e.g. ../maritime6_pi/maritime6_960.hef)')
    ap.add_argument('--frames',type=int,default=0,help='0 = all');ap.add_argument('--loop',action='store_true')
    ap.add_argument('--gate',action='store_true',help='drop detections above the horizon (when the line agrees with the mask)')
    ap.add_argument('--gate-margin',type=float,default=20,help='frame px a box bottom may sit above the line')
    ap.add_argument('--agree-tol',type=float,default=30);ap.add_argument('--agree-min',type=float,default=0.5)
    ap.add_argument('--smooth',type=float,default=0.0,help='sea-state smoothing over frames, e.g. 0.8 for video')
    ap.add_argument('--conf',type=float,default=0.25);ap.add_argument('--iou',type=float,default=0.45)
    ap.add_argument('--scene-every',type=int,default=3,help='run water/horizon/sea state every N video frames (detector runs every frame)')
    ap.add_argument('--no-det-thread',action='store_true',help='run the detector in the main thread (no overlap with the scene models)')
    ap.add_argument('--fpga',action='store_true',help='detector DFL/decode/NMS on the DE10-Lite over SPI (needs --det-hef)')
    ap.add_argument('--spi',default='0.0',metavar='BUS.DEV');ap.add_argument('--spi-hz',type=int,default=20_000_000)
    ap.add_argument('--ready-gpio',type=int,default=25,help='Pi GPIO (BCM) wired to RESULT_READY (JP1 pin 5)')
    ap.add_argument('--ready-timeout-ms',type=float,default=100);ap.add_argument('--fclk-mhz',type=float,default=100.0)
    ap.add_argument('--fpga-code',type=Path,default=HERE.parent/'maritime6_pi'/'mode_b_spi',help='folder with mode_b_protocol.py and golden_model.py')
    ap.add_argument('--show',action='store_true',help='live window (q quits)');ap.add_argument('--display-height',type=int,default=600,help='live window height in pixels');ap.add_argument('--save',type=Path,help='write overlays to this mp4')
    ap.add_argument('--overlays',type=int,default=20,help='with --images: save this many overlay jpgs')
    ap.add_argument('--out',type=Path,default=Path('scene_results'))
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    hefs={n:a.models/f'{n}.hef' for n in ('water','horizon','seastate')}
    if a.det_hef:hefs['det']=a.det_hef
    if a.fpga and not a.det_hef:ap.error('--fpga needs --det-hef')
    hm=HailoModels(hefs,uint8_outputs=('det',) if a.fpga else ())
    if a.det_hef:bos,sos=mp.group_outputs(hm.outputs['det'])
    fpga=FpgaLink(a,bos,sos) if a.fpga else None
    smoother=SeaSmoother(a.smooth);rows=[];writer=None;n=0;t_start=time.perf_counter()
    jl=open(a.out/'results.jsonl','w')
    if a.images:a.scene_every=1                    # stills: every image needs its own scene
    pool=ThreadPoolExecutor(1) if a.det_hef and not a.no_det_thread else None
    WIN='Maritime6 scene (Hailo-8L)'

    def detect(frame,w,h):
        """Detector on the Hailo + post-processing (FPGA or CPU) -> boxes in frame px, scores, classes, timings."""
        D={};t=time.perf_counter();rgb,dr,dpad=mp.letterbox(frame);res=hm.infer('det',rgb);D['det']=(time.perf_counter()-t)*1e3
        if fpga:   # DFL + decode + NMS on the FPGA
            b,sc,c,F=fpga.run(mp.assemble(res,bos,64),mp.assemble(res,sos,6))
            D.update(fpga_pack=F['pack_ms'],fpga_spi=F['spi_ms']);t=time.perf_counter()
        else:
            t=time.perf_counter()
            b,sc,c=mp.decode(mp.assemble(res,bos,64).astype(np.float32),mp.assemble(res,sos,6).astype(np.float32),a.conf,a.iou)
        boxes=mp.unletterbox(b,dr,dpad,w,h);D['det_post']=(time.perf_counter()-t)*1e3
        return boxes,sc,c,D

    S=None   # latest scene result, reused between --scene-every runs
    try:
        for name,frame in frames_from(a):
            h,w=frame.shape[:2];T={};t0=time.perf_counter()
            fut=pool.submit(detect,frame,w,h) if pool else None    # detector runs while the scene models run
            fresh=S is None or n%a.scene_every==0
            if fresh:
                t=time.perf_counter();canvas,r,pad=letterbox_wh(frame);T['letterbox']=(time.perf_counter()-t)*1e3
                t=time.perf_counter();wo=hm.infer('water',canvas);T['water']=(time.perf_counter()-t)*1e3
                t=time.perf_counter();ho=hm.infer('horizon',canvas);T['horizon']=(time.perf_counter()-t)*1e3
                t=time.perf_counter()
                mask=water_mask(next(iter(wo.values()))[0])
                yl,yr=(np.asarray(next(iter(ho.values()))).reshape(-1)[:2]*CH).tolist()
                box=content_box(r,pad,w,h)
                agree=horizon_agreement(mask,yl,yr,box,a.agree_tol)
                line_y=frame_line(yl,yr,r,pad)
                patch=find_sea_patch(mask,box,yl,yr,r,pad,(w,h))
                cm=mask[box[1]:box[3],box[0]:box[2]];share=np.bincount(cm.reshape(-1),minlength=3)/cm.size
                T['scene_post']=(time.perf_counter()-t)*1e3
                sea=None
                if patch:
                    t=time.perf_counter();so=hm.infer('seastate',seastate_input(frame,patch));T['seastate']=(time.perf_counter()-t)*1e3
                    p=smoother.update(softmax(np.asarray(next(iter(so.values()))).reshape(-1)[:8]));k=int(p.argmax())
                    sea=dict(beaufort=k+1,category=SEA_CATEGORY[k],prob=float(p[k]),probs=[round(float(v),4) for v in p])
                S=dict(mask=mask,yl=yl,yr=yr,r=r,pad=pad,box=box,agree=agree,line_y=line_y,patch=patch,share=share,sea=sea)
            mask,yl,yr,r,pad,agree,line_y,patch,share,sea=(S[k] for k in ('mask','yl','yr','r','pad','agree','line_y','patch','share','sea'))
            dets=[];dropped=[];gate_on=bool(a.gate and agree>=a.agree_min)
            if a.det_hef:
                boxes,sc,c,D=fut.result() if fut else detect(frame,w,h);T.update(D)
                for bi,si,ci in zip(boxes,sc,c):
                    item=(bi.tolist(),float(si),int(ci))
                    if gate_on and bi[3]<float(line_y((bi[0]+bi[2])/2))-a.gate_margin:dropped.append(item)
                    else:dets.append(item)
            T['total']=(time.perf_counter()-t0)*1e3
            row=dict(frame=name,size=[w,h],scene_fresh=fresh,water_share={k:round(float(v),4) for k,v in zip(WATER_CLASSES,share)},
                     horizon_canvas=[round(yl,2),round(yr,2)],horizon_frame=[round(float(v),2) for v in line_y(np.array([0,w-1]))],
                     horizon_agreement=round(agree,3),gate_applied=gate_on,sea_patch=list(patch) if patch else None,sea=sea,
                     detections=len(dets),dropped_by_gate=len(dropped),ms={k:round(v,3) for k,v in T.items()})
            if fpga:row['fpga']=fpga.last
            print(f"[scene] {name}{'' if fresh else '*'}: water {share[1]:.2f} sky {share[2]:.2f} | horizon agree {agree:.2f}"
                  +(f" | sea {sea['category']} B{sea['beaufort']}" if sea else ' | sea -')
                  +(f" | dets {len(dets)} dropped {len(dropped)}" if a.det_hef else '')
                  +(f" | FPGA {fpga.last.get('fpga_us',0):.1f} us, SPI {T.get('fpga_spi',0):.2f} ms"+('' if fpga.last.get('ok') else ' ERROR') if fpga else '')
                  +f" | {T['total']:.1f} ms",flush=True)
            if a.images and n<a.overlays:   # stills: full-resolution overlay
                ov=overlay(frame,mask_to_frame(mask,r,pad,w,h),line_y,agree,gate_on,patch,sea,dets,dropped,{k:v for k,v in T.items() if k!='total'})
                cv2.imwrite(str(a.out/f'{name}_scene.jpg'),ov)
            if a.show or a.save:            # video: draw at window size (much cheaper than full 1080p)
                t=time.perf_counter()
                sf=min(1.0,a.display_height/h);ws,hs=round(w*sf),round(h*sf)
                small=cv2.resize(frame,(ws,hs),interpolation=cv2.INTER_AREA) if sf<1 else frame
                x0,y0,x1,y1=content_box(r,pad,w,h)
                fm=cv2.resize(mask[y0:y1,x0:x1],(ws,hs),interpolation=cv2.INTER_NEAREST)
                ly=lambda x,_l=line_y,_s=sf:_l(np.asarray(x,np.float32)/_s)*_s
                ps=tuple(int(round(v*sf)) for v in patch[:3])+(patch[3],) if patch else None
                scale=lambda L:[([v*sf for v in b],s_,c_) for b,s_,c_ in L]
                ov=overlay(small,fm,ly,agree,gate_on,ps,sea,scale(dets),scale(dropped),{k:v for k,v in T.items() if k!='total'})
                if a.save:
                    if writer is None:writer=cv2.VideoWriter(str(a.save),cv2.VideoWriter_fourcc(*'mp4v'),25,(ws,hs))
                    writer.write(ov)
                if a.show:
                    if n==0:cv2.namedWindow(WIN,cv2.WINDOW_NORMAL)
                    cv2.imshow(WIN,ov)
                    if cv2.waitKey(1)&0xFF in (ord('q'),27):n+=1;rows.append(row);jl.write(json.dumps(row)+'\n');break
                T['draw']=(time.perf_counter()-t)*1e3
            T['loop']=(time.perf_counter()-t0)*1e3
            row['ms'].update(draw=round(T.get('draw',0.0),3),loop=round(T['loop'],3))
            rows.append(row);jl.write(json.dumps(row)+'\n')
            n+=1
    finally:
        if pool:pool.shutdown(wait=True)
        jl.close();hm.close()
        if fpga:fpga.close()
        if writer:writer.release()
        if a.show:cv2.destroyAllWindows()
    wall=time.perf_counter()-t_start
    keys=sorted({k for r in rows for k in r['ms']})
    summary=dict(frames=len(rows),models={k:str(v) for k,v in hefs.items()},
                 median_ms={k:round(float(np.median([r['ms'][k] for r in rows if k in r['ms']])),3) for k in keys},
                 p95_ms={k:round(float(np.percentile([r['ms'][k] for r in rows if k in r['ms']],95)),3) for k in keys},
                 fps_from_median_total=round(1000/float(np.median([r['ms']['total'] for r in rows])),2) if rows else None,
                 fps_from_median_loop_incl_draw=round(1000/float(np.median([r['ms']['loop'] for r in rows])),2) if rows else None,
                 scene_every=a.scene_every,det_thread=bool(a.det_hef and not a.no_det_thread),
                 wall_fps=round(len(rows)/wall,2) if wall else None,
                 sea_patch_found=sum(r['sea'] is not None for r in rows),gate_applied=sum(r['gate_applied'] for r in rows),
                 dropped_by_gate=sum(r['dropped_by_gate'] for r in rows),
                 fpga=fpga.summary() if fpga else None,
                 note='ms per stage: letterbox, water, horizon, seastate, det = Hailo inference incl. transfer; scene_post / det_post = CPU; '
                      'fpga_pack = Pi prefilter + packet, fpga_spi = SPI write + wait RESULT_READY + read (incl. FPGA compute); '
                      'total = processing (detector in parallel thread unless --no-det-thread); loop = total + draw/show. '
                      'Scene stages appear only on frames where the scene models ran (--scene-every).')
    json.dump(summary,open(a.out/'summary.json','w'),indent=1)
    print(json.dumps(summary,indent=1));print('Saved',a.out/'summary.json')

if __name__=='__main__':main()
