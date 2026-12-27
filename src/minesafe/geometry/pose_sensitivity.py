"""Evaluate stale and recalibrated ground homographies on synthetic observations."""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
from pathlib import Path
import cv2
import numpy as np
import yaml
from minesafe.geometry.footpoint_projection import estimate_homography
from minesafe.paths import PROJECT_ROOT

CONFIG = PROJECT_ROOT / 'configs/geometry/pose_sensitivity.yaml'
OUTPUT = PROJECT_ROOT / 'artifacts/geometry/pose_sensitivity'
FIT = np.array([[-2.5,4],[2.5,4],[2.5,28],[-2.5,28]], dtype=float)
REFERENCE = np.array([(x,y) for y in (5,10,20,30) for x in (-1,1)], dtype=float)


def load_config(path=CONFIG):
    cfg = yaml.safe_load(Path(path).read_text())
    for name in ('current_height_m','current_tilt_deg','vertical_shift_px','tolerance_m'):
        cfg[name] = float(cfg[name])
        if not math.isfinite(cfg[name]): raise ValueError(f'{name} must be finite')
    if cfg['current_height_m'] <= 0 or not 0 < cfg['current_tilt_deg'] < 89 or cfg['vertical_shift_px'] <= 0 or cfg['tolerance_m'] <= 0:
        raise ValueError('Height, shift, tolerance and tilt must be positive; tilt must be below 89 degrees')
    return cfg


def project(points, height, tilt):
    points=np.asarray(points,dtype=float); t=math.radians(tilt)
    z=height*math.sin(t)+points[:,1]*math.cos(t)
    return np.column_stack((320+400*points[:,0]/z,180+400*(height*math.cos(t)-points[:,1]*math.sin(t))/z))


def ground_point(H, pixel, horizon, valid_sign):
    u,v=map(float,pixel)
    if not np.isfinite([u,v]).all() or (v-horizon)*valid_sign <= 1e-9: return None
    out=H @ np.array([u,v,1.0])
    if not np.isfinite(out).all() or abs(out[2]) < 1e-12: return None
    out=out[:2]/out[2]
    return out if np.isfinite(out).all() else None


def evaluate(cfg):
    height=cfg['current_height_m']; tilt=cfg['current_tilt_deg']; shift=cfg['vertical_shift_px']
    old=estimate_homography(project(FIT,3,20),FIT)
    new=estimate_homography(project(FIT,height,tilt),FIT)
    horizon=180-400*math.tan(math.radians(tilt))
    sign=np.sign(project(FIT[:1],height,tilt)[0,1]-horizon)
    observations=project(REFERENCE,height,tilt)
    old_horizon=180-400*math.tan(math.radians(20))
    old_sign=np.sign(project(FIT[:1],3,20)[0,1]-old_horizon)
    rows=[]
    for i,(ref,obs) in enumerate(zip(REFERENCE,observations)):
        a=ground_point(old,obs,old_horizon,old_sign)
        samples=[ground_point(new,(obs[0],obs[1]+dv),horizon,sign) for dv in (0,-shift,shift)]
        b=samples[0]
        valid=all(p is not None for p in samples)
        displacement=max(float(np.linalg.norm(p-b)) for p in samples[1:]) if valid else None
        rows.append(dict(id=f'R{i+1}',ref=ref,observation=obs,a=a,b=b if valid else None,nominal_b=b,perturbed=samples[1:] if valid else None,displacement=displacement,status='OK' if valid else 'NO PROJECTION'))
    return old,new,horizon,sign,rows


def summary(rows):
    result={}
    for distance in (5,10,20,30):
        group=[r for r in rows if r['ref'][1]==distance]
        result[str(distance)]={}
        for mode in ('a','b'):
            errors=[np.linalg.norm(r[mode]-r['ref']) for r in group if r[mode] is not None]
            result[str(distance)][f'rmse_{mode}_m']=float(np.sqrt(np.mean(np.square(errors)))) if errors else None
        values=[r['displacement'] for r in group if r['displacement'] is not None]
        result[str(distance)]['max_displacement_m']=max(values) if values else None
        result[str(distance)]['no_projection']=sum(r['status']!='OK' for r in group)
    return result


def render(cfg,mode):
    old,new,horizon,sign,rows=evaluate(cfg)
    canvas=np.full((450,1280,3),245,np.uint8)
    # Color ground pixels from their worst valid vertical perturbation, sampled coarsely.
    for y in range(0,360,4):
        for x in range(0,640,8):
            pts=[ground_point(new,(x,y+d),horizon,sign) for d in (0,-cfg['vertical_shift_px'],cfg['vertical_shift_px'])]
            if any(p is None for p in pts): color=(185,185,185)
            else:
                worst=max(np.linalg.norm(p-pts[0]) for p in pts[1:])
                color=(205,220,245) if worst>cfg['tolerance_m'] else (220,238,220)
            canvas[y+45:min(y+49,405),x:x+8]=color
    if 0 <= horizon < 360: cv2.line(canvas,(0,round(horizon)+45),(639,round(horizon)+45),(20,20,220),2)
    cv2.putText(canvas,'SIMULATION | CURRENT CAMERA | RED: HIGH SENSITIVITY', (10,25),0,.48,(30,35,40),1,cv2.LINE_AA)
    cv2.putText(canvas,f'GROUND (m) | {mode} | A stale  B recalibrated', (650,25),0,.5,(30,35,40),1,cv2.LINE_AA)
    def bev(p): return (round(960+float(p[0])*65),round(415-float(p[1])*11))
    for y in (5,10,20,30):
        cv2.line(canvas,bev((-4,y)),bev((4,y)),(195,195,195),1)
        cv2.putText(canvas,str(y)+' m',bev((-4,y)),0,.38,(50,50,50),1)
    for row in rows:
        xy=tuple(np.rint(row['observation']+[0,45]).astype(int)); cv2.circle(canvas,xy,4,(30,140,30),-1)
        cv2.putText(canvas,row['id'],(xy[0]+4,xy[1]-4),0,.35,(30,30,30),1)
        ref=bev(row['ref']); cv2.circle(canvas,ref,5,(30,150,30),-1)
        p=row[mode.lower()]
        if p is None:
            cv2.putText(canvas,'NO PROJECTION',(xy[0]+5,xy[1]+13),0,.32,(20,20,180),1); continue
        cv2.drawMarker(canvas,bev(p),(210,80,20),cv2.MARKER_CROSS,10,2)
        cv2.line(canvas,ref,bev(p),(40,40,210),1)
        if mode=='B' and row['perturbed']:
            for pp in row['perturbed']: cv2.line(canvas,bev(p),bev(pp),(200,100,20),2)
        cv2.putText(canvas,row['id'],ref,0,.35,(30,30,30),1)
    cv2.putText(canvas,'A/B: model  R: reload YAML  G: return  Q: quit', (12,435),0,.43,(30,35,40),1)
    return canvas


def export(config_path=CONFIG, output=OUTPUT):
    cfg=load_config(config_path); old,new,horizon,sign,rows=evaluate(cfg); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    for mode in ('A','B'):
        if not cv2.imwrite(str(output/f'pose_{mode}.png'),render(cfg,mode)): raise OSError('PNG export failed')
    with (output/'landmarks.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['id','reference_x_m','reference_y_m','u_px','v_px','a_x_m','a_y_m','b_x_m','b_y_m','a_error_m','b_error_m','max_shift_m','status'])
        for r in rows:
            a=r['a']; b=r['b']; w.writerow([r['id'],*r['ref'],*r['observation'],*(a if a is not None else ('','')),*(b if b is not None else ('','')),np.linalg.norm(a-r['ref']) if a is not None else '',np.linalg.norm(b-r['ref']) if b is not None else '',r['displacement'] if r['displacement'] is not None else '',r['status']])
    result=summary(rows)
    metadata={'origin':'deterministic synthetic pinhole','K':[[400,0,320],[0,400,180],[0,0,1]],'previous_pose':{'height_m':3,'tilt_deg':20},'configuration':cfg,'horizon_v_px':horizon,'valid_side_sign':float(sign),'H_previous':old.tolist(),'H_current':new.tolist(),'metrics_by_distance_m':result,'commands':['make test','make pose-sensitivity-export','make demo-export'],'opencv':cv2.__version__}
    (output/'run_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(result,indent=2)); return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--headless',action='store_true'); parser.add_argument('--config',type=Path,default=CONFIG); parser.add_argument('--output-dir',type=Path,default=OUTPUT); args=parser.parse_args()
    if args.headless: export(args.config,args.output_dir); return
    cfg=load_config(args.config); mode='B'
    while True:
        cv2.imshow('MineSafe Vision | Pose sensitivity',render(cfg,mode)); key=cv2.waitKey(0)&255
        if key in (ord('q'),27): break
        if key in (ord('a'),ord('b')): mode=chr(key).upper()
        if key==ord('r'): cfg=load_config(args.config)
    cv2.destroyAllWindows()

if __name__=='__main__': main()
