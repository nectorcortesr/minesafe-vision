"""Ground-plane homography diagnostic for pedestrian support points."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from minesafe.paths import PROJECT_ROOT

CONFIG = PROJECT_ROOT / 'configs/geometry/footpoint_projection.yaml'
OUTPUT = PROJECT_ROOT / 'artifacts/geometry/footpoint_projection'
FIT = np.array([[-2.5, 4], [2.5, 4], [2.5, 10], [-2.5, 10]], dtype=np.float64)
REFERENCE = np.array([[-1.5, 5], [1.5, 5], [-1, 8], [1, 8]], dtype=np.float64)


def project(points, height=0.0):
    points = np.asarray(points, dtype=np.float64)
    theta = math.radians(20)
    yc = (3-height)*math.cos(theta)-points[:,1]*math.sin(theta)
    zc = (3-height)*math.sin(theta)+points[:,1]*math.cos(theta)
    return np.column_stack((320+400*points[:,0]/zc, 180+400*yc/zc))


def estimate_homography(image, ground):
    image = np.asarray(image, dtype=np.float64)
    ground = np.asarray(ground, dtype=np.float64)
    if image.shape != (4, 2) or ground.shape != (4, 2) or np.linalg.matrix_rank(np.column_stack((image, np.ones(4)))) < 3 or np.linalg.matrix_rank(np.column_stack((ground, np.ones(4)))) < 3:
        raise ValueError('Invalid calibration: four non-collinear image and ground points are required')
    h, _ = cv2.findHomography(image, ground, method=0)
    if h is None or not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
        raise ValueError('Invalid calibration: homography could not be estimated')
    return h


def compute(height):
    if not math.isfinite(height) or not 0 < height < 3:
        raise ValueError('pedestrian_height_m must be between 0 and 3')
    h = estimate_homography(project(FIT), FIT)
    feet = project(REFERENCE)
    heads = project(REFERENCE, height)
    centers = np.column_stack((feet[:,0], (feet[:,1]+heads[:,1])/2))
    def transform(p):
        return cv2.perspectiveTransform(p.reshape(-1,1,2), h).reshape(-1,2)
    estimates = {'A': transform(centers), 'B': transform(feet)}
    metrics = {}
    for mode, points in estimates.items():
        errors = np.linalg.norm(points-REFERENCE, axis=1)
        pairs = [(0,1),(2,3),(0,3)]
        distance_errors = [abs(np.linalg.norm(points[i]-points[j])-np.linalg.norm(REFERENCE[i]-REFERENCE[j])) for i,j in pairs]
        metrics[mode] = {'position_rmse_m': float(np.sqrt(np.mean(errors**2))), 'distance_mae_m': float(np.mean(distance_errors))}
    return h, feet, heads, estimates, metrics


def render(height, mode):
    h, feet, heads, estimates, metrics = compute(height)
    canvas = np.full((440,1280,3), 245, np.uint8)
    cv2.putText(canvas, 'SIMULATION | CAMERA IMAGE', (12,25), 0, .65, (30,40,50), 2)
    cv2.putText(canvas, f'GROUND PLANE (m) | {mode} | RMSE {metrics[mode]["position_rmse_m"]:.3f} m', (650,25), 0, .55, (30,40,50), 2)
    for p in project(FIT):
        cv2.circle(canvas, tuple(np.rint(p+[0,40]).astype(int)), 5, (0,120,220), -1)
    for i,(foot,head) in enumerate(zip(feet,heads)):
        x,y = foot; top = head[1]
        cv2.rectangle(canvas, (round(x-20),round(top+40)), (round(x+20),round(y+40)), (180,100,30), 2)
        cv2.circle(canvas,(round(x),round(y+40)),4,(20,150,20),-1)
        cv2.putText(canvas,f'R{i+1}',(round(x+22),round(y+40)),0,.45,(20,30,40),1)
    def bev(p): return (round(960+p[0]*85), round(410-(p[1]-3)*48))
    for y in range(4,11,2):
        cv2.line(canvas,bev((-3,y)),bev((3,y)),(210,210,210),1)
        cv2.putText(canvas,f'Y={y} m',bev((-3,y)),0,.36,(60,60,60),1)
    for p in FIT: cv2.circle(canvas,bev(p),5,(0,120,220),-1)
    for i,(ref,est) in enumerate(zip(REFERENCE,estimates[mode])):
        cv2.line(canvas,bev(ref),bev(est),(20,20,220),2)
        cv2.circle(canvas,bev(ref),5,(20,150,20),-1)
        cv2.drawMarker(canvas,bev(est),(200,80,20),cv2.MARKER_CROSS,12,2)
        cv2.putText(canvas,f'R{i+1}',bev(ref),0,.4,(20,30,40),1)
    cv2.putText(canvas,'Orange: fit  Green: reference  Blue: estimate  Red: error', (650,425),0,.4,(30,40,50),1)
    return canvas


def load_height():
    return float(yaml.safe_load(CONFIG.read_text())['pedestrian_height_m'])


def export():
    height=load_height(); h,feet,heads,estimates,metrics=compute(height)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for mode in ('A','B'): cv2.imwrite(str(OUTPUT / f'projection_{mode}.png'),render(height,mode))
    with (OUTPUT/'points.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['id','reference_x_m','reference_y_m','mode','estimate_x_m','estimate_y_m','error_m'])
        for mode,points in estimates.items():
            for i,(ref,p) in enumerate(zip(REFERENCE,points)):
                w.writerow([f'R{i+1}',*ref,mode,*p,np.linalg.norm(p-ref)])
    data={'height_m':height,'camera_height_m':3,'tilt_deg':20,'K':[[400,0,320],[0,400,180],[0,0,1]],'distortion':[0,0,0,0,0],'homography_image_to_ground':h.tolist(),'metrics':metrics,'command':'python3 scripts/geometry/run_footpoint_projection.py --headless','opencv':cv2.__version__}
    (OUTPUT/'run_metadata.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(metrics,indent=2)); print(OUTPUT)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--headless',action='store_true'); args=parser.parse_args()
    if args.headless: export(); return
    mode='B'; height=load_height()
    while True:
        cv2.imshow('MineSafe Vision | Ground projection',render(height,mode))
        key=cv2.waitKey(0)&255
        if key in (27,ord('q')): break
        if key in (ord('a'),ord('b')): mode=chr(key).upper()
        if key==ord('r'): height=load_height()
    cv2.destroyAllWindows()

if __name__ == '__main__': main()
