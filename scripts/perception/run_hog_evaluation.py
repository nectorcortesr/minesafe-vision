#!/usr/bin/env python3
"""Run a synthetic HOG pedestrian evaluation with reproducible evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from minesafe.perception.hog_evaluation import Detection, HogPedestrianDetector, evaluate_frame, ratios

ARTIFACTS=ROOT/'artifacts/perception/hog_diagnostic'
PROJECT_VIDEO=ROOT/'data/clips/annotation_alignment_development.mp4'
PROJECT_ANNOTATIONS=ROOT/'data/annotations/annotation_alignment_development.csv'
FALLBACK_VIDEO=ARTIFACTS/'input_synthetic.mp4'
FALLBACK_ANNOTATIONS=ARTIFACTS/'reference.csv'
MANIFEST=ROOT/'data/manifests/sequence_manifest.yaml'
KNOWN_FALLBACK_HASHES=('f76492815ea5859f65d15957dabe0b39186d6034f5dfea7d6b6865fdeefaa8ec',
                       '354bd5925d3ad67565fe0c072397a24bb1fb711f68699bfeab0f894fa8439ef4')
IMAGE=ROOT/'data/synthetic/hog_generated_pedestrian.png'
IMAGE_REFERENCE=ROOT/'data/synthetic/hog_generated_reference.json'
THRESHOLDS=(0.25,0.50)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_input_pair(video, annotations, project_pair, fallback_pair):
    """Choose the video and labels together, never from different sources."""
    if (video is None) != (annotations is None):
        raise ValueError('Supply --video and --references together')
    if video is not None:
        return video, annotations
    for pair in (project_pair, fallback_pair):
        present=tuple(path.is_file() for path in pair)
        if all(present): return pair
        if any(present): raise ValueError(f'Incomplete video/reference pair: {pair}')
    raise ValueError('No complete synthetic video/reference pair exists')


def verify_input_pair(video, annotation_path, refs, manifest_path=MANIFEST):
    """Accept a manifest-listed pair or the exact prior synthetic fixture."""
    sequence_ids={row['sequence_id'] for row,_ in refs.values()}
    if len(sequence_ids)!=1: raise ValueError('References must belong to one sequence')
    sequence_id=next(iter(sequence_ids))
    if manifest_path.is_file():
        document=yaml.safe_load(manifest_path.read_text(encoding='utf-8')) or {}
        for clip in document.get('clips',[]):
            if clip.get('sequence_id') != sequence_id or not clip.get('available'):
                continue
            expected_video=(ROOT/clip['video_path']).resolve()
            expected_annotations=(ROOT/clip['annotation_path']).resolve()
            if video.resolve()==expected_video and annotation_path.resolve()==expected_annotations:
                return 'manifest'
    if (sha(video),sha(annotation_path))==KNOWN_FALLBACK_HASHES:
        return 'known synthetic fixture hashes'
    raise ValueError('Video/reference pair is not listed together in the manifest and does not match the known synthetic fixture')


def read_references(path):
    with path.open(newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    result={}
    for row in rows:
        index=int(row['frame_id'])
        if index in result: raise ValueError(f'Duplicate reference frame {index}')
        visibility=row['visibility']
        if visibility not in ('VISIBLE','NOT_OBSERVED'): raise ValueError(f'Invalid visibility at {index}')
        refs=[]
        if visibility=='VISIBLE':
            coords=tuple(int(row[k]) for k in ('bbox_x1_px','bbox_y1_px','bbox_x2_px','bbox_y2_px'))
            refs=[Detection(coords,row['class_id'],1.0)]
        result[index]=(row,refs)
    if set(result)!=set(range(len(rows))): raise ValueError('Reference IDs must be consecutive from zero')
    return result


def write_csv(path, rows, fields):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def match_records(frame, row, threshold, selected_indexed, matches):
    """Keep original proposal IDs even after score filtering."""
    return [
        {'frame_id':frame,'timestamp_s':row['timestamp_s'],'margin_threshold':threshold,
         'proposal_id':selected_indexed[prediction_index][0],
         'reference_object_id':row['object_id'],'iou':overlap}
        for prediction_index, _reference_index, overlap in matches
    ]


def annotate(image, ref, predictions, matches, label):
    frame=np.vstack((image.copy(),np.full((30,image.shape[1],3),20,dtype=np.uint8))); matched={item[0] for item in matches}
    for item in ref:
        x1,y1,x2,y2=map(round,item.box);cv2.rectangle(frame,(x1,y1),(x2,y2),(0,220,0),2)
    for index,item in enumerate(predictions):
        x1,y1,x2,y2=map(round,item.box)
        color=(255,120,0) if index in matched else (0,70,255)
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
    cv2.putText(frame,label,(8,frame.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA)
    return frame


def evaluate_video(video,reference_path,output):
    refs=read_references(reference_path)
    pair_verification=verify_input_pair(video,reference_path,refs)
    capture=cv2.VideoCapture(str(video))
    if not capture.isOpened(): raise RuntimeError(f'Cannot open {video}')
    fps=capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0: raise ValueError('Video FPS must be positive')
    for index,(row,_) in refs.items():
        if abs(float(row['timestamp_s'])-index/fps)>1e-3:
            raise ValueError(f'Timestamp mismatch at frame {index}')
    ok,first=capture.read()
    if not ok: raise RuntimeError('Video has no decodable frames')
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    detector=HogPedestrianDetector(group_threshold=2)
    for _ in range(3): detector.infer(first)
    capture.set(cv2.CAP_PROP_POS_FRAMES,0)
    totals={str(t):{'tp':0,'fp':0,'fn':0,'not_observed_frames':0,'fp_on_not_observed':0} for t in THRESHOLDS}
    per_frame=[]; all_predictions=[]; all_matches=[]; latency=[]; frame=0
    while True:
        ok,image=capture.read()
        if not ok: break
        if frame not in refs: raise ValueError(f'No annotation for video frame {frame}')
        row,reference=refs[frame]
        predictions,elapsed=detector.infer(image);latency.append(elapsed)
        for index,p in enumerate(predictions):
            all_predictions.append({'frame_id':frame,'proposal_id':index,'x1':p.box[0],'y1':p.box[1],'x2':p.box[2],'y2':p.box[3],'class_name':p.class_name,'svm_margin':p.score})
        for threshold in THRESHOLDS:
            selected_indexed=[(index,p) for index,p in enumerate(predictions) if p.score>=threshold]
            selected=[item[1] for item in selected_indexed]
            result=evaluate_frame(selected,reference)
            all_matches.extend(match_records(frame,row,threshold,selected_indexed,result['matches']))
            total=totals[str(threshold)]
            for field in ('tp','fp','fn'): total[field]+=result[field]
            if row['visibility']=='NOT_OBSERVED':
                total['not_observed_frames']+=1;total['fp_on_not_observed']+=result['fp']
            per_frame.append({'frame_id':frame,'timestamp_s':row['timestamp_s'],'visibility':row['visibility'],'margin_threshold':threshold,'tp':result['tp'],'fp':result['fp'],'fn':result['fn'],'matches_iou':';'.join(f'{m[2]:.6f}' for m in result['matches']),'inference_ms':elapsed})
            if threshold==0.25 and frame in (12,15,23):
                label=f'SIMULATION | frame {frame} | {row["visibility"]} | TP {result["tp"]} FP {result["fp"]} FN {result["fn"]}'
                if not cv2.imwrite(str(output/f'video_frame_{frame:02d}.png'),annotate(image,reference,selected,result['matches'],label)): raise OSError('PNG write failed')
        frame+=1
    capture.release()
    if frame!=len(refs): raise ValueError(f'Decoded {frame} frames but reference contains {len(refs)}')
    for item in totals.values(): item.update(ratios(item['tp'],item['fp'],item['fn']))
    write_csv(output/'video_frame_metrics.csv',per_frame,['frame_id','timestamp_s','visibility','margin_threshold','tp','fp','fn','matches_iou','inference_ms'])
    write_csv(output/'video_predictions.csv',all_predictions,['frame_id','proposal_id','x1','y1','x2','y2','class_name','svm_margin'])
    write_csv(output/'video_matches.csv',all_matches,['frame_id','timestamp_s','margin_threshold','proposal_id','reference_object_id','iou'])
    return {'sequence_id':refs[0][0]['sequence_id'],'pair_verification':pair_verification,'frames':frame,'fps':fps,'visible_frames':sum(r[0]['visibility']=='VISIBLE' for r in refs.values()),'input_video':str(video),'reference_csv':str(reference_path),'input_video_sha256':sha(video),'reference_csv_sha256':sha(reference_path),'initialization_ms':detector.initialization_ms,'inference_p50_ms':float(np.percentile(latency,50)),'inference_p95_ms':float(np.percentile(latency,95)),'warmup_frames':3,'group_threshold':2,'metrics':totals}


def evaluate_generated(image_path,annotation_path,output):
    document=json.loads(annotation_path.read_text(encoding='utf-8'))
    image=cv2.imread(str(image_path))
    if image is None: raise RuntimeError(f'Cannot read generated image {image_path}')
    if image.shape[:2]!=(document['image_height_px'],document['image_width_px']): raise ValueError('Image dimensions do not match the manual annotation')
    width=document['detector_image_width_px'];height=document['detector_image_height_px']
    resized=cv2.resize(image,(width,height));sx=width/image.shape[1];sy=height/image.shape[0]
    original=document['reference_xyxy_px'];ref=Detection((original[0]*sx,original[1]*sy,original[2]*sx,original[3]*sy),'pedestrian',1.0)
    detector=HogPedestrianDetector(group_threshold=0)
    predictions,elapsed=detector.infer(resized)
    write_csv(output/'generated_predictions.csv',
              [{'proposal_id':index,'x1':p.box[0],'y1':p.box[1],'x2':p.box[2],'y2':p.box[3],'class_name':p.class_name,'svm_margin':p.score} for index,p in enumerate(predictions)],
              ['proposal_id','x1','y1','x2','y2','class_name','svm_margin'])
    results={}
    for threshold in THRESHOLDS:
        selected=[p for p in predictions if p.score>=threshold]
        result=evaluate_frame(selected,[ref]);results[str(threshold)]={**result,**ratios(result['tp'],result['fp'],result['fn'])}
        label=f'SYNTHETIC GENERATED | margin {threshold:.2f} | TP {result["tp"]} FP {result["fp"]} FN {result["fn"]}'
        if not cv2.imwrite(str(output/f'generated_example_{str(threshold).replace(".","_")}.png'),annotate(resized,[ref],selected,result['matches'],label)): raise OSError('PNG write failed')
    return {'id':document['id'],'source':document['source'],'annotation':document['annotation'],'selection':document['selection'],'reference_original_xyxy_px':original,'reference_resized_xyxy_px':ref.box,'image_sha256':sha(image_path),'annotation_sha256':sha(annotation_path),'model_group_threshold':0,'detections':[{'xyxy_px':p.box,'svm_margin':p.score} for p in predictions],'inference_ms':elapsed,'metrics':results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path);parser.add_argument('--references',type=Path)
    parser.add_argument('--generated-image',type=Path,default=IMAGE);parser.add_argument('--generated-reference',type=Path,default=IMAGE_REFERENCE)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/perception/hog_evaluation');args=parser.parse_args()
    try:
        video_path,reference_path=select_input_pair(args.video,args.references,(PROJECT_VIDEO,PROJECT_ANNOTATIONS),(FALLBACK_VIDEO,FALLBACK_ANNOTATIONS))
    except ValueError as error:
        parser.error(str(error))
    for path in (video_path,reference_path,args.generated_image,args.generated_reference):
        if not path.is_file(): parser.error(f'Missing input file: {path}')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    video=evaluate_video(video_path,reference_path,args.output_dir)
    positive=evaluate_generated(args.generated_image,args.generated_reference,args.output_dir)
    coefficients=np.asarray(cv2.HOGDescriptor_getDefaultPeopleDetector(),dtype='<f4').tobytes()
    metadata={'model':'OpenCV built-in HOG + linear SVM; 64x128 window','model_coefficients_sha256_float32_le':hashlib.sha256(coefficients).hexdigest(),'detector_settings':{'hit_threshold':0.0,'win_stride_px':[8,8],'padding_px':[8,8],'pyramid_scale':1.05},'opencv_version':cv2.__version__,'numpy_version':np.__version__,'python_version':platform.python_version(),'platform':platform.platform(),'device':'CPU, OpenCL disabled, one OpenCV thread','model_training_source':'Training data provenance has not been independently verified.','iou_threshold':0.5,'matching':'Greedy by descending SVM margin, highest IoU unused same-class reference, inclusive threshold','unobserved_policy':'No FN when unobserved; unmatched proposals counted as FP and separately reported; no claim of physical absence.','threshold_method':'Filter the same post-grouping outputs; SVM margins are not calibrated probabilities.','timing_scope':'detectMultiScale including internal preprocessing and grouping; excludes decoding, initialization, overlay and writing','command':' '.join(sys.argv),'video':video,'generated_image_exploratory':positive}
    (args.output_dir/'summary.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'video':video,'generated_image_exploratory':positive['metrics']},indent=2))
    print(f'Evidence: {args.output_dir}')

if __name__=='__main__': main()
