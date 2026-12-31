"""Regression cases for class-aware IoU matching."""
import importlib.util
from pathlib import Path

import pytest
from minesafe.perception.hog_evaluation import Detection, box_iou, evaluate_frame, ratios


def detection(box, score=1.0, name='pedestrian'):
    return Detection(box,name,score)


def test_iou_known_and_disjoint():
    assert box_iou((0,0,20,40),(5,0,25,40)) == pytest.approx(0.6)
    assert box_iou((0,0,10,10),(10,0,20,10)) == 0
    assert box_iou((0,0,0,0),(0,0,0,0)) == 0
    assert box_iou((213,172,237,220),(180,68,275,258)) == pytest.approx(1152/18050)


def test_match_once_by_descending_score_and_class():
    truth=[detection((0,0,20,40))]
    predictions=[detection((0,0,20,40),0.3),detection((0,0,20,40),0.9),detection((0,0,20,40),1,'truck')]
    result=evaluate_frame(predictions,truth)
    assert (result['tp'],result['fp'],result['fn']) == (1,2,0)
    assert result['matches'] == [(1,0,1.0)]


def test_iou_half_is_inclusive_and_hidden_is_not_an_invented_fn():
    result=evaluate_frame([detection((0,0,10,40))],[detection((0,0,20,40))])
    assert result['tp'] == 1
    hidden=evaluate_frame([detection((0,0,10,40))],[])
    assert (hidden['tp'],hidden['fp'],hidden['fn']) == (0,1,0)
    assert ratios(0,0,0)=={'precision':None,'recall':None}


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError): box_iou((10,0,0,1),(0,0,1,1))
    with pytest.raises(ValueError): evaluate_frame([detection((0,0,1,1),float('nan'))],[])


def _runner():
    path=Path(__file__).resolve().parents[2]/'scripts/perception/run_hog_evaluation.py'
    spec=importlib.util.spec_from_file_location('hog_evaluation_runner',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_input_pair_never_mixes_sources(tmp_path):
    runner=_runner()
    project=(tmp_path/'video.mp4',tmp_path/'labels.csv')
    fallback=(tmp_path/'fallback.mp4',tmp_path/'fallback.csv')
    fallback[0].touch();fallback[1].touch()
    assert runner.select_input_pair(None,None,project,fallback)==fallback
    project[0].touch()
    with pytest.raises(ValueError,match='Incomplete'):
        runner.select_input_pair(None,None,project,fallback)
    with pytest.raises(ValueError,match='together'):
        runner.select_input_pair(project[0],None,project,fallback)


def test_match_records_keep_original_proposal_identity():
    runner=_runner()
    selected=[(3,detection((0,0,20,40),0.9))]
    rows=runner.match_records(15,{'timestamp_s':'0.750','object_id':'person-1'},0.5,selected,[(0,0,0.75)])
    assert rows==[{'frame_id':15,'timestamp_s':'0.750','margin_threshold':0.5,'proposal_id':3,'reference_object_id':'person-1','iou':0.75}]


def test_unregistered_pair_is_rejected(tmp_path):
    runner=_runner()
    video=tmp_path/'video.mp4';video.write_bytes(b'not the registered video')
    annotations=tmp_path/'labels.csv';annotations.write_text('not the registered labels')
    refs={0:({'sequence_id':'unregistered'},[])}
    with pytest.raises(ValueError,match='not listed together'):
        runner.verify_input_pair(video,annotations,refs,manifest_path=tmp_path/'missing.yaml')
