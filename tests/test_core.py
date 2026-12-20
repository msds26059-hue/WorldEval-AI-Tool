"""Contract, mathematical and leakage-prevention checks with unittest."""
import copy
import csv
import io
import json
from dataclasses import replace
import unittest
import numpy as np
from src.data_processing import parse_csv,episodes_csv,Episode
from src.constants import LABELS,MAX_BYTES
from src.feature_extraction import motion_features,matrix
from src.synthetic_data import generate_benchmark,split_integrity,generate_policy_tasks
from src.evaluator import fit_evaluator,evaluate_episodes,evaluate_csv
from src.action_classifier import fit_classifier
from src.evaluation_metrics import geometric_score,geometry_parameters,command_metric
from src.policy_evaluation import matched_task_rank_validation

def basic_csv(**overrides):
    fieldnames=['policy','episode','step','command','x','y']
    rows=[dict(policy='P',episode='e1',step=i,command='right',x=i,y=0) for i in range(5)]
    rows[2].update(overrides)
    out=io.StringIO();writer=csv.DictWriter(out,fieldnames=fieldnames);writer.writeheader();writer.writerows(rows)
    return out.getvalue()

class DataContracts(unittest.TestCase):
    def test_valid_and_bom(self):
        self.assertEqual(len(parse_csv('\ufeff'+basic_csv())),1)
    def test_empty(self):
        with self.assertRaises(ValueError):parse_csv('')
    def test_required_columns(self):
        with self.assertRaises(ValueError):parse_csv('policy,x,y\na,1,2\n')
    def test_missing_coordinate(self):
        with self.assertRaises(ValueError):parse_csv(basic_csv(x=''))
    def test_nonfinite(self):
        for value in ['nan','inf','-inf','1e999','text']:
            with self.subTest(value=value),self.assertRaises(ValueError):parse_csv(basic_csv(x=value))
    def test_duplicate_step(self):
        with self.assertRaises(ValueError):parse_csv(basic_csv(step=1))
    def test_step_gap(self):
        with self.assertRaises(ValueError):parse_csv(basic_csv(step=8))
    def test_noninteger_steps(self):
        with self.assertRaises(ValueError):parse_csv(basic_csv(step='2.0'))
    def test_conflicting_commands(self):
        with self.assertRaises(ValueError):parse_csv(basic_csv(command='left'))
    def test_unknown_command(self):
        with self.assertRaises(ValueError):parse_csv(basic_csv(command='jump'))
    def test_oversized_body(self):
        with self.assertRaises(ValueError):parse_csv('a'*(MAX_BYTES+1))
    def test_reference_pair_required(self):
        with self.assertRaises(ValueError):parse_csv(basic_csv().replace('x,y','x,y,ref_x'))
    def test_inconsistent_row_width(self):
        with self.assertRaises(ValueError):parse_csv(basic_csv()+',extra\n')
    def test_duplicate_headers(self):
        with self.assertRaises(ValueError):parse_csv(basic_csv().replace('x,y','x,x'))
    def test_unsorted_steps_reordered(self):
        lines=basic_csv().splitlines();eps=parse_csv('\n'.join([lines[0],*reversed(lines[1:])]))
        np.testing.assert_array_equal(eps[0].points[:,0],np.arange(5))

class ModelAndMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes=generate_benchmark();cls.ev=fit_evaluator(cls.episodes,'logistic_regression')
        cls.parts={s:[e for e in cls.episodes if e.split==s] for s in ['train','calibration','validation','test']}
    def test_group_disjointness_and_hashes(self):
        audit=split_integrity(self.episodes)
        self.assertEqual(audit['cross_split_group_overlap'],0);self.assertEqual(audit['episode_counts']['test'],600)
    def test_copy_across_split_rejected(self):
        modified=list(self.episodes)
        train=next(e for e in modified if e.split=='train');idx=next(i for i,e in enumerate(modified) if e.split=='test')
        modified[idx]=replace(modified[idx],points=train.points.copy())
        with self.assertRaises(ValueError):split_integrity(modified)
    def test_scene_overlap_rejected(self):
        calibration=[replace(e,group=self.parts['train'][0].group) for e in self.parts['calibration']]
        with self.assertRaises(ValueError):fit_classifier(self.parts['train'],calibration)
    def test_single_class_fit_rejected(self):
        with self.assertRaises(ValueError):fit_classifier([e for e in self.parts['train'] if e.observed_action=='left'],self.parts['calibration'])
    def test_features_translation_invariant(self):
        points=self.episodes[0].points
        np.testing.assert_allclose(motion_features(points),motion_features(points+np.array([100,-50])),atol=1e-12)
    def test_classifier_features_ignore_command(self):
        e=self.episodes[0]
        np.testing.assert_array_equal(matrix([e]),matrix([replace(e,command='right',policy='changed')]))
    def test_probabilities_normalized(self):
        q=self.ev.classifier.probabilities(matrix(self.parts['test'][:10]))
        np.testing.assert_allclose(q.sum(axis=1),1);self.assertTrue(np.all(q>=0))
    def test_calibration_does_not_change_argmax(self):
        x=matrix(self.parts['test'])
        np.testing.assert_array_equal(self.ev.classifier.probabilities(x).argmax(axis=1),self.ev.classifier.probabilities(x,False).argmax(axis=1))
    def test_moving_and_stay_geometry_bounds(self):
        parameters=self.ev.geometry
        for points in [np.zeros((5,2)),np.c_[np.arange(5),np.zeros(5)],np.c_[-np.arange(5),np.zeros(5)]]:
            for action in LABELS:
                score=geometric_score(points,action,parameters)[0]
                self.assertTrue(np.isfinite(score) and 0<=score<=1)
        self.assertEqual(geometric_score(np.zeros((5,2)),'right',parameters)[0],0)
        self.assertEqual(geometric_score(np.zeros((5,2)),'stay',parameters)[0],1)
    def test_reference_error_known_and_origin_alignment(self):
        points=np.c_[np.arange(5),np.zeros(5)]
        e=Episode('P','e','right',points,reference=2*points+10)
        row=evaluate_episodes([e],self.ev)['episodes'][0]
        self.assertAlmostEqual(row['ade'],2.);self.assertAlmostEqual(row['fde'],4.)
    def test_constant_reference_no_division_by_zero(self):
        e=Episode('P','e','right',np.c_[np.arange(5),np.zeros(5)],reference=np.zeros((5,2)))
        row=evaluate_episodes([e],self.ev)['episodes'][0]
        self.assertAlmostEqual(row['ade'],2.)
    def test_missing_reference_is_unavailable(self):
        result=evaluate_csv(basic_csv(),self.ev)
        self.assertIsNone(result['episodes'][0]['ade']);self.assertIsNone(result['classification_metrics'])
    def test_missing_labels_never_use_command_as_truth(self):
        result=evaluate_csv(basic_csv(),self.ev)
        self.assertIsNone(result['command_metrics'])
    def test_binary_prevalence_and_majority_baseline(self):
        m=command_metric([0,0,0,1],[.1,.2,.4,.9])
        self.assertEqual(m['positive_prevalence'],.25);self.assertEqual(m['majority_class_accuracy'],.75)
    def test_json_has_no_nonfinite_values(self):
        json.dumps(evaluate_csv(basic_csv(),self.ev),allow_nan=False)
    def test_roundtrip_csv(self):
        sample=self.parts['test'][:3];again=parse_csv(episodes_csv(sample,training=True))
        self.assertEqual([e.observed_action for e in sample],[e.observed_action for e in again]);np.testing.assert_allclose(sample[0].points,again[0].points,atol=1e-8)
    def test_unmatched_policy_validation_unavailable(self):
        result=evaluate_csv(basic_csv(),self.ev)
        self.assertFalse(matched_task_rank_validation(result['episodes'])['available'])
    def test_policy_outcome_is_not_action_match(self):
        demo,_,_=generate_policy_tasks(tasks=15)
        result=evaluate_episodes(demo,self.ev)
        self.assertTrue(any(r['match'] and not r['task_success'] for r in result['episodes']))
        matched=matched_task_rank_validation(result['episodes'],repeats=20)
        self.assertTrue(matched['available']);self.assertEqual(matched['shared_tasks'],15)
    def test_repeated_policy_task_rejected_for_rank(self):
        demo,_,_=generate_policy_tasks(tasks=10)
        rows=evaluate_episodes(demo,self.ev)['episodes'];rows.append(rows[0])
        self.assertFalse(matched_task_rank_validation(rows,repeats=10)['available'])

if __name__=='__main__':unittest.main()
