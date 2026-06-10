from metrics.f1_score_f1_pa import *
from metrics.fc_score import *
from metrics.precision_at_k import *
from metrics.customizable_f1_score import *
from metrics.AUC import *
from metrics.Matthews_correlation_coefficient import *
from metrics.affiliation.generics import convert_vector_to_events
from metrics.affiliation.metrics import pr_from_events
from metrics.vus.models.feature import Window
from metrics.vus.metrics import get_range_vus_roc
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_recall_fscore_support


def calculate_raw_scores(pred_labels, gt_labels):
    pred_labels = np.asarray(pred_labels).astype(int)
    gt_labels = np.asarray(gt_labels).astype(int)
    accuracy = accuracy_score(gt_labels, pred_labels)
    precision, recall, f_score, _ = precision_recall_fscore_support(
        gt_labels,
        pred_labels,
        average="binary",
        zero_division=0,
    )
    return accuracy, precision, recall, f_score


def calculate_point_adjusted_scores(pred_labels, gt_labels):
    pred_labels = np.asarray(pred_labels).astype(int).copy()
    gt_labels = np.asarray(gt_labels).astype(int)
    return get_adjust_F1PA(pred_labels, gt_labels)


def combine_all_evaluation_scores(pred_labels, gt_labels, anomaly_scores):
    pred_labels = np.asarray(pred_labels).astype(int)
    gt_labels = np.asarray(gt_labels).astype(int)

    events_pred = convert_vector_to_events(pred_labels)
    events_gt = convert_vector_to_events(gt_labels)
    Trange = (0, len(gt_labels))
    affiliation = pr_from_events(events_pred, events_gt, Trange)
    adjusted_pred_labels = pred_labels.copy()
    pa_accuracy, pa_precision, pa_recall, pa_f_score = get_adjust_F1PA(adjusted_pred_labels, gt_labels)
    MCC_score = MCC(adjusted_pred_labels, gt_labels)
    vus_results = get_range_vus_roc(adjusted_pred_labels, gt_labels, 100) # default slidingWindow = 100
    
    score_list_simple = {
                  "pa_accuracy":pa_accuracy, 
                  "pa_precision":pa_precision, 
                  "pa_recall":pa_recall, 
                  "pa_f_score":pa_f_score,
                  "MCC_score":MCC_score, 
                  "Affiliation precision": affiliation['precision'], 
                  "Affiliation recall": affiliation['recall'],
                  "R_AUC_ROC": vus_results["R_AUC_ROC"], 
                  "R_AUC_PR": vus_results["R_AUC_PR"],
                  "VUS_ROC": vus_results["VUS_ROC"],
                  "VUS_PR": vus_results["VUS_PR"]
                  }
    
    # return score_list, score_list_simple
    return score_list_simple


def evaluate_binary_prediction_scores(pred_labels, gt_labels, anomaly_scores):
    raw_scores = calculate_raw_scores(pred_labels, gt_labels)
    point_adjusted_scores = calculate_point_adjusted_scores(pred_labels, gt_labels)
    try:
        metric_scores = combine_all_evaluation_scores(pred_labels, gt_labels, anomaly_scores)
    except Exception:
        metric_scores = {}
    return {
        "raw": raw_scores,
        "point_adjusted": point_adjusted_scores,
        "metrics": metric_scores,
    }


if __name__ == '__main__':
    pred_labels = np.load("data/events_pred_MSL.npy")+0
    gt_labels = np.load("data/events_gt_MSL.npy")+0
    anomaly_scores = np.load("data/events_scores_MSL.npy")
    print(len(gt_labels), max(anomaly_scores), min(anomaly_scores))
    score_list_simple = combine_all_evaluation_scores(pred_labels, gt_labels, anomaly_scores)

    for key, value in score_list_simple.items():
        print('{0:21} :{1:10f}'.format(key, value))
