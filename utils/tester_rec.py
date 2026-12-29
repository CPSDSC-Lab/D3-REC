"""REC-8K localization and count evaluation."""

import sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from tqdm import tqdm
from groundingdino.util.base_api import threshold

device = "cuda" if torch.cuda.is_available() else "cpu"


def eval_fn(split, model, loaders, annotations, args):
    print(f"Evaluation on {split} set")
    model.eval()
    loader = loaders[split]

    eval_mae = 0
    eval_rmse = 0

    val_mae = 0.0
    val_rmse = 0.0

    eval_tp = 0
    eval_fp = 0
    eval_fn = 0

    counter = 0
    counter_for_image = 0

    total_num = 0

    progress = tqdm(loader, total=len(loader), desc=split, dynamic_ncols=True, file=sys.stdout)
    for images, captions, shapes, img_caps, density_maps in progress:  # tensor, list, list, list
        anno_b = [annotations[img_cap] for img_cap_list in img_caps for img_cap in img_cap_list]
        img_caps = [img_cap for img_cap_list in img_caps for img_cap in img_cap_list]
        shapes = [shapes[i] for i, caption_list in enumerate(captions) for _ in caption_list]
        images = torch.stack(
            [images[i] for i, caption_list in enumerate(captions) for _ in caption_list], dim=0
        )
        captions = [caption for caption_list in captions for caption in caption_list]  # flatten list of list
        images = images.to(device)
        with torch.no_grad():
            outputs = model(images, captions=captions)
        ## density output
        pred_density_map = outputs["density"].squeeze(1)
        density_maps = density_maps.to(pred_density_map.device)
        ### mae
        total_num += density_maps.shape[0]
        counter_for_image += 1

        ## localization output

        # prepare targets

        targets = prepare_targets(anno_b, shapes)
        # pred_num
        pred_num = torch.sum(pred_density_map, dim=[1, 2]) / args.scale
        gt_num_density = torch.sum(density_maps, dim=[1, 2])
        for i, p in enumerate(targets):
            cnt_err = torch.abs(pred_num[i] - gt_num_density[i])
            val_mae += float(cnt_err.item())
            val_rmse += float((cnt_err**2).item())

        results = threshold(
            outputs,
            captions,
            model.tokenizer,
            text_threshold=0,
            threshold1=args.threshold1,
            threshold2=args.threshold2,
        )
        for b in range(len(results)):
            boxes, logits, phrases = results[b]
            boxes = [box.tolist() for box in boxes]
            logits = logits.tolist()

            points = [[box[0], box[1]] for box in boxes]

            # calculate error
            pred_cnt = len(points)
            gt_cnt = len(targets[b]["points"])
            cnt_err = abs(pred_cnt - gt_cnt)
            eval_mae += cnt_err
            eval_rmse += cnt_err**2

            # calculate loc metric
            TP, FP, FN, precision, recall, f1 = calc_loc_metric(boxes, targets[b]["points"])
            eval_tp += TP
            eval_fp += FP
            eval_fn += FN

            counter += 1

    eval_mae_regression = round(val_mae / total_num, 2)
    eval_rmse_regression = round(val_rmse / total_num, 2) ** 0.5

    eval_mae = eval_mae / counter
    eval_rmse = (eval_rmse / counter) ** 0.5

    eval_precision = eval_tp / (eval_tp + eval_fp) if eval_tp + eval_fp != 0 else 0.0
    eval_recall = eval_tp / (eval_tp + eval_fn) if eval_tp + eval_fn != 0 else 0.0
    eval_f1 = (
        2 * eval_precision * eval_recall / (eval_precision + eval_recall)
        if eval_precision + eval_recall != 0
        else 0.0
    )

    return (
        eval_mae,
        eval_rmse,
        eval_tp,
        eval_fp,
        eval_fn,
        eval_precision,
        eval_recall,
        eval_f1,
        eval_mae_regression,
        eval_rmse_regression,
    )


def threshold_dynamic_density_query(
    outputs, captions, tokenizer, pred_num, threshold1=0.25, threshold2=0.35, k_min=1, k_max=900
):
    bs = outputs["pred_logits"].shape[0]
    ret = []
    for b in range(bs):
        prediction_logits = outputs["pred_logits"].cpu().sigmoid()[b]
        prediction_boxes = outputs["pred_boxes"].cpu()[b]

        tokenized = tokenizer(captions[b])
        input_ids = tokenized["input_ids"]
        end_idx = np.where(np.array(input_ids) == 1012)[0][-1]
        prediction_logits_context = torch.mean(prediction_logits[:, 1:end_idx], dim=1)
        logits = prediction_logits_context

        mask_global = prediction_logits[:, 0].gt(float(threshold1))
        if end_idx > 1:
            mask_local = prediction_logits[:, 1:end_idx].gt(float(threshold2)).all(dim=1)
            mask = mask_global & mask_local
        else:
            mask = mask_global

        candidate_boxes = prediction_boxes[mask]
        candidate_logits = logits[mask]
        if candidate_logits.numel() == 0:
            candidate_boxes = prediction_boxes
            candidate_logits = logits

        topk = int(pred_num[b])
        topk = max(int(k_min), min(int(k_max), topk))
        topk = min(topk, int(candidate_logits.numel()))
        if topk <= 0:
            ret.append((candidate_boxes[:0], candidate_logits[:0]))
            continue
        candidate_logits = candidate_logits.reshape(-1)
        _, indices = torch.topk(candidate_logits, topk, dim=0)
        indices = indices.reshape(-1)
        selected_boxes = candidate_boxes.index_select(0, indices)
        selected_logits = candidate_logits.index_select(0, indices)
        ret.append((selected_boxes, selected_logits))
    return ret


def eval_fn_dagger(split, model, loaders, annotations, args):
    print(f"Evaluation on {split} set")
    model.eval()
    loader = loaders[split]

    eval_mae = 0
    eval_rmse = 0

    val_mae = 0.0
    val_rmse = 0.0

    eval_tp = 0
    eval_fp = 0
    eval_fn = 0

    counter = 0
    total_num = 0

    progress = tqdm(loader, total=len(loader), desc=split, dynamic_ncols=True, file=sys.stdout)
    for images, captions, shapes, img_caps, density_maps in progress:
        anno_b = [annotations[img_cap] for img_cap_list in img_caps for img_cap in img_cap_list]
        img_caps = [img_cap for img_cap_list in img_caps for img_cap in img_cap_list]
        shapes = [shapes[i] for i, caption_list in enumerate(captions) for _ in caption_list]
        images = torch.stack(
            [images[i] for i, caption_list in enumerate(captions) for _ in caption_list], dim=0
        )
        captions = [caption for caption_list in captions for caption in caption_list]
        images = images.to(device)
        with torch.no_grad():
            outputs = model(images, captions=captions)

        pred_density_map = outputs["density"].squeeze(1)
        density_maps = density_maps.to(pred_density_map.device)
        total_num += density_maps.shape[0]

        targets = prepare_targets(anno_b, shapes)

        pred_num = torch.sum(pred_density_map, dim=[1, 2]) / args.scale
        gt_num_density = torch.sum(density_maps, dim=[1, 2])
        for i, _ in enumerate(targets):
            cnt_err = torch.abs(pred_num[i] - gt_num_density[i])
            val_mae += float(cnt_err.item())
            val_rmse += float((cnt_err**2).item())

        pred_num_round = [round(i.item()) for i in pred_num]
        results = threshold_dynamic_density_query(
            outputs,
            captions,
            model.tokenizer,
            pred_num_round,
            threshold1=args.threshold1,
            threshold2=args.threshold2,
            k_min=getattr(args, "support_k_min", 1),
            k_max=getattr(args, "support_k_max", 900),
        )

        for b in range(len(results)):
            boxes, logits = results[b]
            boxes = [box.tolist() for box in boxes]

            points = [[box[0], box[1]] for box in boxes]
            pred_cnt = len(points)
            gt_cnt = len(targets[b]["points"])
            cnt_err = abs(pred_cnt - gt_cnt)
            eval_mae += cnt_err
            eval_rmse += cnt_err**2

            TP, FP, FN, precision, recall, f1 = calc_loc_metric(boxes, targets[b]["points"])
            eval_tp += TP
            eval_fp += FP
            eval_fn += FN
            counter += 1

    eval_mae_regression = round(val_mae / total_num, 2)
    eval_rmse_regression = round(val_rmse / total_num, 2) ** 0.5
    eval_mae = eval_mae / counter
    eval_rmse = (eval_rmse / counter) ** 0.5
    eval_precision = eval_tp / (eval_tp + eval_fp) if eval_tp + eval_fp != 0 else 0.0
    eval_recall = eval_tp / (eval_tp + eval_fn) if eval_tp + eval_fn != 0 else 0.0
    eval_f1 = (
        2 * eval_precision * eval_recall / (eval_precision + eval_recall)
        if eval_precision + eval_recall != 0
        else 0.0
    )
    return (
        eval_mae,
        eval_rmse,
        eval_tp,
        eval_fp,
        eval_fn,
        eval_precision,
        eval_recall,
        eval_f1,
        eval_mae_regression,
        eval_rmse_regression,
    )


def threshold_dynamic_density_query_calibrated(
    outputs,
    captions,
    tokenizer,
    pred_num,
    calib_a=1.0,
    calib_b=0.0,
    threshold1=0.25,
    threshold2=0.35,
    k_min=1,
    k_max=900,
):
    calibrated_num = []
    for value in pred_num:
        calibrated_value = calib_a * float(value) + calib_b
        calibrated_num.append(int(round(calibrated_value)))
    return threshold_dynamic_density_query(
        outputs,
        captions,
        tokenizer,
        calibrated_num,
        threshold1=threshold1,
        threshold2=threshold2,
        k_min=k_min,
        k_max=k_max,
    )


def eval_fn_dagger_calibrated(split, model, loaders, annotations, args):
    print(f"Evaluation on {split} set")
    print(
        f"Using calibrated dagger: a={getattr(args, 'dagger_calib_a', 1.0)}, "
        f"b={getattr(args, 'dagger_calib_b', 0.0)}"
    )
    model.eval()
    loader = loaders[split]

    eval_mae = 0
    eval_rmse = 0

    val_mae = 0.0
    val_rmse = 0.0

    eval_tp = 0
    eval_fp = 0
    eval_fn = 0

    counter = 0
    total_num = 0

    progress = tqdm(loader, total=len(loader), desc=split, dynamic_ncols=True, file=sys.stdout)
    for images, captions, shapes, img_caps, density_maps in progress:
        anno_b = [annotations[img_cap] for img_cap_list in img_caps for img_cap in img_cap_list]
        img_caps = [img_cap for img_cap_list in img_caps for img_cap in img_cap_list]
        shapes = [shapes[i] for i, caption_list in enumerate(captions) for _ in caption_list]
        images = torch.stack(
            [images[i] for i, caption_list in enumerate(captions) for _ in caption_list], dim=0
        )
        captions = [caption for caption_list in captions for caption in caption_list]
        images = images.to(device)
        with torch.no_grad():
            outputs = model(images, captions=captions)

        pred_density_map = outputs["density"].squeeze(1)
        density_maps = density_maps.to(pred_density_map.device)
        total_num += density_maps.shape[0]

        targets = prepare_targets(anno_b, shapes)

        pred_num = torch.sum(pred_density_map, dim=[1, 2]) / args.scale
        gt_num_density = torch.sum(density_maps, dim=[1, 2])
        for i, _ in enumerate(targets):
            cnt_err = torch.abs(pred_num[i] - gt_num_density[i])
            val_mae += float(cnt_err.item())
            val_rmse += float((cnt_err**2).item())

        results = threshold_dynamic_density_query_calibrated(
            outputs,
            captions,
            model.tokenizer,
            pred_num.tolist(),
            calib_a=getattr(args, "dagger_calib_a", 1.0),
            calib_b=getattr(args, "dagger_calib_b", 0.0),
            threshold1=args.threshold1,
            threshold2=args.threshold2,
            k_min=getattr(args, "support_k_min", 1),
            k_max=getattr(args, "support_k_max", 900),
        )

        for b in range(len(results)):
            boxes, logits = results[b]
            boxes = [box.tolist() for box in boxes]

            points = [[box[0], box[1]] for box in boxes]
            pred_cnt = len(points)
            gt_cnt = len(targets[b]["points"])
            cnt_err = abs(pred_cnt - gt_cnt)
            eval_mae += cnt_err
            eval_rmse += cnt_err**2

            TP, FP, FN, precision, recall, f1 = calc_loc_metric(boxes, targets[b]["points"])
            eval_tp += TP
            eval_fp += FP
            eval_fn += FN
            counter += 1

    eval_mae_regression = round(val_mae / total_num, 2)
    eval_rmse_regression = round(val_rmse / total_num, 2) ** 0.5
    eval_mae = eval_mae / counter
    eval_rmse = (eval_rmse / counter) ** 0.5
    eval_precision = eval_tp / (eval_tp + eval_fp) if eval_tp + eval_fp != 0 else 0.0
    eval_recall = eval_tp / (eval_tp + eval_fn) if eval_tp + eval_fn != 0 else 0.0
    eval_f1 = (
        2 * eval_precision * eval_recall / (eval_precision + eval_recall)
        if eval_precision + eval_recall != 0
        else 0.0
    )
    return (
        eval_mae,
        eval_rmse,
        eval_tp,
        eval_fp,
        eval_fn,
        eval_precision,
        eval_recall,
        eval_f1,
        eval_mae_regression,
        eval_rmse_regression,
    )


def prepare_targets(annotations, shapes):
    # Match the point convention used to report the REC-8K metrics.
    return [
        {
            "points": torch.as_tensor(
                np.array(anno["points"] or [[0, 0]]) / np.array(shape)[::-1], dtype=torch.float32
            )
        }
        for anno, shape in zip(annotations, shapes)
    ]


def distance_threshold_func(boxes):  # list of [xc,yc,w,h]
    if len(boxes) == 0:
        return 0.0
    # find median index of boxes areas
    areas = [box[2] * box[3] for box in boxes]
    median_idx = np.argsort(areas)[len(areas) // 2]
    median_box = boxes[median_idx]
    w = median_box[2]
    h = median_box[3]

    threshold = np.sqrt(w**2 + h**2) / 2.0

    return threshold


def calc_loc_metric(pred_boxes, gt_points):  # list of [xc,yc,w,h], tensor of (nt,2)
    if len(pred_boxes) == 0:
        FN = len(gt_points)
        return 0, 0, FN, 0, 0, 0

    dist_threshold = distance_threshold_func(pred_boxes)
    pred_points = np.array([[box[0], box[1]] for box in pred_boxes])
    gt_points = gt_points.cpu().detach().numpy()

    # create a cost matrix
    cost_matrix = cdist(pred_points, gt_points, metric="euclidean")

    # use Hungarian algorithm to find optimal assignment
    pred_indices, gt_indices = linear_sum_assignment(cost_matrix)

    # determine TP, FP, FN
    TP = 0
    for pred_idx, gt_idx in zip(pred_indices, gt_indices):
        if cost_matrix[pred_idx, gt_idx] < dist_threshold:
            TP += 1

    FP = len(pred_points) - TP
    FN = len(gt_points) - TP

    Precision = TP / (TP + FP) if TP + FP != 0 else 0.0
    Recall = TP / (TP + FN) if TP + FN != 0 else 0.0
    F1 = 2 * (Precision * Recall) / (Precision + Recall) if Precision + Recall != 0 else 0.0

    return TP, FP, FN, Precision, Recall, F1
