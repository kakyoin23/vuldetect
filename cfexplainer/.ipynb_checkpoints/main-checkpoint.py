import os
import gc
import json
import random
import argparse
import warnings

import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, fbeta_score
import torch
import torch.nn.functional as F
from torch_geometric.nn import global_max_pool
from torch_geometric.loader import DataLoader
from torch_geometric.utils import *
import torch_scatter
from torch_scatter import scatter_softmax
from transformers import AdamW, get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from torch.cuda.amp import autocast, GradScaler  # AMP

from models.vul_detector import EnhancedDetector, model_diagnosis
from helpers import utils
from line_extract import get_dep_add_lines_bigvul
from graph_dataset import VulGraphDataset, collate
from models.gnnexplainer import XGNNExplainer, GATEnhancedGNNExplainer
from models.cfexplainer import CFExplainer
from models.pgexplainer import XPGExplainer, PGExplainer_edges
from models.subgraphx import SubgraphX
from models.gnn_lrp import GNN_LRP
from models.deeplift import DeepLIFT
from models.gradcam import GradCAM
import matplotlib.pyplot as plt
import os


warnings.filterwarnings("ignore", category=UserWarning)

def plot_training_curves(train_losses, valid_losses, train_accuracies, valid_accuracies, epochs, save_dir):
    """绘制训练和验证曲线"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 绘制损失曲线
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, valid_losses, 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 绘制准确率曲线
    ax2.plot(epochs, train_accuracies, 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, valid_accuracies, 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图像
    plot_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved to: {plot_path}")
    
    # 同时保存数据到文件
    data_path = os.path.join(save_dir, 'training_data.json')
    training_data = {
        'epochs': epochs,
        'train_losses': train_losses,
        'valid_losses': valid_losses,
        'train_accuracies': train_accuracies,
        'valid_accuracies': valid_accuracies
    }
    with open(data_path, 'w') as f:
        json.dump(training_data, f, indent=2)
    
    print(f"Training data saved to: {data_path}")

def set_seed(seed=42, deterministic=True):
    import os as _os, random as _random, numpy as _np, torch as _torch
    _random.seed(seed)
    _os.environ['PYTHONHASHSEED'] = str(seed)
    _np.random.seed(seed)
    _torch.manual_seed(seed)
    _torch.cuda.manual_seed(seed)

    if deterministic:
        try:
            _torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            _torch.use_deterministic_algorithms(True)
        _torch.backends.cudnn.benchmark = False
        _torch.backends.cudnn.deterministic = True
        _os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    else:
        try:
            _torch.use_deterministic_algorithms(False)
        except TypeError:
            pass
        _torch.backends.cudnn.benchmark = True

def calculate_metrics(y_true, y_pred):
    results = {
        'binary_precision': round(precision_score(y_true, y_pred, average='binary', zero_division=0), 4),
        'binary_recall': round(recall_score(y_true, y_pred, average='binary', zero_division=0), 4),
        'binary_f1': round(f1_score(y_true, y_pred, average='binary', zero_division=0), 4),
    }
    return results

def check_dataset_stats(dataloader, name):
    """检查数据集统计信息"""
    print(f"\n=== {name} Dataset Stats ===")
    all_labels = []
    for batch in dataloader:
        labels = torch_scatter.segment_csr(batch._VULN, batch.ptr).long()
        labels[labels != 0] = 1
        all_labels.extend(labels.cpu().numpy())
    
    all_labels = np.array(all_labels)
    print(f"Total samples: {len(all_labels)}")
    print(f"Positive samples: {np.sum(all_labels)} ({np.mean(all_labels)*100:.2f}%)")
    print(f"Negative samples: {len(all_labels) - np.sum(all_labels)}")
    return all_labels

def train(args, train_dataloader, valid_dataloader, test_dataloader, model):
    # 添加损失记录
    train_losses = []
    valid_losses = []
    train_accuracies = []
    valid_accuracies = []
    epochs_list = []

    # steps 仅在传入 -1 时按每 epoch 设置，避免覆盖命令行
    if args.max_steps <= 0:
        args.max_steps = int(args.num_train_epochs * len(train_dataloader))
    if args.save_steps == -1:
        args.save_steps = len(train_dataloader)
    if args.warmup_steps == -1:
        args.warmup_steps = int(args.max_steps * 0.1)
    if args.logging_steps == -1:
        args.logging_steps = len(train_dataloader)

    # Prepare optimizer and schedule (linear warmup and decay)
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    
    # 使用cosine学习率调度器
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps
    )

    checkpoint_last = os.path.join(args.model_checkpoint_dir, 'checkpoint-last')
    scheduler_last = os.path.join(checkpoint_last, 'scheduler.pt')
    optimizer_last = os.path.join(checkpoint_last, 'optimizer.pt')
    if os.path.exists(scheduler_last):
        scheduler.load_state_dict(torch.load(scheduler_last, map_location=args.device))
    if os.path.exists(optimizer_last):
        optimizer.load_state_dict(torch.load(optimizer_last, map_location=args.device))

    # === 统计训练集 0/1 分布，构建 class_weights ===
    pos, neg = 0, 0
    for bd in train_dataloader:
        y = torch_scatter.segment_csr(bd._VULN, bd.ptr).long()
        y[y != 0] = 1
        pos += int((y == 1).sum())
        neg += int((y == 0).sum())
    ratio = neg / max(pos, 1)
    gamma = getattr(args, "class_weight_gamma", 1.0)
    w0, w1 = 1.0, (ratio ** gamma)
    class_weights = torch.tensor([w0, w1], device=args.device, dtype=torch.float32)
    print(f"[info] CE class weights: {class_weights.tolist()} (gamma={gamma}, neg={neg}, pos={pos})")

    # AMP scaler
    scaler = GradScaler(enabled=(args.device.type == "cuda"))

    # 早停机制 - 基于验证损失
    best_valid_acc = 0.0
    patience = 6
    patience_counter = 0
    best_epoch = 0
    min_epochs = 6
    loss_patience = 4
    
    # Train!
    print("***** Running training *****")
    print("  Num examples = {}".format(len(train_dataloader)))
    print("  Num Epochs = {}".format(args.num_train_epochs))
    print("  Total optimization steps = {}".format(args.max_steps))
    print("  Gradient Accumulation steps = {}".format(args.gradient_accumulation_steps))
    print("  Early stopping patience: {}".format(patience))

    global_step = args.start_step
    tr_loss, avg_loss, tr_num, train_loss = 0.0, 0.0, 0, 0.0
    best_acc = 0.0

    model.zero_grad()
    for idx in range(args.start_epoch, int(args.num_train_epochs)):
        bar = tqdm(train_dataloader, total=len(train_dataloader))
        tr_num = 0
        train_loss = 0.0
        epoch_train_loss = 0.0
        epoch_train_samples = 0
        
        for step, batch_data in enumerate(bar):
            batch_data.to(args.device)
            x, edge_index, batch = batch_data.x, batch_data.edge_index.long(), batch_data.batch
            edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
            edge_index = coalesce(edge_index)

            # 获取边特征（如果存在）
            edge_attr = getattr(batch_data, 'edge_attr', None)
            if edge_attr is not None and args.use_edge_features:
                edge_attr = edge_attr.to(args.device)

            labels = torch_scatter.segment_csr(batch_data._VULN, batch_data.ptr).long()
            labels[labels != 0] = 1

            model.train()

            with autocast(enabled=False):
                # 传递边特征
                if edge_attr is not None and args.use_edge_features:
                    logits = model(x, edge_index, batch, edge_attr=edge_attr)
                else:
                    logits = model(x, edge_index, batch)

            # Compute CE (can be under AMP); logits stay FP32 for stability
            with autocast(enabled=(args.device.type == "cuda")):
                target = labels.long()
                loss = F.cross_entropy(
                    logits, target,
                    weight=class_weights,
                    label_smoothing=getattr(args, "label_smoothing", 0.0)
                )
                if args.gradient_accumulation_steps > 1:
                    loss = loss / args.gradient_accumulation_steps

            # Non-finite loss guard to prevent NaN from polluting running average
            if not torch.isfinite(loss):
                print(f"[warn] non-finite loss at epoch={idx} step={step}. lr={scheduler.get_last_lr()[0]:.3e}")
                with torch.no_grad():
                    bad = []
                    if not torch.isfinite(x).all(): bad.append("x")
                    if not torch.isfinite(logits).all(): bad.append("logits")
                    if len(bad):
                        print("[warn] non-finite tensors:", ",".join(bad))
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue

            scaler.scale(loss).backward()

            epoch_train_loss += loss.item() * len(labels)
            epoch_train_samples += len(labels)
            
            tr_loss += loss.item()
            tr_num += 1
            train_loss += loss.item()
            avg_loss = round(train_loss / tr_num, 5)
            bar.set_description("epoch {} loss {}".format(idx, avg_loss))

            # 只有在梯度累积步骤完成时才进行梯度裁剪和优化器更新
            if (step + 1) % args.gradient_accumulation_steps == 0:
                # 在梯度累积步骤完成后进行 unscale 和梯度裁剪
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                if args.logging_steps > 0 and global_step % args.logging_steps == 0:
                    pass

        bar.close()
            
        # 计算 epoch 平均训练损失
        avg_epoch_train_loss = epoch_train_loss / epoch_train_samples if epoch_train_samples > 0 else 0
        train_losses.append(avg_epoch_train_loss)
        
        # 计算验证损失
        valid_loss = calculate_validation_loss(args, valid_dataloader, model, class_weights)
        valid_losses.append(valid_loss)
        
        # 计算训练和验证准确率
        train_acc = evaluate(args, train_dataloader, model)['eval_acc']
        valid_acc = evaluate(args, valid_dataloader, model)['eval_acc']
        train_accuracies.append(train_acc)
        valid_accuracies.append(valid_acc)
        epochs_list.append(idx)
        
        print(f"Epoch {idx}: Train Loss = {avg_epoch_train_loss:.4f}, Valid Loss = {valid_loss:.4f}")
        print(f"Epoch {idx}: Train Acc = {train_acc:.4f}, Valid Acc = {valid_acc:.4f}")

        # 只在达到最小训练轮数后才开始检查早停
        if idx >= min_epochs:
            # 早停检查 - 基于验证准确率
            if valid_acc > best_valid_acc:
                best_valid_acc = valid_acc
                patience_counter = 0
                best_epoch = idx

                # 保存最佳模型
                checkpoint_prefix = 'checkpoint-best-acc'
                output_dir = os.path.join(args.model_checkpoint_dir, '{}'.format(checkpoint_prefix))
                if not os.path.exists(output_dir):
                    os.makedirs(output_dir)
                model_to_save = model.module if hasattr(model, 'module') else model
                output_path = os.path.join(output_dir, '{}'.format('model.bin'))
                torch.save(model_to_save.state_dict(), output_path)
                print(f"Saving best model (valid_acc={valid_acc:.4f}) to {output_path}")
            else:
                patience_counter += 1
                print(f"Validation accuracy did not improve. Patience: {patience_counter}/{patience}")

            # 早停检查
            if patience_counter >= patience:
                print(f"Early stopping at epoch {idx}. Best epoch was {best_epoch} with valid_acc={best_valid_acc:.4f}")
                break
        else:
            # 在最小训练轮数内，无条件保存模型（如果比之前好）
            if valid_acc > best_valid_acc:
                best_valid_acc = valid_acc
                best_epoch = idx
                checkpoint_prefix = 'checkpoint-best-acc'
                output_dir = os.path.join(args.model_checkpoint_dir, '{}'.format(checkpoint_prefix))
                if not os.path.exists(output_dir):
                    os.makedirs(output_dir)
                model_to_save = model.module if hasattr(model, 'module') else model
                output_path = os.path.join(output_dir, '{}'.format('model.bin'))
                torch.save(model_to_save.state_dict(), output_path)
                print(f"Saving current best model (valid_acc={valid_acc:.4f}) to {output_path}")

    # 训练结束后绘制曲线
    plot_training_curves(
        train_losses, valid_losses, 
        train_accuracies, valid_accuracies, 
        epochs_list, args.model_checkpoint_dir
    )
    
    return global_step, tr_loss / global_step if global_step > 0 else 0

def evaluate(args, eval_dataloader, model, threshold=None, return_details=False):
    print("***** Running evaluation *****")
    print("  Num batches = {}".format(len(eval_dataloader)))
    try:
        print("  Num graphs  = {}".format(len(eval_dataloader.dataset)))
    except Exception:
        pass
    print("  Batch size = {}".format(args.batch_size))

    model.eval()
    all_probs, all_labels, all_preds_list = [], [], []
    thr = args.decision_threshold if threshold is None else threshold
    temp = getattr(args, "temperature", 1.0)

    with torch.no_grad():
        for step, batch_data in enumerate(eval_dataloader):
            batch_data.to(args.device)
            x, edge_index, batch = batch_data.x, batch_data.edge_index.long(), batch_data.batch
            edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
            edge_index = coalesce(edge_index)
            
            # 获取边特征
            edge_attr = getattr(batch_data, 'edge_attr', None)
            if edge_attr is not None and args.use_edge_features:
                edge_attr = edge_attr.to(args.device)
            
            labels = torch_scatter.segment_csr(batch_data._VULN, batch_data.ptr).long()
            labels[labels != 0] = 1

            # 传递边特征
            if edge_attr is not None and args.use_edge_features:
                logits = model(x, edge_index, batch, edge_attr=edge_attr)
            else:
                logits = model(x, edge_index, batch)
            probs_pos = F.softmax(logits, dim=-1)[:, args.positive_class_id]
            preds = (probs_pos >= thr).long()

            all_probs.append(probs_pos.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_preds_list.append(preds.cpu().numpy())

    all_probs = np.concatenate(all_probs, 0)
    all_labels = np.concatenate(all_labels, 0)
    all_preds = np.concatenate(all_preds_list, 0)

    eval_acc = float(np.mean(all_labels == all_preds))
    p = precision_score(all_labels, all_preds, zero_division=0)
    r = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    result = {
        "eval_acc": round(eval_acc, 4),
        "binary_precision": round(p, 4),
        "binary_recall": round(r, 4),
        "binary_f1": round(f1, 4),
        "threshold": round(thr, 4),
    }

    if return_details:
        result["labels"] = all_labels
        result["preds"] = all_preds
        result["probs"] = all_probs

    return result

def tune_decision_threshold(args, valid_dataloader, model, start=0.20, end=0.80, steps=31):
    # 在线性网格上扫阈值，选 F-beta 最优
    grid = np.linspace(start, end, steps)
    best_thr, best_score, best_pack = args.decision_threshold, -1.0, None
    beta = getattr(args, "auto_threshold_beta", 1.0)
    print(f"[tune] searching threshold (F-beta, beta={beta}) in [{start:.2f}, {end:.2f}] ...")
    for t in grid:
        res = evaluate(args, valid_dataloader, model, threshold=float(t), return_details=True)
        score = fbeta_score(res["labels"], res["preds"], beta=beta, zero_division=0)
        if score > best_score:
            best_thr, best_score, best_pack = float(t), score, res
    print(f"[tune] best thr={best_thr:.3f}  (F{beta}={best_score:.4f}, "
          f"P={best_pack['binary_precision']:.4f}, R={best_pack['binary_recall']:.4f}, "
          f"ACC={best_pack['eval_acc']:.4f})")
    return best_thr

def calculate_validation_loss(args, valid_dataloader, model, class_weights):
    """计算验证集损失"""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for batch_data in valid_dataloader:
            batch_data.to(args.device)
            x, edge_index, batch = batch_data.x, batch_data.edge_index.long(), batch_data.batch
            edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
            edge_index = coalesce(edge_index)
            
            # 获取边特征
            edge_attr = getattr(batch_data, 'edge_attr', None)
            if edge_attr is not None and args.use_edge_features:
                edge_attr = edge_attr.to(args.device)
            
            labels = torch_scatter.segment_csr(batch_data._VULN, batch_data.ptr).long()
            labels[labels != 0] = 1
            
            # 前向传播
            if edge_attr is not None and args.use_edge_features:
                logits = model(x, edge_index, batch, edge_attr=edge_attr)
            else:
                logits = model(x, edge_index, batch)
            
            # 计算损失
            target = labels.long()
            loss = F.cross_entropy(
                logits, target,
                weight=class_weights,
                label_smoothing=getattr(args, "label_smoothing", 0.0)
            )
            
            total_loss += loss.item() * len(labels)
            total_samples += len(labels)
    
    return total_loss / total_samples

def calibrate_temperature(args, valid_dataloader, model, T_grid=np.linspace(0.5, 3.0, 26)):
    # 在验证集上用温度缩放最小化 NLL
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for bd in valid_dataloader:
            bd.to(args.device)
            x, edge_index, batch = bd.x, bd.edge_index.long(), bd.batch
            edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
            edge_index = coalesce(edge_index)
            labels = torch_scatter.segment_csr(bd._VULN, bd.ptr).long()
            labels[labels != 0] = 1
            logits = model(x, edge_index, batch)
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())
    logits = torch.cat(all_logits, 0)
    labels = torch.cat(all_labels, 0)

    best_T, best_nll = 1.0, float("inf")
    for T in T_grid:
        nll = F.cross_entropy(logits / T, labels, reduction="mean").item()
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    print(f"[calib] best temperature T={best_T:.3f} (val NLL={best_nll:.4f})")
    return best_T

def gen_exp_lines(edge_index, edge_weight, index, num_nodes, lines):
    temp = torch.zeros_like(edge_weight).to(edge_index.device)
    temp[index] = edge_weight[index]

    adj_mask = torch.sparse_coo_tensor(edge_index, temp, [num_nodes, num_nodes])
    adj_mask_binary = to_dense_adj(edge_index[:, temp != 0], max_num_nodes=num_nodes).squeeze(0)

    out_degree = torch.sum(adj_mask_binary, dim=1)
    out_degree[out_degree == 0] = 1e-8
    in_degree = torch.sum(adj_mask_binary, dim=0)
    in_degree[in_degree == 0] = 1e-8

    line_importance_init = torch.ones(num_nodes).unsqueeze(-1).to(edge_index.device)
    line_importance_out = torch.spmm(adj_mask, line_importance_init) / out_degree.unsqueeze(-1)
    line_importance_in = torch.spmm(adj_mask.T, line_importance_init) / in_degree.unsqueeze(-1)
    line_importance = line_importance_out + line_importance_in

    ret = sorted(
        list(
            zip(
                line_importance.squeeze(-1).cpu().numpy(),
                lines,
            )
        ),
        reverse=True,
    )

    filtered_ret = []
    for i in ret:
        if i[0] > 0:
            filtered_ret.append(int(i[1]))

    return filtered_ret

def eval_exp(exp_saved_path, model, correct_lines, args):
    """
    评估解释质量（按行号对齐的解释）
    恢复初始的行为：只根据 `Top-K` 边，避免按行聚合
    """
    graph_exp_list = torch.load(exp_saved_path, map_location=args.device)
    print("Number of explanations:", len(graph_exp_list))

    accuracy_cnt = 0
    precisions, recalls, F1s, pn = [], [], [], []

    for graph in graph_exp_list:
        graph.to(args.device)
        x, edge_index = graph.x, graph.edge_index.long()
        edge_weight = graph.edge_weight
        pred, batch = graph.pred, graph.batch

        # 取该样本的行级真值（被移除/脆弱的行）
        sampleid = graph._SAMPLE.max().int().item()
        exp_label_lines = list(correct_lines[int(sampleid)]["removed"])

        # ---------- 选择重要边：阈值优先，空则回退Top-K ----------
        th = getattr(args, "exp_edge_thresh", -1.0)
        if th >= 0:
            mask = edge_weight >= th
            if int(mask.sum()) > 0:
                index = torch.where(mask)[0]
            else:
                k = min(args.KM, edge_weight.numel())
                _, index = torch.topk(edge_weight, k=k)
        else:
            if len(edge_weight) > args.KM:
                _, index = torch.topk(edge_weight, k=args.KM)
            else:
                index = torch.arange(edge_weight.shape[0])

        # ---------- 按边选 Top-K，恢复为原先的逻辑，去除按行聚合 ----------
        lines = graph._LINE.cpu().numpy()
        exp_lines = gen_exp_lines(edge_index, edge_weight, index, x.shape[0], lines)

        # ---------- 指标：至少命中一行记为样本级 Accuracy 命中 ----------
        if any((l in exp_label_lines) for l in exp_lines):
            accuracy_cnt += 1

        # 样本级 Precision / Recall / F1（按行）
        hit = sum(1 for l in exp_lines if l in exp_label_lines)
        if hit > 0 and len(exp_lines) > 0 and len(exp_label_lines) > 0:
            precision = hit / len(exp_lines)
            recall = hit / len(exp_label_lines)
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        else:
            precision, recall, f1 = 0.0, 0.0, 0.0

        precisions.append(precision)
        recalls.append(recall)
        F1s.append(f1)

        # ---------- PN（Probability of Necessity） ----------
        # 只保留重要边（fac），或移除重要边（cf），观察预测是否翻转
        temp = torch.ones_like(edge_weight)
        temp[index] = 0
        cf_index = (temp != 0)

        # fac 子图
        fac_edge_index = edge_index[:, index]
        fac_edge_index, _ = add_self_loops(fac_edge_index, num_nodes=x.shape[0])
        fac_logits = model(x, fac_edge_index, batch)
        fac_pred = F.one_hot(torch.argmax(fac_logits, dim=-1), 2)[0][args.positive_class_id]

        # cf 子图
        cf_edge_index = edge_index[:, cf_index]
        cf_edge_index, _ = add_self_loops(cf_edge_index, num_nodes=x.shape[0])
        cf_logits = model(x, cf_edge_index, batch)
        cf_pred = F.one_hot(torch.argmax(cf_logits, dim=-1), 2)[0][args.positive_class_id]

        pn.append(int(cf_pred != pred))

        # ---------- 可选保存 case ----------
        if getattr(args, "case_sample_ids", None) and str(sampleid) in args.case_sample_ids:
            case_saving_dir = str(utils.cache_dir() / "cases")
            os.makedirs(case_saving_dir, exist_ok=True)
            case_path = f"{case_saving_dir}/{args.gnn_model}_{args.ipt_method}_{sampleid}.pt"
            torch.save(graph, case_path)
            print(f"Saving {sampleid} in {case_path}!")

    # ---------- 汇总/打印 ----------
    N = max(1, len(graph_exp_list))
    accuracy = round(accuracy_cnt / N, 4)
    print("Accuracy:", accuracy)
    precision = round(float(np.mean(precisions)) if len(precisions) else 0.0, 4)
    print("Precision:", precision)
    recall = round(float(np.mean(recalls)) if len(recalls) else 0.0, 4)
    print("Recall:", recall)
    f1 = round(float(np.mean(F1s)) if len(F1s) else 0.0, 4)
    print("F1:", f1)
    PN = round(float(sum(pn)) / len(pn) if len(pn) else 0.0, 4)
    print("Probability of Necessity:", PN)

    # ---------- 稳健保存结果 ----------
    def _load_or_init_result(path: str, model_name: str):
        """返回包含当前模型的 result 字典，并确保每个指标数组长度为 10（对应 KM: 2..20 步长2）。"""
        metrics = [r"Accuracy", r"Precision", r"Recall", r"$F_1$", r"PN"]
        result = {}
        if os.path.isfile(path):
            try:
                result = json.load(open(path, "r"))
            except Exception as e:
                print(f"[warn] Failed to load {path}: {e}. Reinitializing.")
                result = {}

        if model_name not in result:
            result[model_name] = {m: [0.0] * 10 for m in metrics}
        else:
            for m in metrics:
                arr = result[model_name].get(m, [0.0] * 10)
                if len(arr) < 10:
                    arr = (arr + [0.0] * 10)[:10]
                result[model_name][m] = arr
        return result

    KM_index_map = {2: 0, 4: 1, 6: 2, 8: 3, 10: 4, 12: 5, 14: 6, 16: 7, 18: 8, 20: 9}
    if args.KM not in KM_index_map:
        raise ValueError(f"Unsupported KM={args.KM}. Supported: {list(KM_index_map.keys())}")
    idx = KM_index_map[args.KM]

    if getattr(args, "hyper_para", False):
        para_dir = str(utils.cache_dir() / "parameter_analysis")
        os.makedirs(para_dir, exist_ok=True)
        if args.ipt_method == "cfexplainer":
            para_path = os.path.join(
                para_dir,
                f"{args.ipt_method}{'_L1' if args.cfexp_L1 else ''}_{args.cfexp_alpha}.res"
            )
        else:
            para_path = os.path.join(para_dir, f"{args.ipt_method}.res")

        result = _load_or_init_result(para_path, args.gnn_model)
        result[args.gnn_model][r"Accuracy"][idx] = accuracy
        result[args.gnn_model][r"Precision"][idx] = precision
        result[args.gnn_model][r"Recall"][idx] = recall
        result[args.gnn_model][r"$F_1$"][idx] = f1
        result[args.gnn_model][r"PN"][idx] = PN
        json.dump(result, open(para_path, "w"))
    else:
        res_dir = str(utils.cache_dir() / "results")
        os.makedirs(res_dir, exist_ok=True)
        res_path = os.path.join(res_dir, f"{args.ipt_method}.res")

        result = _load_or_init_result(res_path, args.gnn_model)
        result[args.gnn_model][r"Accuracy"][idx] = accuracy
        result[args.gnn_model][r"Precision"][idx] = precision
        result[args.gnn_model][r"Recall"][idx] = recall
        result[args.gnn_model][r"$F_1$"][idx] = f1
        result[args.gnn_model][r"PN"][idx] = PN
        json.dump(result, open(res_path, "w"))

def gnnexplainer_run(args, model, test_dataset, correct_lines):
    graph_exp_list = []
    visited_sampleids = set()
    
    print(f"Starting GNNExplainer on {len(test_dataset)} test samples")
    
    # 使用GAT优化的GNNExplainer
    if args.gnn_model == "GAT":
        explainer = GATEnhancedGNNExplainer(
            model=model, 
            explain_graph=True, 
            epochs=args.gnnexplainer_epochs, 
            lr=args.gnnexplainer_lr,
            coff_edge_size=0.0005,
            coff_edge_ent=0.0005,
            attention_consistency_weight=0.1,
            use_attention_guidance=True,
            early_stopping_patience=50
        )
        print("Using GAT-optimized GNNExplainer")
    else:
        explainer = XGNNExplainer(
            model=model, 
            explain_graph=True, 
            epochs=args.gnnexplainer_epochs, 
            lr=args.gnnexplainer_lr,
            coff_edge_size=0.001,
            coff_edge_ent=0.001
        )
    
    explainer.device = args.device
    processed_count = 0

    for graph in test_dataset:
        graph.to(args.device)
        x, edge_index, batch = graph.x, graph.edge_index.long(), graph.batch
        edge_index, _ = remove_self_loops(edge_index)
        edge_index = coalesce(edge_index)
        if edge_index.shape[1] == 0:
            print(f"Skipping graph with no edges")
            continue
            
        label = global_max_pool(graph._VULN, batch).long()[0]
        sampleid = graph._SAMPLE.max().int().item()
        
        if sampleid not in correct_lines:
            print(f"Skipping sample {sampleid}: not in correct_lines")
            continue
            
        if sampleid in visited_sampleids:
            print(f"Skipping sample {sampleid}: already visited")
            continue
            
        _ = graph._LINE.cpu().numpy()
        prob = model(x, add_self_loops(edge_index, num_nodes=x.shape[0])[0], batch)
        exp_prob_label = F.one_hot(torch.argmax(prob, dim=-1), 2)
        
        if label != args.positive_class_id or prob[0][args.positive_class_id] < prob[0][1 - args.positive_class_id]:
            print(f"Skipping sample {sampleid}: prediction doesn't match label")
            continue
            
        print(f"解释样本: {sampleid}")

        try:
            edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
            
            # 修复 GNNExplainer 调用
            if hasattr(explainer, 'forward'):
                import inspect
                sig = inspect.signature(explainer.forward)
                params = list(sig.parameters.keys())
                print(f"GNNExplainer forward parameters: {params}")
                
                if len(params) >= 3:  # 检查参数数量
                    edge_masks = explainer(x, edge_index)
                else:
                    edge_masks = explainer(x, edge_index)
            else:
                edge_masks = explainer(x, edge_index)
            
            # 处理返回值
            if isinstance(edge_masks, tuple):
                edge_mask = edge_masks[0]
                if len(edge_masks) > 1:
                    self_loop_edge_index = edge_masks[-1] if hasattr(edge_masks[-1], 'shape') and len(edge_masks[-1].shape) == 2 else edge_index
                else:
                    self_loop_edge_index = edge_index
            else:
                edge_mask = edge_masks
                self_loop_edge_index = edge_index
            
            edge_weight = edge_mask[torch.argmax(exp_prob_label, dim=-1)]
            edge_index, edge_weight = remove_self_loops(
                self_loop_edge_index.detach().cpu(), 
                edge_weight.detach().cpu()
            )
            graph.edge_index = edge_index
            graph.__setitem__("edge_weight", torch.Tensor(edge_weight))
            graph.__setitem__("pred", exp_prob_label[0][args.positive_class_id])
            graph_exp_list.append(graph.detach().clone().cpu())
            visited_sampleids.add(sampleid)
            processed_count += 1
            print(f"Successfully processed sample {sampleid} ({processed_count} total)")
            
        except Exception as e:
            print(f"Error processing sample {sampleid}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"GNNExplainer completed: processed {processed_count} samples")
    return graph_exp_list

def cfexplainer_run(args, model, test_dataset, correct_lines):
    graph_exp_list = []
    visited_sampleids = set()
    
    print("确保模型参数已初始化...")
    model.eval()
    
    # 尝试用虚拟数据初始化模型
    try:
        with torch.no_grad():
            sample_graph = next(iter(test_dataset))
            sample_graph.to(args.device)
            x, edge_index, batch = sample_graph.x, sample_graph.edge_index.long(), sample_graph.batch
            edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
            _ = model(x, edge_index, batch)
        print("模型初始化成功")
    except Exception as e:
        print(f"模型初始化失败: {e}")
        with torch.no_grad():
            dummy_x = torch.randn(10, args.gnn_feature_dim_size).to(args.device)
            dummy_edge_index = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 
                                           [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]], dtype=torch.long).to(args.device)
            dummy_batch = torch.zeros(10, dtype=torch.long).to(args.device)
            _ = model(dummy_x, dummy_edge_index, dummy_batch)
        print("使用虚拟数据完成模型初始化")

    explainer = CFExplainer(
        model=model, explain_graph=True,
        epochs=args.cfexp_epochs, lr=args.cfexp_lr,
        alpha=args.cfexp_alpha, L1_dist=args.cfexp_L1
    )

    explainer.device = args.device
    processed_count = 0

    for graph in test_dataset:
        graph.to(args.device)
        x, edge_index, batch = graph.x, graph.edge_index.long(), graph.batch
        edge_index, _ = remove_self_loops(edge_index)
        edge_index = coalesce(edge_index)
        if edge_index.shape[1] == 0:
            continue
        label = global_max_pool(graph._VULN, batch).long()[0]
        sampleid = graph._SAMPLE.max().int().item()
        if sampleid not in correct_lines:
            continue
        if sampleid in visited_sampleids:
            continue
        _ = graph._LINE.cpu().numpy()
        prob = model(x, add_self_loops(edge_index, num_nodes=x.shape[0])[0], batch)
        exp_prob_label = F.one_hot(torch.argmax(prob, dim=-1), 2)
        if label != args.positive_class_id or prob[0][args.positive_class_id] < prob[0][1 - args.positive_class_id]:
            continue
        print(f"解释样本: {sampleid}")

        try:
            edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
            
            # 修复：根据 CFExplainer 的实际接口调整调用方式
            # 原来的调用方式：edge_masks, hard_edge_masks, related_preds, self_loop_edge_index = explainer(x, edge_index, False, None, num_classes=args.num_classes)
            # 新的调用方式：
            if hasattr(explainer, 'forward'):
                # 检查 forward 方法的参数
                import inspect
                sig = inspect.signature(explainer.forward)
                params = list(sig.parameters.keys())
                print(f"CFExplainer forward parameters: {params}")
                
                if len(params) == 3:  # 通常是 (self, x, edge_index)
                    edge_masks = explainer(x, edge_index)
                    # 根据实际情况调整返回值的处理
                    if isinstance(edge_masks, tuple):
                        edge_mask = edge_masks[0]  # 取第一个返回值作为 edge_mask
                    else:
                        edge_mask = edge_masks
                else:
                    # 尝试其他可能的调用方式
                    edge_mask = explainer(x, edge_index)
            else:
                # 备用方案
                edge_mask = explainer(x, edge_index)
            
            # 调整 edge_weight 的计算
            edge_weight = 1 - edge_mask[torch.argmax(exp_prob_label, dim=-1)]
            edge_index, edge_weight = remove_self_loops(edge_index.detach().cpu(), edge_weight.detach().cpu())
            graph.edge_index = edge_index

            graph.__setitem__("edge_weight", torch.Tensor(edge_weight))
            graph.__setitem__("pred", exp_prob_label[0][args.positive_class_id])
            graph_exp_list.append(graph.detach().clone().cpu())
            visited_sampleids.add(sampleid)
            processed_count += 1
            print(f"成功处理样本 {sampleid} ({processed_count} 个已处理)")
            
        except Exception as e:
            print(f"处理样本 {sampleid} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"CFExplainer 完成: 处理了 {processed_count} 个样本")
    return graph_exp_list

def pgexplainer_run(args, model, eval_model, train_dataset, test_dataset, correct_lines):
    graph_exp_list = []
    visited_sampleids = set()
    input_dim = args.gnn_hidden_size * 2

    pgexplainer = XPGExplainer(model=model, in_channels=input_dim, device=args.device, explain_graph=True, epochs=100, lr=0.005,
                               coff_size=0.01, coff_ent=5e-4, sample_bias=0.0, t0=5.0, t1=1.0)
    pgexplainer_saving_path = str(utils.cache_dir() / f"explainer_cache" / f"{args.gnn_model}/pgexplainer.bin")
    if os.path.isfile(pgexplainer_saving_path) and not args.ipt_update:
        print("Load saved PGExplainer model...")
        pgexplainer.load_state_dict(torch.load(pgexplainer_saving_path, map_location=args.device))
    else:
        pgexplainer.train_explanation_network(train_dataset)
        torch.save(pgexplainer.state_dict(), pgexplainer_saving_path)
        pgexplainer.load_state_dict(torch.load(pgexplainer_saving_path, map_location=args.device))

    pgexplainer_edges = PGExplainer_edges(pgexplainer=pgexplainer, model=eval_model)
    pgexplainer_edges.device = pgexplainer.device

    for graph in test_dataset:
        graph.to(args.device)
        x, edge_index, batch = graph.x, graph.edge_index.long(), graph.batch
        edge_index, _ = remove_self_loops(edge_index)
        edge_index = coalesce(edge_index)
        if edge_index.shape[1] == 0:
            continue
        label = global_max_pool(graph._VULN, batch).long()[0]
        sampleid = graph._SAMPLE.max().int().item()
        if sampleid not in correct_lines:
            continue
        if sampleid in visited_sampleids:
            continue
        _ = graph._LINE.cpu().numpy()
        prob = model(x, add_self_loops(edge_index, num_nodes=x.shape[0])[0], batch)
        exp_prob_label = F.one_hot(torch.argmax(prob, dim=-1), 2)
        if label != args.positive_class_id or prob[0][args.positive_class_id] < prob[0][1 - args.positive_class_id]:
            continue
        print(sampleid)

        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
        edge_masks, hard_edge_masks, related_preds, self_loop_edge_index = pgexplainer_edges(x, edge_index, num_classes=args.num_classes, sparsity=0.5)
        edge_weight = edge_masks[torch.argmax(exp_prob_label, dim=-1)]
        edge_index, edge_weight = remove_self_loops(self_loop_edge_index.detach().cpu(), edge_weight.detach().cpu())
        graph.edge_index = edge_index

        graph.__setitem__("edge_weight", torch.Tensor(edge_weight))
        graph.__setitem__("pred", exp_prob_label[0][args.positive_class_id])
        graph_exp_list.append(graph.detach().clone().cpu())
        visited_sampleids.add(sampleid)

    return graph_exp_list

def subgraphx_run(args, model, test_dataset, correct_lines):
    graph_exp_list = []
    visited_sampleids = set()

    explanation_saving_dir = str(utils.cache_dir() / f"explainer_cache" / f"{args.gnn_model}/subgraphx")
    if not os.path.exists(explanation_saving_dir):
        os.makedirs(explanation_saving_dir)
    subgraphx = SubgraphX(model, args.num_classes, args.device, explain_graph=True,
                          verbose=False, c_puct=10.0, rollout=5, high2low=False, min_atoms=5, expand_atoms=14,
                          reward_method='gnn_score', subgraph_building_method='zero_filling',
                          save_dir=explanation_saving_dir)

    for graph in test_dataset:
        graph.to(args.device)
        x, edge_index, batch = graph.x, graph.edge_index.long(), graph.batch
        edge_index, _ = remove_self_loops(edge_index)
        edge_index = coalesce(edge_index)
        if edge_index.shape[1] == 0:
            continue
        label = global_max_pool(graph._VULN, batch).long()[0]
        sampleid = graph._SAMPLE.max().int().item()
        if sampleid not in correct_lines:
            continue
        if sampleid in visited_sampleids:
            continue
        _ = graph._LINE.cpu().numpy()
        prob = model(x, add_self_loops(edge_index, num_nodes=x.shape[0])[0], batch)
        exp_prob_label = F.one_hot(torch.argmax(prob, dim=-1), 2)
        if label != args.positive_class_id or prob[0][args.positive_class_id] < prob[0][1 - args.positive_class_id]:
            continue
        print(sampleid)

        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
        saved_MCTSInfo_list = None
        prediction = prob.argmax(-1).item()
        if os.path.isfile(os.path.join(explanation_saving_dir, f'example_{sampleid}.pt')):
            saved_MCTSInfo_list = torch.load(os.path.join(explanation_saving_dir, f'example_{sampleid}.pt'), map_location=args.device)
            print(f"load example {sampleid}.")
        explain_result = subgraphx.explain(x, edge_index, label=prediction, node_idx=0, saved_MCTSInfo_list=saved_MCTSInfo_list)
        torch.save(explain_result, os.path.join(explanation_saving_dir, f'example_{sampleid}.pt'))
        node_weight = torch.zeros(x.shape[0])
        for item in explain_result:
            node_weight[item['coalition']] += item['P']
        node_weight = node_weight / len(explain_result)
        edge_index, _ = remove_self_loops(edge_index.detach().cpu())
        edge_weight = node_weight[edge_index[0]] + node_weight[edge_index[1]]
        graph.edge_index = edge_index

        graph.__setitem__("edge_weight", torch.Tensor(edge_weight))
        graph.__setitem__("pred", exp_prob_label[0][args.positive_class_id])
        graph_exp_list.append(graph.detach().clone().cpu())
        visited_sampleids.add(sampleid)

    return graph_exp_list

def gnn_lrp_run(args, model, test_dataset, correct_lines):
    graph_exp_list = []
    visited_sampleids = set()

    explanation_saving_dir = str(utils.cache_dir() / f"explainer_cache" / f"{args.gnn_model}/gnn_lrp")
    if not os.path.exists(explanation_saving_dir):
        os.makedirs(explanation_saving_dir)
    gnnlrp_explainer = GNN_LRP(model, explain_graph=True)

    for graph in test_dataset:
        graph.to(args.device)
        x, edge_index, batch = graph.x, graph.edge_index.long(), graph.batch
        edge_index, _ = remove_self_loops(edge_index)
        edge_index = coalesce(edge_index)
        if edge_index.shape[1] == 0:
            continue
        label = global_max_pool(graph._VULN, batch).long()[0]
        sampleid = graph._SAMPLE.max().int().item()
        if sampleid not in correct_lines:
            continue
        if sampleid in visited_sampleids:
            continue
        _ = graph._LINE.cpu().numpy()
        prob = model(x, add_self_loops(edge_index, num_nodes=x.shape[0])[0], batch)
        exp_prob_label = F.one_hot(torch.argmax(prob, dim=-1), 2)
        if label != args.positive_class_id or prob[0][args.positive_class_id] < prob[0][1 - args.positive_class_id]:
            continue
        print(sampleid)

        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])

        if os.path.isfile(os.path.join(explanation_saving_dir, f'example_{sampleid}.pt')):
            edge_masks, self_loop_edge_index = torch.load(os.path.join(explanation_saving_dir, f'example_{sampleid}.pt'), map_location=args.device)
            print(f"load example {sampleid}.")
        else:
            walks, edge_masks, related_preds, self_loop_edge_index = gnnlrp_explainer(x, edge_index, sparsity=0.5, num_classes=args.num_classes)
            torch.save((edge_masks, self_loop_edge_index), os.path.join(explanation_saving_dir, f'example_{sampleid}.pt'))

        edge_weight = edge_masks[torch.argmax(exp_prob_label, dim=-1)].sigmoid()
        edge_index, edge_weight = remove_self_loops(self_loop_edge_index.detach().cpu(), edge_weight.detach().cpu())
        graph.edge_index = edge_index

        graph.__setitem__("edge_weight", torch.Tensor(edge_weight))
        graph.__setitem__("pred", exp_prob_label[0][args.positive_class_id])
        graph_exp_list.append(graph.detach().clone().cpu())
        visited_sampleids.add(sampleid)

        del graph
        gc.collect()

    return graph_exp_list

def deeplift_run(args, model, test_dataset, correct_lines):
    graph_exp_list = []
    visited_sampleids = set()
    deep_lift = DeepLIFT(model, explain_graph=True)

    for graph in test_dataset:
        graph.to(args.device)
        x, edge_index, batch = graph.x, graph.edge_index.long(), graph.batch
        edge_index, _ = remove_self_loops(edge_index)
        edge_index = coalesce(edge_index)
        if edge_index.shape[1] == 0:
            continue
        label = global_max_pool(graph._VULN, batch).long()[0]
        sampleid = graph._SAMPLE.max().int().item()
        if sampleid not in correct_lines:
            continue
        if sampleid in visited_sampleids:
            continue
        _ = graph._LINE.cpu().numpy()
        prob = model(x, add_self_loops(edge_index, num_nodes=x.shape[0])[0], batch)
        exp_prob_label = F.one_hot(torch.argmax(prob, dim=-1), 2)
        if label != args.positive_class_id or prob[0][args.positive_class_id] < prob[0][1 - args.positive_class_id]:
            continue
        print(sampleid)

        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
        edge_masks, hard_edge_masks, related_preds, self_loop_edge_index = deep_lift(x, edge_index, sparsity=0.5, num_classes=args.num_classes)
        edge_weight = edge_masks[torch.argmax(exp_prob_label, dim=-1)].sigmoid()
        edge_index, edge_weight = remove_self_loops(self_loop_edge_index.detach().cpu(), edge_weight.detach().cpu())
        graph.edge_index = edge_index

        graph.__setitem__("edge_weight", torch.Tensor(edge_weight))
        graph.__setitem__("pred", exp_prob_label[0][args.positive_class_id])
        graph_exp_list.append(graph.detach().clone().cpu())
        visited_sampleids.add(sampleid)

    return graph_exp_list

def gradcam_run(args, model, test_dataset, correct_lines):
    graph_exp_list = []
    visited_sampleids = set()
    gc_explainer = GradCAM(model, explain_graph=True)

    for graph in test_dataset:
        graph.to(args.device)
        x, edge_index, batch = graph.x, graph.edge_index.long(), graph.batch
        edge_index, _ = remove_self_loops(edge_index)
        edge_index = coalesce(edge_index)
        if edge_index.shape[1] == 0:
            continue
        label = global_max_pool(graph._VULN, batch).long()[0]
        sampleid = graph._SAMPLE.max().int().item()
        if sampleid not in correct_lines:
            continue
        if sampleid in visited_sampleids:
            continue
        _ = graph._LINE.cpu().numpy()
        prob = model(x, add_self_loops(edge_index, num_nodes=x.shape[0])[0], batch)
        exp_prob_label = F.one_hot(torch.argmax(prob, dim=-1), 2)
        if label != args.positive_class_id or prob[0][args.positive_class_id] < prob[0][1 - args.positive_class_id]:
            continue
        print(sampleid)

        edge_index, _ = add_remaining_self_loops(edge_index, num_nodes=x.shape[0])
        edge_masks, hard_edge_masks, related_preds, self_loop_edge_index = gc_explainer(x, edge_index, sparsity=0.5, num_classes=args.num_classes)
        edge_weight = edge_masks[torch.argmax(exp_prob_label, dim=-1)]
        edge_index, edge_weight = remove_self_loops(self_loop_edge_index.detach().cpu(), edge_weight.detach().cpu())
        graph.edge_index = edge_index

        graph.__setitem__("edge_weight", torch.Tensor(edge_weight))
        graph.__setitem__("pred", exp_prob_label[0][args.positive_class_id])
        graph_exp_list.append(graph.detach().clone().cpu())
        visited_sampleids.add(sampleid)

    return graph_exp_list

def main():
    parser = argparse.ArgumentParser()
    
    # 注意力机制参数
    parser.add_argument("--num_heads", default=4, type=int,
                       help="Number of attention heads for GAT")
    parser.add_argument("--gatv2_heads", default=4, type=int,
                       help="Number of attention heads for GATv2")
    parser.add_argument("--gatv2_concatenate", action='store_true', default=True,
                       help="Whether to concatenate heads in GATv2 (default True)")

    # 边特征参数  
    parser.add_argument("--use_edge_features", action='store_true',
                       help="Whether to use edge features")

    # 层次化池化参数
    parser.add_argument("--use_hierarchical_pooling", action='store_true',
                       help="Whether to use hierarchical pooling")
    parser.add_argument("--pool_ratio", default=0.8, type=float,
                       help="Pooling ratio for hierarchical pooling")
    parser.add_argument("--hierarchical_pool_type", default="topk", type=str, 
                       choices=["topk", "sag"],
                       help="Type of hierarchical pooling")

    # GNN模型选择
    parser.add_argument("--gnn_model", default="GCNConv", type=str,
                       choices=["GCNConv", "GatedGraphConv", "GINConv", "GraphConv", "GAT", "GATv2"],
                       help="GNN core.")
    
    # 新增参数
    parser.add_argument("--virtual_node", action="store_true", help="Whether to use virtual node")
    parser.add_argument("--use_jk", action="store_true", help="Whether to use Jumping Knowledge (JK)")
    parser.add_argument("--jk_mode", type=str, default="mean", choices=["mean", "max", "concat"], help="Mode of Jumping Knowledge (JK)")
    parser.add_argument("--use_focal", action="store_true", help="Whether to use Focal Loss")
    parser.add_argument("--focal_gamma", type=float, default=2.0, help="Gamma parameter for Focal Loss")
    parser.add_argument("--dropedge_p", type=float, default=0.0, help="DropEdge probability (for training)")
    parser.add_argument("--use_graphnorm", action="store_true", help="Whether to use GraphNorm")
    parser.add_argument("--pna_deg", type=str, default=None,help="Path to precomputed degree histogram for PNAConv")
    parser.add_argument("--edge_attr_dim", type=int, default=0, help="Dimension of edge features")
    parser.add_argument("--role_feat_dim", type=int, default=0, help="Dimension of role features")
    
    parser.add_argument('--cuda_id', type=int, default=0,
                        help='which gpu to use if any')
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument('--deterministic', action='store_true',
                        help='Force deterministic algorithms (may conflict with attention pooling)')

    # GNN Model
    parser.add_argument("--model_checkpoint_dir", default="saved_models", type=str,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--gnn_hidden_size", default=256, type=int,
                        help="hidden size of gnn.")
    parser.add_argument("--gnn_feature_dim_size", default=768, type=int,
                        help="feature dim size of gnn.")
    parser.add_argument("--residual", action='store_true',
                        help="Whether to obtain residual representations.")
    parser.add_argument("--num_gnn_layers", default=3, type=int,
                        help="num GNN layers.")
    parser.add_argument("--num_ggnn_steps", default=3, type=int,
                        help="The sequence length for GGNN.")
    parser.add_argument("--ggnn_aggr", default="add", type=str,
                        help="The aggregation scheme to use for GGNN.")
    parser.add_argument("--gin_eps", default=0., type=float,
                        help="Eps value for GIN.")
    parser.add_argument("--gin_train_eps", action='store_true',
                        help="If set to True, eps will be a trainable parameter.")
    parser.add_argument("--gconv_aggr", default="mean", type=str,
                        help="The aggregation scheme to use.")
    parser.add_argument("--dropout_rate", default=0.3, type=float,
                        help="Dropout rate.")
    parser.add_argument("--num_classes", default=2, type=int,
                        help="num classes.")
    parser.add_argument("--positive_class_id", default=1, type=int,
                        help="the id of the positive class used in evaluation/explanations")

    # Training
    parser.add_argument("--num_train_epochs", default=50, type=float,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--batch_size", default=64, type=int,
                        help="Batch size.")
    parser.add_argument("--learning_rate", default=1e-3, type=float,  # 降低学习率
                        help="The initial learning rate for Adam.")
    parser.add_argument("--max_steps", default=-1, type=int,
                        help="If > 0: set total number of training steps to perform. Override num_train_epochs.")
    parser.add_argument("--warmup_steps", default=-1, type=int,
                        help="Linear warmup over warmup_steps. Use -1 to default to 10% of total steps.")
    parser.add_argument('--logging_steps', type=int, default=-1,
                        help="Log every X updates steps. Use -1 to default to one epoch.")
    parser.add_argument('--save_steps', type=int, default=-1,
                        help="Save checkpoint every X updates steps. Use -1 to default to one epoch.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--weight_decay", default=1e-4, type=float,  # 增加权重衰减
                        help="Weight deay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--do_train", action='store_true',
                        help="Whether to run training.")
    parser.add_argument("--do_test", action='store_true',
                        help="Whether to run eval on the test set.")
    parser.add_argument("--do_explain", action='store_true',
                        help="Whether to run explaining.")

    # Explainer
    parser.add_argument("--ipt_method", default="gnnexplainer", type=str,
                        help="The save path of interpretations.")
    parser.add_argument("--ipt_update", action='store_true',
                        help="Whether to update interpretations.")
    parser.add_argument("--KM", default=8, type=int,
                        help="The size of explanation subgraph.")
    parser.add_argument("--cfexp_L1", action='store_true',
                        help="Whether to use L1 distance item.")
    parser.add_argument("--cfexp_alpha", default=0.9, type=float,
                        help="CFExplainer.")
    parser.add_argument("--hyper_para", action='store_true',
                        help="Whether to tune the hyper-parameters.")
    parser.add_argument("--case_sample_ids", nargs='+',
                        help="Ids of samples to extract for case study.")
    
    # 解释器运行控制
    parser.add_argument('--overwrite_explain', action='store_true',
                        help='忽略已有缓存，强制重新生成解释')
    parser.add_argument('--cfexp_epochs', type=int, default=800,
                        help='CFExplainer 优化轮数（默认 800）')
    parser.add_argument('--cfexp_lr', type=float, default=5e-2,
                        help='CFExplainer 学习率（默认 0.05）')
    parser.add_argument('--explain_cache_tag', type=str, default='',
                        help='给解释缓存文件名附加标记，便于多组实验并存')
    parser.add_argument('--exp_edge_thresh', type=float, default=-1.0,
                        help='解释边权阈值（>=0 启用阈值选边，<0 使用Top-K）')

    # 判别阈值 & 自动调参 & F-beta
    parser.add_argument("--decision_threshold", type=float, default=0.50,
                        help="Probability threshold for positive_class_id")
    parser.add_argument("--auto_threshold", action="store_true",
                        help="Tune decision threshold on the validation set for best F-beta")
    parser.add_argument("--auto_threshold_beta", type=float, default=1.0,
                        help="F-beta used to tune decision threshold on validation set (beta<1 favors precision)")

    # Label smoothing & 类权重力度
    parser.add_argument("--label_smoothing", type=float, default=0.0,
                        help="Label smoothing for CrossEntropyLoss")
    parser.add_argument("--class_weight_gamma", type=float, default=1.0,
                        help="Exponent to soften class weights: w1 = (neg/pos)**gamma (gamma<1 reduces weight)")

    # 温度标定
    parser.add_argument("--calibrate_temp", action="store_true",
                        help="Calibrate logits temperature on validation set")
    
    parser.add_argument('--exp_top_lines', type=int, default=3,
                    help='按行聚合后取前多少行用于评估（默认3）')
    parser.add_argument('--exp_line_agg', type=str, default='sum', choices=['sum', 'max'],
                        help='边→行的重要性聚合方式（sum或max）')
    
    # 添加 GNNExplainer 相关参数
    parser.add_argument("--gnnexplainer_epochs", default=1000, type=int,
                        help="The number of epochs for GNNExplainer.")
    parser.add_argument("--gnnexplainer_lr", default=0.05, type=float,
                        help="The learning rate for GNNExplainer.")
    
    # Graph U-Net 的池化模式设置
    parser.add_argument("--graph_pooling", default="mean", type=str, choices=["mean", "sum", "max", "attn", "set2set", "unet"], 
                    help="图池化方法选择：mean/sum/max/attn/set2set/unet")

    args = parser.parse_args()

    device = torch.device("cuda:" + str(args.cuda_id) if torch.cuda.is_available() else "cpu")
    args.device = device
    args.model_checkpoint_dir = str(utils.cache_dir() / f"{args.model_checkpoint_dir}" / args.gnn_model)

    # 确定性控制
    need_det = args.deterministic
    if args.graph_pooling.lower() == 'attn' and not args.deterministic:
        need_det = False
    set_seed(args.seed, deterministic=need_det)
    if args.graph_pooling.lower() == 'attn' and args.deterministic:
        print("[warn] You enabled --deterministic with attention pooling. "
              "Some CUDA ops may be non-deterministic and raise errors.")

    args.start_epoch = 0
    args.start_step = 0

    # 创建模型
    model = EnhancedDetector(args)
    model.to(args.device)

    # 加载数据集
    train_dataset = VulGraphDataset(root=str(utils.processed_dir() / "vul_graph_dataset"), partition='train')
    train_dataloader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    print(train_dataset)

    valid_dataset = VulGraphDataset(root=str(utils.processed_dir() / "vul_graph_dataset"), partition='val')
    valid_dataloader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate,
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    print(valid_dataset)

    test_dataset = VulGraphDataset(root=str(utils.processed_dir() / "vul_graph_dataset"), partition='test')
    test_dataloader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate,
        num_workers=4, pin_memory=True, persistent_workers=True
    )
    print(test_dataset)

    # 检查数据集统计信息
    check_dataset_stats(train_dataloader, "Training")
    check_dataset_stats(valid_dataloader, "Validation")
    check_dataset_stats(test_dataloader, "Test")

    # 模型诊断
    print("\n=== Model Diagnosis ===")
    sample_batch = next(iter(train_dataloader))
    model_diagnosis(model, sample_batch, args.device)

    if args.do_train:
        train(args, train_dataloader, valid_dataloader, test_dataloader, model)

    if args.do_test:
        checkpoint_prefix = 'checkpoint-best-acc/model.bin'
        model_checkpoint_dir = os.path.join(args.model_checkpoint_dir, '{}'.format(checkpoint_prefix))
        model.load_state_dict(torch.load(model_checkpoint_dir, map_location=args.device))
        model.to(args.device)

        # 温度校准（可选）
        if getattr(args, "calibrate_temp", False):
            args.temperature = calibrate_temperature(args, valid_dataloader, model)
        else:
            args.temperature = 1.0

        # 自动调阈值（可选，基于 F-beta）
        if getattr(args, "auto_threshold", False):
            best_thr = tune_decision_threshold(args, valid_dataloader, model, start=0.20, end=0.80, steps=31)
            args.decision_threshold = best_thr
            print(f"[info] using tuned threshold={best_thr:.3f} for test set")

        test_result = evaluate(args, test_dataloader, model)
        print("***** Test results *****")
        for key in sorted(test_result.keys()):
            print("  {} = {}".format(key, str(round(test_result[key], 4))))

        # 解释器部分
        if args.do_explain:
            correct_lines = get_dep_add_lines_bigvul()
            explain_dir = str(utils.cache_dir() / "explanations" / f"{args.gnn_model}")
            os.makedirs(explain_dir, exist_ok=True)

            tag = f"_tag{args.explain_cache_tag}" if getattr(args, "explain_cache_tag", "") else ""
            ipt_save = os.path.join(
                explain_dir,
                f"{args.gnn_model}_{args.graph_pooling}_{args.ipt_method}"
                f"_KM{args.KM}"
                f"{'_L1' if args.cfexp_L1 else ''}"
                f"_alpha{args.cfexp_alpha}"
                f"_ep{getattr(args,'cfexp_epochs',800)}"
                f"_lr{getattr(args,'cfexp_lr',0.05)}"
                f"{tag}.pt"
            )

            print("Size of test dataset:", len(test_dataset))

            model.eval()
            for p in model.parameters():
                p.requires_grad = False

            need_recompute = args.overwrite_explain or args.ipt_update or (not os.path.isfile(ipt_save))
            # 在 main() 函数的解释器部分
            if need_recompute:
                print(f"[explain] recompute -> {ipt_save}")
                try:
                    if args.ipt_method == "pgexplainer":
                        eval_model = EnhancedDetector(args)
                        eval_model.load_state_dict(torch.load(model_checkpoint_dir, map_location=args.device))
                        eval_model.to(args.device)
                        graph_exp_list = pgexplainer_run(args, model, eval_model, train_dataset, test_dataset, correct_lines)
                    elif args.ipt_method == "subgraphx":
                        graph_exp_list = subgraphx_run(args, model, test_dataset, correct_lines)
                    elif args.ipt_method == "gnn_lrp":
                        graph_exp_list = gnn_lrp_run(args, model, test_dataset, correct_lines)
                    elif args.ipt_method == "deeplift":
                        graph_exp_list = deeplift_run(args, model, test_dataset, correct_lines)
                    elif args.ipt_method == "gradcam":
                        graph_exp_list = gradcam_run(args, model, test_dataset, correct_lines)
                    elif args.ipt_method == "gnnexplainer":
                        graph_exp_list = gnnexplainer_run(args, model, test_dataset, correct_lines)
                    elif args.ipt_method == "cfexplainer":
                        graph_exp_list = cfexplainer_run(args, model, test_dataset, correct_lines)
                    else:
                        raise ValueError(f"Unknown ipt_method={args.ipt_method}")

                    # 检查解释器是否返回了有效结果
                    if graph_exp_list is None:
                        print(f"Warning: {args.ipt_method} returned None, using empty list")
                        graph_exp_list = []
                    elif not isinstance(graph_exp_list, list):
                        print(f"Warning: {args.ipt_method} returned {type(graph_exp_list)}, converting to list")
                        graph_exp_list = list(graph_exp_list) if hasattr(graph_exp_list, '__iter__') else []

                    print(f"Generated {len(graph_exp_list)} explanations")

                    # 确保至少有一个解释才保存
                    if graph_exp_list:
                        torch.save(graph_exp_list, ipt_save)
                        print(f"[explain] saved {len(graph_exp_list)} explanations to {ipt_save}")
                    else:
                        print(f"Warning: No explanations generated, not saving to {ipt_save}")
                        # 仍然保存空列表以便后续处理
                        torch.save([], ipt_save)

                except Exception as e:
                    print(f"Error during {args.ipt_method} explanation: {e}")
                    import traceback
                    traceback.print_exc()
                    # 创建空列表避免后续错误
                    graph_exp_list = []
                    # 保存空列表以便后续处理
                    torch.save([], ipt_save)
                    print(f"[explain] saved to {ipt_save}")
                except Exception as e:
                    print(f"Error during explanation: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print(f"[explain] use cached: {ipt_save}")

            try:
                eval_exp(ipt_save, model, correct_lines, args)
            except Exception as e:
                print(f"Error during evaluation: {e}")
                import traceback
                traceback.print_exc()

if __name__ == "__main__":
    main()