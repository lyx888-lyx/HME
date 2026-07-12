from __future__ import absolute_import, division, print_function
import sys
# sys.path.append('..')
import argparse
import random
import pickle
import os
import argparse
import hashlib
import csv
import math
import copy
import numpy as np
from typing import *
from utils import *
import time
from tqdm import tqdm, trange
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, L1Loss, MSELoss
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset
from torch.utils.data.distributed import DistributedSampler
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import matthews_corrcoef
from transformers import BertConfig, BertTokenizer, XLNetTokenizer, get_cosine_schedule_with_warmup
from transformers.optimization import AdamW
from itertools import chain
from HME_model import HME
import warnings
import logging
warnings.filterwarnings("ignore")
_CONFIG_FOR_DOC = "BertConfig"
_TOKENIZER_FOR_DOC = "BertTokenizer"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
DEVICE = torch.device("cuda:0")


def str2bool(s):
    if isinstance(s, bool):
        return s
    if s.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif s.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError(
            "Boolean value expected. Recieved {0}".format(s)
        )

def seed(s):
    if isinstance(s, int):
        if 0 <= s <= 9999:
            return s
        else:
            raise argparse.ArgumentTypeError(
                "Seed must be between 0 and 2**32 - 1. Received {0}".format(s)
            )
    elif s == "random":
        return random.randint(0, 9999)
    else:
        raise argparse.ArgumentTypeError(
            "Integer value is expected. Recieved {0}".format(s)
        )


def return_unk():
    return 0


class InputFeatures(object):
    """A single set of features of data."""

    def __init__(self, input_ids, visual, acoustic, input_mask, segment_ids, label_id):
        self.input_ids = input_ids
        self.visual = visual
        self.acoustic = acoustic
        self.input_mask = input_mask
        self.segment_ids = segment_ids
        self.label_id = label_id


def convert_to_features(args, examples, max_seq_length, tokenizer):
    features = []

    for (ex_index, example) in enumerate(examples):

        (words, visual, acoustic), label_id, segment = example
        acoustic[acoustic == -np.inf] = 0
        visual[visual == -np.inf] = 0
        tokens, inversions = [], []
        for idx, word in enumerate(words):
            tokenized = tokenizer.tokenize(word)
           # print(tokenized)
            tokens.extend(tokenized)
            inversions.extend([idx] * len(tokenized))

        # Check inversion
        assert len(tokens) == len(inversions)


        if len(tokens) > args.text_length - 2:
            tokens = tokens[: args.text_length - 2]
        if len(acoustic) > args.acoustic_length - 2:
            acoustic = acoustic[: args.acoustic_length - 2]
        if len(visual) > args.visual_length - 2:
            visual = visual[: args.visual_length - 2]

        if args.model == "bert-base-uncased":
            prepare_input = prepare_bert_input

        input_ids, visual, acoustic, input_mask, segment_ids = prepare_input(
            args, tokens, visual, acoustic, tokenizer
        )

        # Check input length
        assert len(input_ids) == args.max_seq_length
        assert len(input_mask) == args.max_seq_length
        assert len(segment_ids) == args.max_seq_length
        assert acoustic.shape[0] == args.acoustic_length
        assert visual.shape[0] == args.visual_length

        features.append(
            InputFeatures(
                input_ids=input_ids,
                input_mask=input_mask,
                segment_ids=segment_ids,
                visual=visual,
                acoustic=acoustic,
                label_id=label_id,
            )
        )
    return features


def prepare_bert_input(args, tokens, visual, acoustic, tokenizer):# include the text or not 
    CLS = tokenizer.cls_token
    SEP = tokenizer.sep_token
    tokens = [CLS] + tokens + [SEP]

    # Pad zero vectors for acoustic / visual vectors to account for [CLS] / [SEP] tokens
    acoustic_zero = np.zeros((1, args.ACOUSTIC_DIM))
    acoustic = np.concatenate((acoustic_zero, acoustic, acoustic_zero))
    visual_zero = np.zeros((1, args.VISUAL_DIM))
    visual = np.concatenate((visual_zero, visual, visual_zero))

    input_ids = tokenizer.convert_tokens_to_ids(tokens)
    segment_ids = [0] * len(input_ids)
    input_mask = [1] * len(input_ids)

    pad_length = args.max_seq_length - len(input_ids)

    # pad_length_text = args.max_seq_length - len(input_ids)
    pad_length_audio = args.acoustic_length - len(acoustic)
    pad_length_video = args.visual_length - len(visual)

    acoustic_padding = np.zeros((pad_length_audio, args.ACOUSTIC_DIM))
    acoustic = np.concatenate((acoustic, acoustic_padding))

    visual_padding = np.zeros((pad_length_video, args.VISUAL_DIM))
    visual = np.concatenate((visual, visual_padding))

    padding = [0] * pad_length

    # Pad inputs
    input_ids += padding
    input_mask += padding
    segment_ids += padding

    return input_ids, visual, acoustic, input_mask, segment_ids


def get_tokenizer(model):
    if model == "bert-base-uncased":
        return BertTokenizer.from_pretrained('../BERT_en/')
    
    else:
        raise ValueError(
            "Expected 'bert-base-uncased' or 'xlnet-base-cased, but received {}".format(
                model
            )
        )


def get_appropriate_dataset(data, include_indices=False):

    tokenizer = get_tokenizer(args.model)

    features = convert_to_features(args, data, args.max_seq_length, tokenizer)
    all_input_ids = torch.tensor(
        [f.input_ids for f in features], dtype=torch.long)
    all_input_mask = torch.tensor(
        [f.input_mask for f in features], dtype=torch.long)
    all_segment_ids = torch.tensor(
        [f.segment_ids for f in features], dtype=torch.long)
    all_visual = torch.tensor([f.visual for f in features], dtype=torch.float)
    all_acoustic = torch.tensor(
        [f.acoustic for f in features], dtype=torch.float)
    all_label_ids = torch.tensor(
        [f.label_id for f in features], dtype=torch.float)

    tensors = [
        all_input_ids,
        all_visual,
        all_acoustic,
        all_input_mask,
        all_segment_ids,
        all_label_ids,
    ]
    if include_indices:
        tensors.append(torch.arange(len(features), dtype=torch.long))
    dataset = TensorDataset(*tensors)
    return dataset


def get_eval_mask_path(split_name, num_samples):
    mask_dir = args.eval_mask_dir
    os.makedirs(mask_dir, exist_ok=True)
    mr = str(args.missing_rate)
    return os.path.join(
        mask_dir,
        f"{args.dataset}_{split_name}_mr{mr}_seed{args.seed}_evalseed{args.eval_mask_seed}_n{num_samples}.npy",
    )


def mask_distribution(mask):
    pattern_ids = mask[:, 0].astype(int) * 4 + mask[:, 1].astype(int) * 2 + mask[:, 2].astype(int)
    counts = {int(i): int(np.sum(pattern_ids == i)) for i in range(8)}
    return {
        "actual_missing_rate": float(1.0 - np.sum(mask) / (mask.shape[0] * mask.shape[1])),
        "all_available": counts[7],
        "only_L": counts[4],
        "only_A": counts[2],
        "only_V": counts[1],
        "L_A": counts[6],
        "L_V": counts[5],
        "A_V": counts[3],
        "zero_modality": counts[0],
        "pattern_counts": counts,
    }


def load_or_create_eval_mask(split_name, num_samples):
    path = get_eval_mask_path(split_name, num_samples)
    if os.path.exists(path):
        mask = np.load(path)
        if mask.shape != (num_samples, 3):
            message = f"Fixed eval mask shape mismatch for {path}: got {mask.shape}, expected {(num_samples, 3)}"
            if int(args.save_eval_masks):
                print(message + "; regenerating.")
            else:
                raise ValueError(message)
        else:
            print(f"Loaded fixed eval mask: {path}")
            return mask

    rng_state = np.random.get_state()
    np.random.seed(int(args.eval_mask_seed) + int(hashlib.sha256(split_name.encode("utf-8")).hexdigest()[:8], 16) % 100000)
    try:
        mask = generate_missing_matrix(num_samples, 3, missing_rate=args.missing_rate)
    finally:
        np.random.set_state(rng_state)
    if int(args.save_eval_masks):
        np.save(path, mask)
        print(f"Saved fixed eval mask: {path}")
    return mask


def print_eval_mask_stats(split_name, mask):
    stats = mask_distribution(mask)
    print(
        "FIXED_EVAL_MASK split:{}, expected_mr:{:.4f}, actual_mr:{:.4f}, all_available:{}, only_L:{}, only_A:{}, only_V:{}, L_A:{}, L_V:{}, A_V:{}, zero_modality:{}, pattern_counts:{}".format(
            split_name,
            args.missing_rate,
            stats["actual_missing_rate"],
            stats["all_available"],
            stats["only_L"],
            stats["only_A"],
            stats["only_V"],
            stats["L_A"],
            stats["L_V"],
            stats["A_V"],
            stats["zero_modality"],
            stats["pattern_counts"],
        )
    )
    if stats["zero_modality"] > 0:
        print(f"WARNING: fixed eval mask for {split_name} has {stats['zero_modality']} zero-modality samples")


def split_batch(batch):
    batch = tuple(t.to(DEVICE) for t in batch)
    if len(batch) == 7:
        input_ids, visual, acoustic, input_mask, segment_ids, label_ids, sample_indices = batch
    else:
        input_ids, visual, acoustic, input_mask, segment_ids, label_ids = batch
        sample_indices = None
    return input_ids, visual, acoustic, input_mask, segment_ids, label_ids, sample_indices


def get_batch_ps(ps, batch_idx, batch_size, sample_indices=None, split_name=None):
    if int(args.fixed_eval_mask) and split_name in getattr(args, "fixed_eval_masks", {}) and sample_indices is not None:
        fixed_mask = args.fixed_eval_masks[split_name]
        indices = sample_indices.detach().cpu().numpy()
        return torch.as_tensor(fixed_mask[indices], device=DEVICE)
    batch_ps = ps[batch_idx * batch_size : (batch_idx + 1) * batch_size]
    return torch.as_tensor(batch_ps, device=DEVICE)


def set_up_data_loader():
    with open(f"../datasets/aligned_{args.dataset}.pkl", "rb") as handle:# 
        data = pickle.load(handle)
        
    train_data = data["train"]
    dev_data = data["dev"]
    test_data = data["test"]

    use_fixed_eval = int(args.fixed_eval_mask) == 1
    train_dataset = get_appropriate_dataset(train_data)
    dev_dataset = get_appropriate_dataset(dev_data, include_indices=use_fixed_eval)
    test_dataset = get_appropriate_dataset(test_data, include_indices=use_fixed_eval)

    num_train_optimization_steps = (
        int(
            len(train_dataset) / args.train_batch_size /
            args.gradient_accumulation_step
        )
        * args.n_epochs
    )

    train_dataloader = DataLoader(
        train_dataset, batch_size=args.train_batch_size, shuffle=True
    )

    eval_shuffle = bool(int(args.eval_shuffle))
    if use_fixed_eval:
        eval_shuffle = False
        args.fixed_eval_masks = {
            "valid": load_or_create_eval_mask("valid", len(dev_dataset)),
            "test": load_or_create_eval_mask("test", len(test_dataset)),
        }
        print_eval_mask_stats("valid", args.fixed_eval_masks["valid"])
        print_eval_mask_stats("test", args.fixed_eval_masks["test"])
    else:
        args.fixed_eval_masks = {}

    dev_dataloader = DataLoader(
        dev_dataset, batch_size=args.dev_batch_size, shuffle=eval_shuffle
    )

    test_dataloader = DataLoader(
        test_dataset, batch_size=args.test_batch_size, shuffle=eval_shuffle,
    )

    return (
        train_dataloader,
        dev_dataloader,
        test_dataloader,
        num_train_optimization_steps,
    )


def set_random_seed(seed: int):
    """
    Helper function to seed experiment for reproducibility.
    If -1 is provided as seed, experiment uses random seed from 0~9999

    Args:
        seed (int): integer to be used as seed, use -1 to randomly seed experiment
    """
 
    print("Seed: {}".format(seed))

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prep_for_training(num_train_optimization_steps: int):
    if args.model == "bert-base-uncased":
        model = HME.from_pretrained(
            '../BERT_en/', num_labels=1, args = args,
        )

    total_para = 0
    for param in model.parameters():
        total_para += np.prod(param.size())
    print('total parameter for the model: ', total_para)
    
    if args.load:
        model.load_state_dict(torch.load(args.model_path))
    elif int(args.use_reliability_gate) and int(getattr(args, "rg_adaptive_scale", 0)) and hasattr(model, "reset_adaptive_rg_identity"):
        model.reset_adaptive_rg_identity()

    model.to(DEVICE)

    return model


def make_teacher_args():
    teacher_args = copy.copy(args)
    teacher_args.missing_rate = float(getattr(args, "kd_teacher_missing_rate", 0.0))
    teacher_args.use_kd = 0
    teacher_args.use_global_memory = 0
    teacher_args.use_metric_mt = 0
    teacher_args.use_missing_prompt = 0
    teacher_args.use_reliability_gate = 0
    return teacher_args


def load_kd_teacher_model():
    if not int(getattr(args, "use_kd", 0)) or getattr(args, "kd_stage", "student") != "student":
        return None
    ckpt_path = getattr(args, "teacher_ckpt_path", "")
    if not ckpt_path:
        raise ValueError("--teacher_ckpt_path is required when --use_kd=1 and --kd_stage=student")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    teacher_args = make_teacher_args()
    teacher_model = HME.from_pretrained('../BERT_en/', num_labels=1, args=teacher_args)
    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    missing, unexpected = teacher_model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"KD_TEACHER_LOAD_WARN missing:{len(missing)}, unexpected:{len(unexpected)}")
    teacher_model.to(DEVICE)
    teacher_model.eval()
    if int(getattr(args, "kd_freeze_teacher", 1)):
        for param in teacher_model.parameters():
            param.requires_grad = False
    print(f"KD_TEACHER_LOADED path:{ckpt_path}")
    return teacher_model


def save_kd_checkpoint(model, path, epoch, selected_value, valid_loss, valid_metrics, test_metrics):
    if not path:
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "args": vars(args).copy(),
        "epoch": int(epoch),
        "selected_metric": args.select_metric,
        "selected_metric_value": float(selected_value),
        "valid_loss": float(valid_loss),
        "valid_metrics": {k: float(v) for k, v in valid_metrics.items()},
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
    }
    torch.save(payload, path)
    print(f"KD_CKPT_SAVED stage:{args.kd_stage}, path:{path}, epoch:{epoch}, selected_metric:{args.select_metric}, value:{float(selected_value):.6f}")
    
def adjust_learning_rate(optimizer, epoch, args):# 
    """Decay the learning rate based on schedule"""
    lr = args.learning_rate
    if args.cos:  # cosine lr schedule
        lr *= 0.5 * (1. + math.cos(math.pi * epoch / args.epochs))
    else:  # stepwise lr schedule
        for milestone in args.schedule:
            lr *= 0.1 if epoch >= milestone else 1.
    for param_group in optimizer.param_groups: # 
        param_group['lr'] = lr

parser = argparse.ArgumentParser(description='HME')
parser.add_argument('-f', default='', type=str)

parser.add_argument("--dataset", type=str,
                    choices=["mosi", "mosei"], default="mosei")
parser.add_argument("--max_seq_length", type=int, default=50)
parser.add_argument("--train_batch_size", type=int, default=256)
parser.add_argument("--dev_batch_size", type=int, default=128)
parser.add_argument("--test_batch_size", type=int, default=128)
parser.add_argument("--n_epochs", type=int, default=100)
parser.add_argument('--out_dropout', type=float, default=0.1,
                    help='output layer dropout')
parser.add_argument('--dropout', type=float, default=0.1,
                    help='classifier dropout')
parser.add_argument('--similarity_threshold', type=float, default=0.6,
                    help='threshold of the similarity')

parser.add_argument(
    "--model",
    type=str,
    choices=["bert-base-uncased"],
    default="bert-base-uncased",
)
parser.add_argument("--learning_rate", type=float, default=2e-5)# 2E-5 # 2e-6
parser.add_argument("--gradient_accumulation_step", type=int, default=1) # don't need this 
parser.add_argument("--d_l", type=int, default=96)# 80
parser.add_argument("--seed", type=int, default=5576)
parser.add_argument("--missing_rate", type=float, default=0.3) #from 0.1 to 0.7
parser.add_argument("--attn_dropout", type=float, default=0.5) #attn_dropout
parser.add_argument("--num_heads", type=int, default=16)#5 
parser.add_argument("--relu_dropout", type=float, default=0.3)
parser.add_argument("--res_dropout", type=float, default=0.3)
parser.add_argument("--attn_dropout_v", type=float, default=0.0)
parser.add_argument("--embed_dropout", type=float, default=0.2)
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay') # 0.01
parser.add_argument('--schedule', default=[180, 200], nargs='*', type=int,
                    help='learning rate schedule (when to drop lr by 10x)')# needs to adjust based on n_epochs []
parser.add_argument("--adam_epsilon", default=1e-8, type=float, help="Epsilon for Adam optimizer.")
parser.add_argument("--load", type=int, default=0)
parser.add_argument("--test", type=int, default=0)   ####test or not
parser.add_argument("--model_path", type=str, default='bert_tm.pth')
parser.add_argument('--cos', action='store_true',
                    help='use cosine lr schedule')
parser.add_argument("--alignment", type=str,
                    choices=["align", "unalign"], default="align")
parser.add_argument('--layers', type=int, default=3,
                    help='layers of the transformer encoders')
parser.add_argument('--hyper_depth', type=int, default=2,
                    help='number of layers in the latent transformers used for hyper-modality')
parser.add_argument('--latent_layers', type=int, default=2,
                    help='layers of the perceiver')
parser.add_argument('--num_latents', type=int, default=5,
                    help='number of learnable latents')
parser.add_argument('--latent_dim', type=int, default=96,
                    help='hidden_dimensions of the learnable units')
parser.add_argument('--save_path', type=str, default='./output/models/',
                    help='path for storing the checkpoint')
parser.add_argument('--uncertainty_LB', type=float, default=0.2,
                    help='the uncertainty lower bound')
parser.add_argument('--uncertainty_UB', type=float, default=1.0,
                    help='the uncertainty upper bound')
parser.add_argument('--weights_threshold', type=float, default=0.2,
                    help='weight of the threshold')
parser.add_argument('--clip', type=float, default=0.8,
                    help='gradient clip value (default: 0.8)')
parser.add_argument('--lr_decrease', type=str, default='cos', help='the methods of learning rate decay')
parser.add_argument('--lr_warmup', type=int, default=1)
parser.add_argument('--weight_decay', type=float, default=5e-4)
parser.add_argument('--diagnostic_repeat_eval_times', type=int, default=0,
                    help='diagnostic only: repeat test evaluation after each epoch')
parser.add_argument('--use_reliability_gate', type=int, default=0,
                    help='enable reliability-gated final fusion')
parser.add_argument('--rg_hidden_dim', type=int, default=128)
parser.add_argument('--rg_dropout', type=float, default=0.1)
parser.add_argument('--rg_temperature', type=float, default=1.0)
parser.add_argument('--rg_residual_scale', type=float, default=0.5)
parser.add_argument('--rg_use_missing_mask', type=int, default=1)
parser.add_argument('--rg_use_uncertainty', type=int, default=1)
parser.add_argument('--rg_use_token_stats', type=int, default=1)
parser.add_argument('--rg_mode', type=str, default='token_reweight',
                    choices=['token_reweight', 'token_residual', 'token_softmax'])
parser.add_argument('--rg_adaptive_scale', type=int, default=0)
parser.add_argument('--rg_alpha_hidden_dim', type=int, default=64)
parser.add_argument('--rg_alpha_init_bias', type=float, default=-3.0)
parser.add_argument('--rg_alpha_l1_weight', type=float, default=0.0)
parser.add_argument('--rg_entropy_weight', type=float, default=0.0)
parser.add_argument('--rg_identity_init', type=int, default=1)
parser.add_argument('--rg_min_alpha', type=float, default=0.0)
parser.add_argument('--rg_max_alpha', type=float, default=1.0)
parser.add_argument('--rg_condition_on_mr', type=int, default=1)
parser.add_argument('--rg_condition_on_missing_count', type=int, default=1)
parser.add_argument('--use_global_memory', type=int, default=0,
                    help='enable train-only global memory retrieval')
parser.add_argument('--gm_mode', type=str, default='blend', choices=['blend', 'add', 'gate'])
parser.add_argument('--gm_topk', type=int, default=16)
parser.add_argument('--gm_max_size', type=int, default=4096)
parser.add_argument('--gm_min_size', type=int, default=256)
parser.add_argument('--gm_temperature', type=float, default=0.1)
parser.add_argument('--gm_blend', type=float, default=0.3)
parser.add_argument('--gm_dropout', type=float, default=0.1)
parser.add_argument('--gm_warmup_epochs', type=int, default=1)
parser.add_argument('--gm_update_train_only', type=int, default=1)
parser.add_argument('--gm_eval_freeze', type=int, default=1)
parser.add_argument('--gm_detach_update', type=int, default=1)
parser.add_argument('--gm_use_available_only', type=int, default=1)
parser.add_argument('--gm_use_label_bucket', type=int, default=0)
parser.add_argument('--gm_label_bucket_weight', type=float, default=0.0)
parser.add_argument('--gm_use_confidence_gate', type=int, default=1)
parser.add_argument('--gm_confidence_threshold', type=float, default=0.0)
parser.add_argument('--use_kd', type=int, default=0,
                    help='enable full-modality teacher-student distillation')
parser.add_argument('--kd_stage', type=str, default='student', choices=['teacher', 'student'])
parser.add_argument('--teacher_ckpt_path', type=str, default='')
parser.add_argument('--save_teacher_ckpt_path', type=str, default='')
parser.add_argument('--save_student_ckpt_path', type=str, default='')
parser.add_argument('--kd_teacher_missing_rate', type=float, default=0.0)
parser.add_argument('--kd_freeze_teacher', type=int, default=1)
parser.add_argument('--kd_logit_weight', type=float, default=0.1)
parser.add_argument('--kd_feature_weight', type=float, default=0.05)
parser.add_argument('--kd_relation_weight', type=float, default=0.0)
parser.add_argument('--kd_sign_weight', type=float, default=0.0)
parser.add_argument('--kd_temperature', type=float, default=1.0)
parser.add_argument('--kd_detach_teacher', type=int, default=1)
parser.add_argument('--kd_feature_name', type=str, default='final', choices=['final', 'pre_fusion', 'modality'])
parser.add_argument('--kd_feature_norm', type=int, default=1)
parser.add_argument('--kd_relation_metric', type=str, default='cosine', choices=['cosine', 'l2'])
parser.add_argument('--kd_relation_center', type=int, default=1)
parser.add_argument('--use_metric_mt', type=int, default=0,
                    help='enable metric-aligned auxiliary heads')
parser.add_argument('--mt_binary_weight', type=float, default=0.2)
parser.add_argument('--mt_ordinal_weight', type=float, default=0.1)
parser.add_argument('--mt_margin_weight', type=float, default=0.05)
parser.add_argument('--mt_corr_weight', type=float, default=0.0)
parser.add_argument('--mt_nonzero_only', type=int, default=1)
parser.add_argument('--mt_margin_value', type=float, default=0.2)
parser.add_argument('--use_missing_prompt', type=int, default=0,
                    help='enable 3-bit missing-pattern prompt')
parser.add_argument('--missing_prompt_dim', type=int, default=0,
                    help='0 means use d_l')
parser.add_argument('--missing_prompt_dropout', type=float, default=0.1)
parser.add_argument('--missing_prompt_mode', type=str, default='add', choices=['add', 'concat'])
parser.add_argument('--fixed_eval_mask', type=int, default=0)
parser.add_argument('--eval_mask_seed', type=int, default=2026)
parser.add_argument('--eval_shuffle', type=int, default=1)
parser.add_argument('--save_eval_masks', type=int, default=1)
parser.add_argument('--eval_mask_dir', type=str, default='../repro_outputs/hme_innovation_v4_kd/eval_masks')
parser.add_argument('--export_epoch_metrics', type=int, default=0)
parser.add_argument('--epoch_metrics_path', type=str, default='')
parser.add_argument('--select_metric', type=str, default='valid_mae',
                    choices=['valid_loss', 'valid_mae', 'valid_acc2_non_zero', 'valid_f1_non_zero'])


args = parser.parse_args()
torch.manual_seed(args.seed)
dataset = str.lower(args.dataset.strip())
args = parser.parse_args()
if args.dataset == 'mosi':
    args.TEXT_DIM = 768
    args.ACOUSTIC_DIM = 5
    args.VISUAL_DIM = 20
    args.train_nums = 1284
    args.dev_nums = 229
    args.test_nums = 686
    args.attn_dropout_a = 0.2
    
elif args.dataset == 'mosei':
    args.TEXT_DIM = 768
    args.ACOUSTIC_DIM = 74
    args.VISUAL_DIM = 35
    args.train_nums = 16326
    args.dev_nums = 1871
    args.test_nums = 4659
    args.attn_dropout_a = 0.0
else:
    print('wrong dataset')

if args.alignment == 'align':
    args.text_length = args.max_seq_length
    args.visual_length = args.max_seq_length
    args.acoustic_length = args.max_seq_length
else:
    args.text_length = args.max_seq_length
    args.visual_length = 500
    args.acoustic_length = 375


args.output_dim = 1


def compute_metric_mt_loss(outputs, predictions, label_ids):
    zero = predictions.new_tensor(0.0)
    binary_loss = zero
    ordinal_loss = zero
    margin_loss = zero
    corr_loss = zero

    if not int(args.use_metric_mt):
        return binary_loss, ordinal_loss, margin_loss, corr_loss

    labels = label_ids.view(-1)
    preds = predictions.view(-1)

    if "mt_binary_logits" in outputs:
        binary_logits = outputs["mt_binary_logits"].view(-1)
        binary_mask = labels != 0 if int(args.mt_nonzero_only) else torch.ones_like(labels, dtype=torch.bool)
        if binary_mask.any():
            binary_targets = (labels[binary_mask] > 0).float()
            binary_loss = nn.BCEWithLogitsLoss()(binary_logits[binary_mask], binary_targets)

    if "mt_ordinal_logits" in outputs:
        ordinal_targets = torch.clamp(torch.round(labels.detach()).long() + 3, min=0, max=6)
        ordinal_loss = CrossEntropyLoss()(outputs["mt_ordinal_logits"], ordinal_targets)

    margin_mask = labels != 0
    if margin_mask.any():
        signed_margin = torch.where(
            labels[margin_mask] > 0,
            torch.relu(predictions.new_tensor(args.mt_margin_value) - preds[margin_mask]),
            torch.relu(predictions.new_tensor(args.mt_margin_value) + preds[margin_mask]),
        )
        margin_loss = signed_margin.mean()

    if float(args.mt_corr_weight) > 0:
        pred_centered = preds - preds.mean()
        label_centered = labels - labels.mean()
        denom = torch.sqrt((pred_centered ** 2).sum() * (label_centered ** 2).sum() + 1e-8)
        if denom.item() > 0:
            corr_loss = 1.0 - (pred_centered * label_centered).sum() / denom

    return binary_loss, ordinal_loss, margin_loss, corr_loss


def compute_rg_gate_loss(outputs, predictions):
    zero = predictions.new_tensor(0.0)
    gate_loss = zero

    alpha = outputs.get("rg_alpha")
    if alpha is not None and float(args.rg_alpha_l1_weight) > 0:
        gate_loss = gate_loss + float(args.rg_alpha_l1_weight) * alpha.mean()

    router_weights = outputs.get("router_weights")
    if router_weights is not None and float(args.rg_entropy_weight) > 0:
        entropy = -(router_weights * torch.log(router_weights.clamp_min(1e-8))).sum(dim=1).mean()
        max_entropy = predictions.new_tensor(math.log(router_weights.shape[1]))
        gate_loss = gate_loss + float(args.rg_entropy_weight) * (max_entropy - entropy)

    return gate_loss


def get_kd_feature(outputs):
    feature_name = getattr(args, "kd_feature_name", "final")
    if feature_name == "final":
        return outputs.get("final_feature")
    if feature_name == "pre_fusion":
        return outputs.get("pre_fusion_feature")
    if feature_name == "modality":
        modality_features = outputs.get("modality_features", {})
        features = [modality_features.get(name) for name in ["L", "A", "V"]]
        if any(feature is None for feature in features):
            return None
        return torch.cat(features, dim=1)
    return outputs.get("final_feature")


def compute_kd_losses(student_outputs, teacher_outputs):
    student_pred = student_outputs["predictions"].view(-1)
    teacher_pred = teacher_outputs["predictions"].view(-1)
    if int(getattr(args, "kd_detach_teacher", 1)):
        teacher_pred = teacher_pred.detach()

    temperature = max(float(getattr(args, "kd_temperature", 1.0)), 1e-6)
    zero = student_pred.new_tensor(0.0)
    kd_logit_loss = nn.SmoothL1Loss()(student_pred / temperature, teacher_pred / temperature)
    kd_feature_loss = zero
    kd_relation_loss = zero
    kd_sign_loss = zero
    feature_kd_cosine_mean = zero

    student_feature = get_kd_feature(student_outputs)
    teacher_feature = get_kd_feature(teacher_outputs)
    if student_feature is not None and teacher_feature is not None:
        if int(getattr(args, "kd_detach_teacher", 1)):
            teacher_feature = teacher_feature.detach()
        if int(getattr(args, "kd_feature_norm", 1)):
            student_feature_for_loss = F.normalize(student_feature, dim=-1)
            teacher_feature_for_loss = F.normalize(teacher_feature, dim=-1)
        else:
            student_feature_for_loss = student_feature
            teacher_feature_for_loss = teacher_feature
        kd_feature_loss = MSELoss()(student_feature_for_loss, teacher_feature_for_loss)
        feature_kd_cosine_mean = F.cosine_similarity(
            F.normalize(student_feature, dim=-1),
            F.normalize(teacher_feature, dim=-1),
            dim=-1,
        ).mean()

        if float(getattr(args, "kd_relation_weight", 0.0)) > 0:
            s_rel_feat = student_feature_for_loss
            t_rel_feat = teacher_feature_for_loss
            if int(getattr(args, "kd_relation_center", 1)):
                s_rel_feat = s_rel_feat - s_rel_feat.mean(dim=0, keepdim=True)
                t_rel_feat = t_rel_feat - t_rel_feat.mean(dim=0, keepdim=True)
            if getattr(args, "kd_relation_metric", "cosine") == "cosine":
                s_rel_feat = F.normalize(s_rel_feat, dim=-1)
                t_rel_feat = F.normalize(t_rel_feat, dim=-1)
                s_relation = torch.matmul(s_rel_feat, s_rel_feat.t())
                t_relation = torch.matmul(t_rel_feat, t_rel_feat.t())
            else:
                s_relation = torch.cdist(s_rel_feat, s_rel_feat, p=2)
                t_relation = torch.cdist(t_rel_feat, t_rel_feat, p=2)
            kd_relation_loss = MSELoss()(s_relation, t_relation)

    if float(getattr(args, "kd_sign_weight", 0.0)) > 0:
        sign_targets = (teacher_pred.detach() > 0).float()
        kd_sign_loss = nn.BCEWithLogitsLoss()(student_pred, sign_targets)

    kd_total_loss = (
        float(getattr(args, "kd_logit_weight", 0.1)) * kd_logit_loss
        + float(getattr(args, "kd_feature_weight", 0.05)) * kd_feature_loss
        + float(getattr(args, "kd_relation_weight", 0.0)) * kd_relation_loss
        + float(getattr(args, "kd_sign_weight", 0.0)) * kd_sign_loss
    )
    return {
        "kd_logit_loss": kd_logit_loss,
        "kd_feature_loss": kd_feature_loss,
        "kd_relation_loss": kd_relation_loss,
        "kd_sign_loss": kd_sign_loss,
        "kd_total_loss": kd_total_loss,
        "teacher_pred_mean": teacher_pred.detach().mean(),
        "student_pred_mean": student_pred.detach().mean(),
        "teacher_student_mae": torch.mean(torch.abs(student_pred.detach() - teacher_pred.detach())),
        "feature_kd_cosine_mean": feature_kd_cosine_mean.detach(),
    }


def selected_metric_value(metrics, valid_loss):
    values = {
        "valid_loss": valid_loss,
        "valid_mae": metrics["valid_mae"],
        "valid_acc2_non_zero": metrics["valid_acc2_non_zero"],
        "valid_f1_non_zero": metrics["valid_f_score_non_zero"],
    }
    return values[args.select_metric]


def is_better_selected(value, best_value):
    if best_value is None:
        return True
    if args.select_metric in ("valid_loss", "valid_mae"):
        return value < best_value
    return value > best_value


def export_epoch_metrics(row):
    if not int(args.export_epoch_metrics) or not args.epoch_metrics_path:
        return
    path = args.epoch_metrics_path
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = [
        "epoch", "train_loss", "valid_loss", "base_loss", "binary_loss", "ordinal_loss", "margin_loss", "total_loss",
        "valid_mae", "valid_corr", "valid_acc7", "valid_acc5", "valid_acc2_non_zero", "valid_f_score_non_zero", "valid_acc2", "valid_f_score",
        "test_mae", "test_corr", "test_acc7", "test_acc5", "test_acc2_non_zero", "test_f_score_non_zero", "test_acc2", "test_f_score",
        "selected_metric_value", "is_best_by_selected_metric",
        "rg_w_0", "rg_w_1", "rg_w_2", "rg_w_3",
        "rg_w_0_mean", "rg_w_1_mean", "rg_w_2_mean", "rg_w_3_mean",
        "rg_alpha_mean", "rg_alpha_std", "rg_alpha_min", "rg_alpha_max", "rg_gate_loss",
        "gm_size_L", "gm_size_V", "gm_size_A",
        "gm_conf_L_mean", "gm_conf_V_mean", "gm_conf_A_mean",
        "gm_gate_L_mean", "gm_gate_V_mean", "gm_gate_A_mean",
        "gm_active_ratio_L", "gm_active_ratio_V", "gm_active_ratio_A",
        "kd_logit_loss", "kd_feature_loss", "kd_relation_loss", "kd_sign_loss", "kd_total_loss",
        "teacher_pred_mean", "student_pred_mean", "teacher_student_mae", "feature_kd_cosine_mean",
    ]
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in fieldnames})


def train_epoch(model: nn.Module, train_dataloader: DataLoader, epoch=None, teacher_model: nn.Module = None):
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0} # 
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    adjust_learning_rate(optimizer, epoch, args)  
 
    model.train()
    tr_loss = 0
    base_loss_total = 0
    binary_loss_total = 0
    ordinal_loss_total = 0
    margin_loss_total = 0
    rg_weight_total = torch.zeros(4, device=DEVICE)
    rg_weight_count = 0
    rg_alpha_sum = 0.0
    rg_alpha_sumsq = 0.0
    rg_alpha_count = 0
    rg_alpha_min = None
    rg_alpha_max = None
    rg_gate_loss_total = 0.0
    gm_stat_sums = {}
    gm_stat_counts = {}
    gm_size_last = {"gm_size_L": "", "gm_size_V": "", "gm_size_A": ""}
    kd_sums = {
        "kd_logit_loss": 0.0,
        "kd_feature_loss": 0.0,
        "kd_relation_loss": 0.0,
        "kd_sign_loss": 0.0,
        "kd_total_loss": 0.0,
        "teacher_pred_mean": 0.0,
        "student_pred_mean": 0.0,
        "teacher_student_mae": 0.0,
        "feature_kd_cosine_mean": 0.0,
    }
    kd_count = 0
    nb_tr_steps = 0
    nums = args.train_nums
    if hasattr(model, "set_current_epoch"):
        model.set_current_epoch(epoch or 0)
    ps = generate_missing_matrix(nums, 3, missing_rate=args.missing_rate)
    if epoch == 0 and int(args.use_missing_prompt):
        stats = mask_distribution(ps)
        print(f"TRAIN_MASK_PATTERN epoch:{epoch}, pattern_counts:{stats['pattern_counts']}, zero_modality:{stats['zero_modality']}")

    for batch_idx, batch in enumerate(tqdm(train_dataloader, desc="Iteration")):
        input_ids, visual, acoustic, input_mask, segment_ids, label_ids, sample_indices = split_batch(batch)
        visual = torch.squeeze(visual, 1)
        acoustic = torch.squeeze(acoustic, 1)
        batch_size = visual.shape[0]
     
        batch_ps = get_batch_ps(ps, batch_idx, batch_size, sample_indices=sample_indices)
        
        outputs = model(
            input_ids,
            visual,
            acoustic,
            batch_ps,
            token_type_ids=segment_ids,
            attention_mask=input_mask,
            labels=label_ids,
            return_features=bool(int(getattr(args, "use_kd", 0))),
        )
        kd_losses = None
        if int(getattr(args, "use_kd", 0)):
            if teacher_model is None:
                raise ValueError("teacher_model is required when use_kd=1")
            teacher_model.eval()
            full_ps = torch.ones_like(batch_ps)
            with torch.no_grad():
                teacher_outputs = teacher_model.test(
                    input_ids,
                    visual,
                    acoustic,
                    full_ps,
                    token_type_ids=segment_ids,
                    attention_mask=input_mask,
                    labels=None,
                    return_features=True,
                )
            kd_losses = compute_kd_losses(outputs, teacher_outputs)
            if epoch == 0 and batch_idx == 0:
                print(
                    "KD_DEBUG student_ps_sum:{:.1f}, teacher_ps_sum:{:.1f}, logit_loss:{:.6f}, feature_loss:{:.6f}, relation_loss:{:.6f}".format(
                        batch_ps.float().sum().item(),
                        full_ps.float().sum().item(),
                        kd_losses["kd_logit_loss"].detach().item(),
                        kd_losses["kd_feature_loss"].detach().item(),
                        kd_losses["kd_relation_loss"].detach().item(),
                    )
                )
        if int(args.use_reliability_gate) and "router_weights" in outputs:
            if epoch == 0 and batch_idx == 0:
                print(
                    "RG_DEBUG all_embed_order:[L,A,V,H], router_weights_shape:{}".format(
                        tuple(outputs["router_weights"].shape)
                    )
                )
            rg_weight_total += outputs["router_weights"].detach().mean(dim=0)
            rg_weight_count += 1
        if int(args.use_reliability_gate) and "rg_alpha" in outputs:
            alpha_detached = outputs["rg_alpha"].detach()
            if epoch == 0 and batch_idx == 0:
                print(
                    "RG_ALPHA_DEBUG shape:{}, mean:{:.4f}, min:{:.4f}, max:{:.4f}".format(
                        tuple(alpha_detached.shape),
                        alpha_detached.mean().item(),
                        alpha_detached.min().item(),
                        alpha_detached.max().item(),
                    )
                )
            rg_alpha_sum += alpha_detached.sum().item()
            rg_alpha_sumsq += (alpha_detached ** 2).sum().item()
            rg_alpha_count += alpha_detached.numel()
            batch_alpha_min = alpha_detached.min().item()
            batch_alpha_max = alpha_detached.max().item()
            rg_alpha_min = batch_alpha_min if rg_alpha_min is None else min(rg_alpha_min, batch_alpha_min)
            rg_alpha_max = batch_alpha_max if rg_alpha_max is None else max(rg_alpha_max, batch_alpha_max)
        if int(args.use_global_memory) and "gm_stats" in outputs:
            gm_stats = outputs["gm_stats"]
            if epoch == 0 and batch_idx == 0:
                print(
                    "GM_DEBUG sizes:L/{},A/{},V/{}, topk:L/{},A/{},V/{}".format(
                        gm_stats.get("gm_size_L", 0),
                        gm_stats.get("gm_size_A", 0),
                        gm_stats.get("gm_size_V", 0),
                        gm_stats.get("gm_topk_L", 0),
                        gm_stats.get("gm_topk_A", 0),
                        gm_stats.get("gm_topk_V", 0),
                    )
                )
            if not getattr(train_epoch, "gm_retrieval_debug_printed", False) and max(
                int(gm_stats.get("gm_topk_L", 0) or 0),
                int(gm_stats.get("gm_topk_A", 0) or 0),
                int(gm_stats.get("gm_topk_V", 0) or 0),
            ) > 0:
                print(
                    "GM_RETRIEVAL_DEBUG batch_size:{}, topk:L/{},A/{},V/{}".format(
                        batch_size,
                        gm_stats.get("gm_topk_L", 0),
                        gm_stats.get("gm_topk_A", 0),
                        gm_stats.get("gm_topk_V", 0),
                    )
                )
                train_epoch.gm_retrieval_debug_printed = True
            for key in ["gm_size_L", "gm_size_V", "gm_size_A"]:
                gm_size_last[key] = gm_stats.get(key, "")
            for key in [
                "gm_conf_L_mean", "gm_conf_V_mean", "gm_conf_A_mean",
                "gm_gate_L_mean", "gm_gate_V_mean", "gm_gate_A_mean",
                "gm_active_ratio_L", "gm_active_ratio_V", "gm_active_ratio_A",
            ]:
                value = gm_stats.get(key, None)
                if value is None:
                    continue
                if torch.is_tensor(value):
                    value = value.detach().float().item()
                else:
                    value = float(value)
                gm_stat_sums[key] = gm_stat_sums.get(key, 0.0) + value
                gm_stat_counts[key] = gm_stat_counts.get(key, 0) + 1
        
        logits_l_p = outputs['logits_l_p']
        logits_a_p = outputs['logits_a_p']
        logits_v_p = outputs['logits_v_p']
        predictions = outputs['predictions']
        info_losses = outputs['info_losses']
        loss_fct = L1Loss()
        loss_task = loss_fct(predictions.view(-1), label_ids.view(-1))
        loss_fc_loss = (loss_fct(logits_l_p.view(-1), label_ids.view(-1)) + loss_fct(logits_a_p.view(-1), label_ids.view(-1)) + loss_fct(logits_v_p.view(-1), label_ids.view(-1))) / 3.0
        base_loss = loss_task + 0.8*loss_fc_loss + 0.01*info_losses
        binary_loss, ordinal_loss, margin_loss, corr_loss = compute_metric_mt_loss(outputs, predictions, label_ids)
        rg_gate_loss = compute_rg_gate_loss(outputs, predictions)
        kd_total_loss = predictions.new_tensor(0.0)
        if kd_losses is not None:
            kd_total_loss = kd_losses["kd_total_loss"]
        loss_all = (
            base_loss
            + float(args.mt_binary_weight) * binary_loss
            + float(args.mt_ordinal_weight) * ordinal_loss
            + float(args.mt_margin_weight) * margin_loss
            + float(args.mt_corr_weight) * corr_loss
            + rg_gate_loss
            + kd_total_loss
        )
        
        
        optimizer.zero_grad()
        loss_all.backward()
        torch.nn.utils.clip_grad_value_([param for param in model.parameters() if param.requires_grad], args.clip)
        optimizer.step()

        if args.gradient_accumulation_step > 1:
            loss_all = loss_all / args.gradient_accumulation_step

        tr_loss += loss_all.item()
        base_loss_total += base_loss.item()
        binary_loss_total += binary_loss.item()
        ordinal_loss_total += ordinal_loss.item()
        margin_loss_total += margin_loss.item()
        rg_gate_loss_total += rg_gate_loss.item()
        if kd_losses is not None:
            kd_count += 1
            for key in kd_sums:
                value = kd_losses[key]
                if torch.is_tensor(value):
                    value = value.detach().float().item()
                kd_sums[key] += float(value)
        nb_tr_steps += 1
    train_loss = tr_loss / nb_tr_steps

    train_epoch.last_losses = {
        "base_loss": base_loss_total / nb_tr_steps,
        "binary_loss": binary_loss_total / nb_tr_steps,
        "ordinal_loss": ordinal_loss_total / nb_tr_steps,
        "margin_loss": margin_loss_total / nb_tr_steps,
        "rg_gate_loss": rg_gate_loss_total / nb_tr_steps,
        "kd_logit_loss": kd_sums["kd_logit_loss"] / kd_count if kd_count else 0.0,
        "kd_feature_loss": kd_sums["kd_feature_loss"] / kd_count if kd_count else 0.0,
        "kd_relation_loss": kd_sums["kd_relation_loss"] / kd_count if kd_count else 0.0,
        "kd_sign_loss": kd_sums["kd_sign_loss"] / kd_count if kd_count else 0.0,
        "kd_total_loss": kd_sums["kd_total_loss"] / kd_count if kd_count else 0.0,
        "teacher_pred_mean": kd_sums["teacher_pred_mean"] / kd_count if kd_count else "",
        "student_pred_mean": kd_sums["student_pred_mean"] / kd_count if kd_count else "",
        "teacher_student_mae": kd_sums["teacher_student_mae"] / kd_count if kd_count else "",
        "feature_kd_cosine_mean": kd_sums["feature_kd_cosine_mean"] / kd_count if kd_count else "",
        "total_loss": train_loss,
    }
    if rg_weight_count > 0:
        train_epoch.last_rg_weights = (rg_weight_total / rg_weight_count).detach().cpu().tolist()
        print(
            "RG_WEIGHTS epoch:{}, w0_L:{:.4f}, w1_A:{:.4f}, w2_V:{:.4f}, w3_H:{:.4f}".format(
                epoch,
                train_epoch.last_rg_weights[0],
                train_epoch.last_rg_weights[1],
                train_epoch.last_rg_weights[2],
                train_epoch.last_rg_weights[3],
            )
        )
    else:
        train_epoch.last_rg_weights = ["", "", "", ""]
    if rg_alpha_count > 0:
        alpha_mean = rg_alpha_sum / rg_alpha_count
        alpha_var = max(rg_alpha_sumsq / rg_alpha_count - alpha_mean ** 2, 0.0)
        train_epoch.last_rg_alpha_stats = {
            "rg_alpha_mean": alpha_mean,
            "rg_alpha_std": math.sqrt(alpha_var),
            "rg_alpha_min": rg_alpha_min,
            "rg_alpha_max": rg_alpha_max,
        }
        print(
            "RG_ALPHA epoch:{}, mean:{:.4f}, std:{:.4f}, min:{:.4f}, max:{:.4f}, gate_loss:{:.6f}".format(
                epoch,
                train_epoch.last_rg_alpha_stats["rg_alpha_mean"],
                train_epoch.last_rg_alpha_stats["rg_alpha_std"],
                train_epoch.last_rg_alpha_stats["rg_alpha_min"],
                train_epoch.last_rg_alpha_stats["rg_alpha_max"],
                train_epoch.last_losses["rg_gate_loss"],
            )
        )
    else:
        train_epoch.last_rg_alpha_stats = {
            "rg_alpha_mean": "",
            "rg_alpha_std": "",
            "rg_alpha_min": "",
            "rg_alpha_max": "",
        }
    train_epoch.last_gm_stats = {
        "gm_size_L": gm_size_last["gm_size_L"],
        "gm_size_V": gm_size_last["gm_size_V"],
        "gm_size_A": gm_size_last["gm_size_A"],
    }
    for key in [
        "gm_conf_L_mean", "gm_conf_V_mean", "gm_conf_A_mean",
        "gm_gate_L_mean", "gm_gate_V_mean", "gm_gate_A_mean",
        "gm_active_ratio_L", "gm_active_ratio_V", "gm_active_ratio_A",
    ]:
        count = gm_stat_counts.get(key, 0)
        train_epoch.last_gm_stats[key] = gm_stat_sums.get(key, 0.0) / count if count else ""
    if int(args.use_global_memory):
        print(
            "GM_STATS epoch:{}, size_L:{}, size_A:{}, size_V:{}, conf_L:{}, conf_A:{}, conf_V:{}, gate_L:{}, gate_A:{}, gate_V:{}".format(
                epoch,
                train_epoch.last_gm_stats["gm_size_L"],
                train_epoch.last_gm_stats["gm_size_A"],
                train_epoch.last_gm_stats["gm_size_V"],
                train_epoch.last_gm_stats["gm_conf_L_mean"],
                train_epoch.last_gm_stats["gm_conf_A_mean"],
                train_epoch.last_gm_stats["gm_conf_V_mean"],
                train_epoch.last_gm_stats["gm_gate_L_mean"],
                train_epoch.last_gm_stats["gm_gate_A_mean"],
                train_epoch.last_gm_stats["gm_gate_V_mean"],
            )
        )
    if int(args.use_metric_mt):
        print(
            "MT_LOSSES epoch:{}, base_loss:{:.4f}, binary_loss:{:.4f}, ordinal_loss:{:.4f}, margin_loss:{:.4f}, total_loss:{:.4f}".format(
                epoch,
                train_epoch.last_losses["base_loss"],
                train_epoch.last_losses["binary_loss"],
                train_epoch.last_losses["ordinal_loss"],
                train_epoch.last_losses["margin_loss"],
                train_epoch.last_losses["total_loss"],
            )
        )
    if int(getattr(args, "use_kd", 0)):
        print(
            "KD_LOSSES epoch:{}, base_loss:{:.4f}, kd_logit:{:.6f}, kd_feature:{:.6f}, kd_relation:{:.6f}, kd_sign:{:.6f}, kd_total:{:.6f}, total_loss:{:.4f}, teacher_student_mae:{}, feature_cos:{}".format(
                epoch,
                train_epoch.last_losses["base_loss"],
                train_epoch.last_losses["kd_logit_loss"],
                train_epoch.last_losses["kd_feature_loss"],
                train_epoch.last_losses["kd_relation_loss"],
                train_epoch.last_losses["kd_sign_loss"],
                train_epoch.last_losses["kd_total_loss"],
                train_epoch.last_losses["total_loss"],
                train_epoch.last_losses["teacher_student_mae"],
                train_epoch.last_losses["feature_kd_cosine_mean"],
            )
        )
    return tr_loss / nb_tr_steps

def eval_epoch(model: nn.Module, dev_dataloader: DataLoader):
    model.eval()
    dev_loss = 0
    nb_dev_steps = 0
    nums = args.dev_nums
    ps = generate_missing_matrix(nums, 3, missing_rate=args.missing_rate)

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dev_dataloader, desc="Iteration")):
            input_ids, visual, acoustic, input_mask, segment_ids, label_ids, sample_indices = split_batch(batch)
            visual = torch.squeeze(visual, 1)
            acoustic = torch.squeeze(acoustic, 1)
            batch_size = visual.shape[0]
            # ps = generate_missing_matrix(nums, 3, missing_rate=args.missing_rate)
            batch_ps = get_batch_ps(ps, batch_idx, batch_size, sample_indices=sample_indices, split_name="valid")
    
            visual = torch.squeeze(visual, 1)
            acoustic = torch.squeeze(acoustic, 1)
            outputs = model.test(
                input_ids,
                 visual,
                 acoustic,
                 batch_ps,
                token_type_ids=segment_ids,
                attention_mask=input_mask,
            )

            logits_l_p = outputs['logits_l_p']
            logits_a_p = outputs['logits_a_p']
            logits_v_p = outputs['logits_v_p']
            predictions = outputs['predictions']
            info_losses = outputs['info_losses']
            loss_fct = L1Loss()
            loss_task = loss_fct(predictions.view(-1), label_ids.view(-1))
            loss_fc_loss = (loss_fct(logits_l_p.view(-1), label_ids.view(-1)) + loss_fct(logits_a_p.view(-1), label_ids.view(-1)) + loss_fct(logits_v_p.view(-1), label_ids.view(-1))) / 3.0
            loss = loss_task +  0.8*loss_fc_loss + 0.01*info_losses
            
            if args.gradient_accumulation_step > 1:
                loss = loss / args.gradient_accumulation_step

            dev_loss += loss.item()
            nb_dev_steps += 1
    return dev_loss / nb_dev_steps


def mask_diagnostic_info(mask):
    available = np.sum(mask, axis=1)
    return {
        "actual_missing_rate": float(1.0 - np.sum(mask) / (mask.shape[0] * mask.shape[1])),
        "average_available_modalities": float(np.mean(available)),
        "mask_hash": hashlib.sha256(mask.astype(np.int8).tobytes()).hexdigest()[:16],
    }


def test_epoch(model: nn.Module, test_dataloader: DataLoader, nums=None, return_mask_info=False, split_name="test"):
    model.eval()
    preds = []
    labels = []
    nums = args.test_nums if nums is None else nums
    ps = generate_missing_matrix(nums, 3, missing_rate=args.missing_rate)
    if int(args.fixed_eval_mask) and split_name in getattr(args, "fixed_eval_masks", {}):
        diag_info = mask_diagnostic_info(args.fixed_eval_masks[split_name])
    else:
        diag_info = mask_diagnostic_info(ps)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_dataloader, desc="Iteration")):
            input_ids, visual, acoustic, input_mask, segment_ids, label_ids, sample_indices = split_batch(batch)
            visual = torch.squeeze(visual, 1)
            acoustic = torch.squeeze(acoustic, 1)
            batch_size = visual.shape[0]
            
            batch_ps = get_batch_ps(ps, batch_idx, batch_size, sample_indices=sample_indices, split_name=split_name)
            
            outputs = model.test(
                input_ids,
                 visual,
                 acoustic,
                batch_ps,
                token_type_ids=segment_ids,
                attention_mask=input_mask,
                labels=None,
            )

            predictions = outputs['predictions']

            logits = predictions.detach().cpu().numpy()
            label_ids = label_ids.detach().cpu().numpy()
            logits = np.squeeze(logits).tolist()
            label_ids = np.squeeze(label_ids).tolist()
            preds.extend(logits)
            labels.extend(label_ids)

    preds = np.array(preds)
    labels = np.array(labels)

    if return_mask_info:
        return preds, labels, diag_info
    return preds, labels


def multiclass_acc(preds, truths):
    """
    Compute the multiclass accuracy w.r.t. groundtruth

    :param preds: Float array representing the predictions, dimension (N,)
    :param truths: Float/int array representing the groundtruth classes, dimension (N,)
    :return: Classification accuracy
    """
    return np.sum(np.round(preds) == np.round(truths)) / float(len(truths))

def test_score_model(model: nn.Module, test_dataloader: DataLoader, use_zero=False, nums=None, return_mask_info=False, split_name="test"):

    if return_mask_info:
        test_preds, test_truth, mask_info = test_epoch(model, test_dataloader, nums=nums, return_mask_info=True, split_name=split_name)
    else:
        test_preds, test_truth = test_epoch(model, test_dataloader, nums=nums, split_name=split_name)
        mask_info = None
    mae = np.mean(np.absolute(test_preds - test_truth))   # Average L1 distance between preds and truths
    corr = np.corrcoef(test_preds, test_truth)[0][1]
    
    non_zeros = np.array(
        [i for i, e in enumerate(test_truth) if e != 0 or use_zero])

    test_preds_a7 = np.clip(test_preds, a_min=-3., a_max=3.)
    test_truth_a7 = np.clip(test_truth, a_min=-3., a_max=3.)
    mult_a7 = multiclass_acc(test_preds_a7, test_truth_a7)
    
    test_preds_a5 = np.clip(test_preds, a_min=-2., a_max=2.)
    test_truth_a5 = np.clip(test_truth, a_min=-2., a_max=2.)
    mult_a5 = multiclass_acc(test_preds_a5, test_truth_a5)
    binary_truth_o = (test_truth[non_zeros] > 0) # 
    binary_preds_o = (test_preds[non_zeros] > 0) # 
    acc2_non_zero = accuracy_score(binary_truth_o, binary_preds_o)
    f_score_non_zero = f1_score(binary_truth_o, binary_preds_o,  average='weighted')
    

    binary_truth = (test_truth >= 0) # 
    binary_preds = (test_preds >= 0) # 
    acc2 = accuracy_score(binary_truth, binary_preds) # 
    f_score = f1_score(binary_truth, binary_preds, average='weighted')
    f_score_bias = f1_score((test_preds > 0), (test_truth >= 0), average='weighted')

    metrics = (mae, corr, mult_a7, mult_a5, acc2_non_zero, f_score_non_zero, acc2, f_score)
    if return_mask_info:
        return metrics + (mask_info,)
    return metrics#, embedds, mm_labels


def test_score_model_preserve_rng(model: nn.Module, dataloader: DataLoader, use_zero=False, nums=None, split_name="test"):
    np_state = np.random.get_state()
    random_state = random.getstate()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        return test_score_model(model, dataloader, use_zero=use_zero, nums=nums, split_name=split_name)
    finally:
        np.random.set_state(np_state)
        random.setstate(random_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def train(
    model,
    train_dataloader,
    validation_dataloader,
    test_data_loader,
    teacher_model=None,
):
    valid_losses = []
    test_accuracies = []
    f1_scores = []
    # best_loss = 1e8
    best_mae = 1e5

    # early stopping
    patience = 10 
    patience_counter = 0
    best_valid_loss = float('inf')
    best_selected_value = None
    checkpoint_path = ""
    if getattr(args, "kd_stage", "student") == "teacher":
        checkpoint_path = getattr(args, "save_teacher_ckpt_path", "")
    elif int(getattr(args, "use_kd", 0)):
        checkpoint_path = getattr(args, "save_student_ckpt_path", "")
    
    for epoch_i in range(int(args.n_epochs)):
        train_loss = train_epoch(model, train_dataloader, epoch_i, teacher_model=teacher_model)
        valid_loss = eval_epoch(model, validation_dataloader)
        valid_mae, valid_corr, valid_acc7, valid_acc5, valid_acc2_non_zero, valid_f_score_non_zero, valid_acc2, valid_f_score = test_score_model_preserve_rng(
            model, validation_dataloader, nums=args.dev_nums, split_name="valid"
        )
        test_mae, test_corr, test_acc7, test_acc5, test_acc2_non_zero, test_f_score_non_zero, test_acc2, test_f_score= test_score_model(
            model, test_data_loader, nums=args.test_nums, split_name="test"
        )
        valid_metrics = {
            "valid_mae": valid_mae,
            "valid_corr": valid_corr,
            "valid_acc7": valid_acc7,
            "valid_acc5": valid_acc5,
            "valid_acc2_non_zero": valid_acc2_non_zero,
            "valid_f_score_non_zero": valid_f_score_non_zero,
            "valid_acc2": valid_acc2,
            "valid_f_score": valid_f_score,
        }
        test_metrics = {
            "test_mae": test_mae,
            "test_corr": test_corr,
            "test_acc7": test_acc7,
            "test_acc5": test_acc5,
            "test_acc2_non_zero": test_acc2_non_zero,
            "test_f_score_non_zero": test_f_score_non_zero,
            "test_acc2": test_acc2,
            "test_f_score": test_f_score,
        }
        current_selected_value = selected_metric_value(valid_metrics, valid_loss)
        is_best_selected = is_better_selected(current_selected_value, best_selected_value)
        if is_best_selected:
            best_selected_value = current_selected_value
            save_kd_checkpoint(model, checkpoint_path, epoch_i, current_selected_value, valid_loss, valid_metrics, test_metrics)

        print(
            "epoch:{}, train_loss:{:.4f}, valid_loss:{:.4f}, test_acc2:{:.4f}".format(
                epoch_i, train_loss, valid_loss, test_acc2
            )
        )


        print(
            "current mae:{:.4f}, current corr:{:.4f}, acc7:{:.4f}, acc5:{:.4f},acc2_non_zero:{:.4f}, f_score_non_zero:{:.4f}, acc2:{:.4f}, f_score:{:.4f}".format(
                test_mae, test_corr, test_acc7, test_acc5, test_acc2_non_zero, test_f_score_non_zero, test_acc2, test_f_score
            )
        )

        print(
            "CKPT_METRICS epoch:{}, train_loss:{:.4f}, valid_loss:{:.4f}, valid_mae:{:.4f}, valid_corr:{:.4f}, valid_acc7:{:.4f}, valid_acc5:{:.4f}, valid_acc2_non_zero:{:.4f}, valid_f_score_non_zero:{:.4f}, valid_acc2:{:.4f}, valid_f_score:{:.4f}, test_mae:{:.4f}, test_corr:{:.4f}, test_acc7:{:.4f}, test_acc5:{:.4f}, test_acc2_non_zero:{:.4f}, test_f_score_non_zero:{:.4f}, test_acc2:{:.4f}, test_f_score:{:.4f}".format(
                epoch_i, train_loss, valid_loss, valid_mae, valid_corr, valid_acc7, valid_acc5, valid_acc2_non_zero, valid_f_score_non_zero, valid_acc2, valid_f_score, test_mae, test_corr, test_acc7, test_acc5, test_acc2_non_zero, test_f_score_non_zero, test_acc2, test_f_score
            )
        )
        loss_parts = getattr(train_epoch, "last_losses", {})
        rg_weights = getattr(train_epoch, "last_rg_weights", ["", "", "", ""])
        rg_alpha_stats = getattr(train_epoch, "last_rg_alpha_stats", {
            "rg_alpha_mean": "",
            "rg_alpha_std": "",
            "rg_alpha_min": "",
            "rg_alpha_max": "",
        })
        gm_stats = getattr(train_epoch, "last_gm_stats", {
            "gm_size_L": "", "gm_size_V": "", "gm_size_A": "",
            "gm_conf_L_mean": "", "gm_conf_V_mean": "", "gm_conf_A_mean": "",
            "gm_gate_L_mean": "", "gm_gate_V_mean": "", "gm_gate_A_mean": "",
            "gm_active_ratio_L": "", "gm_active_ratio_V": "", "gm_active_ratio_A": "",
        })
        export_epoch_metrics({
            "epoch": epoch_i,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "base_loss": loss_parts.get("base_loss", train_loss),
            "binary_loss": loss_parts.get("binary_loss", 0.0),
            "ordinal_loss": loss_parts.get("ordinal_loss", 0.0),
            "margin_loss": loss_parts.get("margin_loss", 0.0),
            "rg_gate_loss": loss_parts.get("rg_gate_loss", 0.0),
            "total_loss": loss_parts.get("total_loss", train_loss),
            "valid_mae": valid_mae,
            "valid_corr": valid_corr,
            "valid_acc7": valid_acc7,
            "valid_acc5": valid_acc5,
            "valid_acc2_non_zero": valid_acc2_non_zero,
            "valid_f_score_non_zero": valid_f_score_non_zero,
            "valid_acc2": valid_acc2,
            "valid_f_score": valid_f_score,
            "test_mae": test_mae,
            "test_corr": test_corr,
            "test_acc7": test_acc7,
            "test_acc5": test_acc5,
            "test_acc2_non_zero": test_acc2_non_zero,
            "test_f_score_non_zero": test_f_score_non_zero,
            "test_acc2": test_acc2,
            "test_f_score": test_f_score,
            "selected_metric_value": current_selected_value,
            "is_best_by_selected_metric": int(is_best_selected),
            "rg_w_0": rg_weights[0],
            "rg_w_1": rg_weights[1],
            "rg_w_2": rg_weights[2],
            "rg_w_3": rg_weights[3],
            "rg_w_0_mean": rg_weights[0],
            "rg_w_1_mean": rg_weights[1],
            "rg_w_2_mean": rg_weights[2],
            "rg_w_3_mean": rg_weights[3],
            "rg_alpha_mean": rg_alpha_stats["rg_alpha_mean"],
            "rg_alpha_std": rg_alpha_stats["rg_alpha_std"],
            "rg_alpha_min": rg_alpha_stats["rg_alpha_min"],
            "rg_alpha_max": rg_alpha_stats["rg_alpha_max"],
            "gm_size_L": gm_stats["gm_size_L"],
            "gm_size_V": gm_stats["gm_size_V"],
            "gm_size_A": gm_stats["gm_size_A"],
            "gm_conf_L_mean": gm_stats["gm_conf_L_mean"],
            "gm_conf_V_mean": gm_stats["gm_conf_V_mean"],
            "gm_conf_A_mean": gm_stats["gm_conf_A_mean"],
            "gm_gate_L_mean": gm_stats["gm_gate_L_mean"],
            "gm_gate_V_mean": gm_stats["gm_gate_V_mean"],
            "gm_gate_A_mean": gm_stats["gm_gate_A_mean"],
            "gm_active_ratio_L": gm_stats["gm_active_ratio_L"],
            "gm_active_ratio_V": gm_stats["gm_active_ratio_V"],
            "gm_active_ratio_A": gm_stats["gm_active_ratio_A"],
            "kd_logit_loss": loss_parts.get("kd_logit_loss", 0.0),
            "kd_feature_loss": loss_parts.get("kd_feature_loss", 0.0),
            "kd_relation_loss": loss_parts.get("kd_relation_loss", 0.0),
            "kd_sign_loss": loss_parts.get("kd_sign_loss", 0.0),
            "kd_total_loss": loss_parts.get("kd_total_loss", 0.0),
            "teacher_pred_mean": loss_parts.get("teacher_pred_mean", ""),
            "student_pred_mean": loss_parts.get("student_pred_mean", ""),
            "teacher_student_mae": loss_parts.get("teacher_student_mae", ""),
            "feature_kd_cosine_mean": loss_parts.get("feature_kd_cosine_mean", ""),
        })

        if args.diagnostic_repeat_eval_times > 0:
            for repeat_id in range(int(args.diagnostic_repeat_eval_times)):
                repeat_mae, repeat_corr, repeat_acc7, repeat_acc5, repeat_acc2_non_zero, repeat_f_score_non_zero, repeat_acc2, repeat_f_score, repeat_mask_info = test_score_model(
                    model, test_data_loader, nums=args.test_nums, return_mask_info=True, split_name="test"
                )
                print(
                    "REPEAT_EVAL epoch:{}, repeat_id:{}, test_mae:{:.4f}, test_corr:{:.4f}, test_acc7:{:.4f}, test_acc5:{:.4f}, test_acc2_non_zero:{:.4f}, test_f_score_non_zero:{:.4f}, test_acc2:{:.4f}, test_f_score:{:.4f}, actual_missing_rate:{:.4f}, average_available_modalities:{:.4f}, mask_hash:{}".format(
                        epoch_i, repeat_id, repeat_mae, repeat_corr, repeat_acc7, repeat_acc5, repeat_acc2_non_zero, repeat_f_score_non_zero, repeat_acc2, repeat_f_score, repeat_mask_info["actual_missing_rate"], repeat_mask_info["average_available_modalities"], repeat_mask_info["mask_hash"]
                    )
                )


        valid_losses.append(valid_loss)
        test_accuracies.append(test_acc2)
        f1_scores.append(test_f_score_non_zero)

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            patience_counter = 0
            
            best_mae = test_mae
            best_corr = test_corr
            best_acc7 = test_acc7
            best_acc5 = test_acc5
            best_acc2_non_zero = test_acc2_non_zero
            best_f_score_non_zero = test_f_score_non_zero
            best_acc2 = test_acc2
            best_f_score = test_f_score

            print("New best validation loss: {:.4f} ".format(best_valid_loss))
        else:
            patience_counter += 1
            print("Early stopping counter: {}/{}".format(patience_counter, patience))
            
        if patience_counter >= patience:
                print("Early stopping triggered after {} epochs".format(epoch_i + 1))
                break
            
        print(
            "best mae:{:.4f}, current corr:{:.4f}, acc7:{:.4f}, acc5:{:.4f},acc2_non_zero:{:.4f}, f_score_non_zero:{:.4f}, acc2:{:.4f}, f_score:{:.4f}".format(
            best_mae, best_corr, best_acc7, best_acc5, best_acc2_non_zero, best_f_score_non_zero, best_acc2, best_f_score
            )
        )


def main():
    set_random_seed(args.seed)
    start_time = time.time()
    print(args)

    (
        train_data_loader,
        dev_data_loader,
        test_data_loader,
        num_train_optimization_steps,
    ) = set_up_data_loader()

    model = prep_for_training(
        num_train_optimization_steps)
    teacher_model = load_kd_teacher_model()

    train(
        model,
        train_data_loader,
        dev_data_loader,
        test_data_loader,
        teacher_model=teacher_model,
    )
    end_time = time.time()
    print('Cost time of 100 epochs: %s ms' %((end_time - start_time) * 1000))


if __name__ == "__main__":
    main()
