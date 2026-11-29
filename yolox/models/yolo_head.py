#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii Inc. All rights reserved.

import copy
import math
from loguru import logger

import torch
import torch.nn as nn
import torch.nn.functional as F

from yolox.utils import bboxes_iou, cxcywh2xyxy, meshgrid, visualize_assign
from yolox.utils.step_audit import stage

from .losses import IOUloss
from .network_blocks import BaseConv, DWConv


def soft_class_cost(p, gcls, ious):
    """Arm E's SimOTA class cost: sum_k BCE(p_k, t_k) * |t_k - p_k|^2 with the soft target t = one_hot(gt class) *
    IoU (RTMDet-style), for every (image, gt, anchor). p: [B, A, C] probabilities, gcls: [B, G] int64 gt classes,
    ious: [B, G, A]. Non-gt classes (t = 0) contribute -log(1-p) * p^2, the gt class BCE(p_c, IoU) * (IoU - p_c)^2.
    Same -100 log clamp as F.binary_cross_entropy. Returns [B, G, A]."""
    B, A, C = p.shape
    G = gcls.shape[1]
    l1m = torch.clamp(torch.log1p(-p), min=-100)  # log(1-p)
    l0 = torch.clamp(torch.log(p), min=-100)
    neg = -l1m * p * p  # [B, A, C]
    idx = gcls[:, :, None, None].expand(B, G, A, 1)
    pick = lambda x: torch.gather(x[:, None].expand(B, G, A, C), 3, idx)[..., 0]  # noqa: E731
    pc, l1m_c, l0_c = pick(p), pick(l1m), pick(l0)
    bce_c = -(ious * l0_c + (1 - ious) * l1m_c)
    return neg.sum(-1)[:, None, :] + l1m_c * pc * pc + bce_c * (ious - pc) ** 2


class YOLOXHead(nn.Module):
    def __init__(
        self,
        num_classes,
        width=1.0,
        strides=[8, 16, 32],
        in_channels=[256, 512, 1024],
        act="silu",
        depthwise=False,
    ):
        """
        Args:
            act (str): activation type of conv. Defalut value: "silu".
            depthwise (bool): whether apply depthwise conv in conv branch. Defalut value: False.
        """
        super().__init__()

        self.num_classes = num_classes
        self.decode_in_inference = True  # for deploy, set to False

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.stems = nn.ModuleList()
        Conv = DWConv if depthwise else BaseConv

        for i in range(len(in_channels)):
            self.stems.append(
                BaseConv(
                    in_channels=int(in_channels[i] * width),
                    out_channels=int(256 * width),
                    ksize=1,
                    stride=1,
                    act=act,
                )
            )
            self.cls_convs.append(
                nn.Sequential(
                    *[
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            ksize=3,
                            stride=1,
                            act=act,
                        ),
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            ksize=3,
                            stride=1,
                            act=act,
                        ),
                    ]
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    *[
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            ksize=3,
                            stride=1,
                            act=act,
                        ),
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            ksize=3,
                            stride=1,
                            act=act,
                        ),
                    ]
                )
            )
            self.cls_preds.append(
                nn.Conv2d(
                    in_channels=int(256 * width),
                    out_channels=self.num_classes,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            self.reg_preds.append(
                nn.Conv2d(
                    in_channels=int(256 * width),
                    out_channels=4,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            self.obj_preds.append(
                nn.Conv2d(
                    in_channels=int(256 * width),
                    out_channels=1,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )

        self.use_l1 = False
        self.l1_loss = nn.L1Loss(reduction="none")
        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")
        self.iou_loss = IOUloss(reduction="none")
        self.strides = strides
        self.grids = [torch.zeros(1)] * len(in_channels)
        # assignment / loss options (off = upstream YOLOX); set from the exp by Exp.configure_head
        self.tiny_px = 0.0  # C: gts with max(w, h) < tiny_px (input px) get an IoU cost relative to their best
        self.tiny_min_k = 2  #    candidate and at least tiny_min_k positives
        self.soft_cls_cost = False  # E: SimOTA class cost against the IoU-scaled target, weighted by |t - p|^2
        self.qfl_cls = False  # E: class loss = quality focal loss on the IoU-scaled target
        self.qfl_beta = 2.0
        self.qfl_norm = False  # E: rescale QFL so its value equals the plain BCE class loss (base's loss scale)
        # ranking: objectness target = IoU / best IoU among the same gt's positives (one positive per gt gets 1),
        # instead of 1 for every positive, so objectness learns to prefer the best-placed helper
        self.obj_rel_target = False
        # A: NMS-free dual head (enable_dual_head). o2m = the original branch (several positives per gt, NMS at
        # test time); o2o = second 1x1 prediction layers on the same towers, one positive per gt, no NMS.
        self.dual_head = False
        self.progloss = (0.8, 0.2, 0.1, 0.9)  # (o2m, o2o) loss weights at the start, then at the end of training
        self.progress = 0.0  # training progress in [0, 1], set by the trainer every iteration
        self.infer_o2o = True  # eval/inference output from the o2o branch (False: o2m, which needs NMS)
        # TAL: task-aligned assignment (TOOD, arXiv 2108.07755) instead of SimOTA. Candidates = anchor points whose
        # centre lies inside the gt box (with tiny_px > 0, gts smaller than tiny_px get a tiny_px-wide region);
        # positives = the tal_topk candidates with the largest t = s^alpha * IoU^beta, s = the detector's own score
        # for the gt class (obj * cls); an anchor claimed by several gts keeps the one it overlaps most.
        self.tal = False
        self.tal_topk = 13
        self.tal_alpha = 1.0
        self.tal_beta = 6.0
        # TAL joint score: train the score YOLOX ranks by (q = obj * cls) with BCE against TOOD's normalised
        # alignment target t_hat (per gt: t * max IoU / max t over its positives) on every anchor and class, in place
        # of the separate objectness (target 1) and class (target IoU) losses. Inference is unchanged (obj * cls).
        self.tal_joint = False
        # TAL weighted (TOOD-style, with tal_joint): each positive's box (IoU, L1) loss weighted by its t_hat, and the
        # box and joint-score losses normalised by sum(t_hat) instead of the number of positives
        self.tal_weighted = False

    def initialize_biases(self, prior_prob):
        for conv in self.cls_preds:
            b = conv.bias.view(1, -1)
            b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
            conv.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)

        for conv in self.obj_preds:
            b = conv.bias.view(1, -1)
            b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
            conv.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)

    def _forward_dual(self, xin, labels, imgs, raw):
        """A: both branches from the shared towers. Training: SimOTA (o2m) and one-to-one (o2o) losses on the same
        candidates and cost, blended by ProgLoss. Inference: one branch's decoded output (``infer_o2o``)."""
        if raw is None:
            raw = self.raw_outputs(xin)
        n = 5 + self.num_classes
        if not self.training:
            b = 1 if self.infer_o2o else 0
            outputs = []
            for r in raw:
                o = r[:, b * n:(b + 1) * n]
                outputs.append(torch.cat([o[:, :4], o[:, 4:5].sigmoid(), o[:, 5:].sigmoid()], 1))
            self.hw = [x.shape[-2:] for x in outputs]
            outputs = torch.cat([x.flatten(start_dim=2) for x in outputs], dim=2).permute(0, 2, 1)
            return self.decode_outputs(outputs) if self.decode_in_inference else outputs
        outs, origin = ([], []), ([], [])
        xs, ys, st = [], [], []
        for k, (stride, r) in enumerate(zip(self.strides, raw)):
            for b in (0, 1):
                o = r[:, b * n:(b + 1) * n]
                if self.use_l1:
                    reg = o[:, :4]
                    B, _, h, w = reg.shape
                    origin[b].append(reg.reshape(B, 1, 4, h, w).permute(0, 1, 3, 4, 2).reshape(B, -1, 4).clone())
                o, grid, row = self.get_output_and_grid(o, k, stride, r.dtype, r.device)
                outs[b].append(o)
                if b == 0:
                    xs.append(grid[:, :, 0])
                    ys.append(grid[:, :, 1])
                    st.append(row)
        xs, ys, st = (torch.cat(t, 1) for t in (xs, ys, st))
        counts = self.take_host_label_counts(labels.shape[0])  # consumed once, used by both branches
        l_m = self.get_losses(imgs, xs, ys, st, labels, torch.cat(outs[0], 1), origin[0], r.dtype, counts=counts)
        l_o = self.get_losses(imgs, xs, ys, st, labels, torch.cat(outs[1], 1), origin[1], r.dtype, counts=counts,
                              one_to_one=True)
        wm, wo = self.progloss_weights()
        return tuple(wm * a + wo * b for a, b in zip(l_m[:5], l_o[:5])) + (l_m[5],)

    def enable_dual_head(self):
        """A: add the one-to-one branch (copies of the 1x1 prediction layers, same towers). Idempotent. The copies
        are re-initialised from the o2m layers after the checkpoint loads (``init_o2o_from_o2m``) unless the
        checkpoint already carries a trained o2o branch (``o2o_initialized``)."""
        if self.dual_head:
            return
        self.dual_head = True
        self.cls_preds_o2o = copy.deepcopy(self.cls_preds)
        self.reg_preds_o2o = copy.deepcopy(self.reg_preds)
        self.obj_preds_o2o = copy.deepcopy(self.obj_preds)
        p = next(self.cls_preds.parameters())
        self.register_buffer("o2o_initialized", torch.zeros((), dtype=torch.uint8, device=p.device))

    @torch.no_grad()
    def init_o2o_from_o2m(self):
        """Copy the (pretrained / loaded) o2m prediction layers into the o2o branch, once."""
        if not self.dual_head or int(self.o2o_initialized):
            return False
        for src, dst in ((self.cls_preds, self.cls_preds_o2o), (self.reg_preds, self.reg_preds_o2o),
                         (self.obj_preds, self.obj_preds_o2o)):
            dst.load_state_dict(src.state_dict())
        self.o2o_initialized.fill_(1)
        return True

    def progloss_weights(self):
        """ProgLoss: (o2m, o2o) weights moving linearly from progloss[:2] to progloss[2:] over training."""
        t = min(max(float(self.progress), 0.0), 1.0)
        a0, b0, a1, b1 = self.progloss
        return a0 + (a1 - a0) * t, b0 + (b1 - b0) * t

    def raw_outputs(self, xin):
        """Training-mode per-level ``cat([reg, obj, cls], 1)``: the convs only (the CUDA-graph trunk, ``cuda_graphs``).
        With the dual head the o2o branch follows on the channel axis: [B, 2 * (5 + C), H, W]."""
        outs = []
        for k, (cls_conv, reg_conv, x) in enumerate(zip(self.cls_convs, self.reg_convs, xin)):
            x = self.stems[k](x)
            cls_feat = cls_conv(x)
            reg_feat = reg_conv(x)
            parts = [self.reg_preds[k](reg_feat), self.obj_preds[k](reg_feat), self.cls_preds[k](cls_feat)]
            if self.dual_head:
                parts += [self.reg_preds_o2o[k](reg_feat), self.obj_preds_o2o[k](reg_feat),
                          self.cls_preds_o2o[k](cls_feat)]
            outs.append(torch.cat(parts, 1))
        return outs

    def forward(self, xin, labels=None, imgs=None, raw=None):
        """``raw``: per-level outputs of ``raw_outputs`` already computed (training only; ``xin`` then only gives the
        dtype and device, and is ``raw`` itself)."""
        if self.dual_head:
            return self._forward_dual(xin, labels, imgs, raw)
        outputs = []
        origin_preds = []
        x_shifts = []
        y_shifts = []
        expanded_strides = []

        for k, (cls_conv, reg_conv, stride_this_level, x) in enumerate(
            zip(self.cls_convs, self.reg_convs, self.strides, xin)
        ):
            if raw is not None:
                output = raw[k]
                reg_output = output[:, :4].contiguous() if self.use_l1 else None  # == the reg_preds output
            else:
                x = self.stems[k](x)
                cls_x = x
                reg_x = x

                cls_feat = cls_conv(cls_x)
                cls_output = self.cls_preds[k](cls_feat)

                reg_feat = reg_conv(reg_x)
                reg_output = self.reg_preds[k](reg_feat)
                obj_output = self.obj_preds[k](reg_feat)

            if self.training:
                if raw is None:
                    output = torch.cat([reg_output, obj_output, cls_output], 1)
                output, grid, stride_row = self.get_output_and_grid(
                    output, k, stride_this_level, xin[0].dtype, xin[0].device
                )
                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])
                expanded_strides.append(stride_row)
                if self.use_l1:
                    batch_size = reg_output.shape[0]
                    hsize, wsize = reg_output.shape[-2:]
                    reg_output = reg_output.view(
                        batch_size, 1, 4, hsize, wsize
                    )
                    reg_output = reg_output.permute(0, 1, 3, 4, 2).reshape(
                        batch_size, -1, 4
                    )
                    origin_preds.append(reg_output.clone())

            else:
                output = torch.cat(
                    [reg_output, obj_output.sigmoid(), cls_output.sigmoid()], 1
                )

            outputs.append(output)

        if self.training:
            return self.get_losses(
                imgs,
                x_shifts,
                y_shifts,
                expanded_strides,
                labels,
                torch.cat(outputs, 1),
                origin_preds,
                dtype=xin[0].dtype,
            )
        else:
            self.hw = [x.shape[-2:] for x in outputs]
            # [batch, n_anchors_all, 85]
            outputs = torch.cat(
                [x.flatten(start_dim=2) for x in outputs], dim=2
            ).permute(0, 2, 1)
            if self.decode_in_inference:
                return self.decode_outputs(outputs)
            else:
                return outputs

    def _device_grid(self, key, hsize, wsize, stride, dtype, device):
        """Grid [1, H*W, 2] (x, y) and stride row [1, H*W] built directly on ``device`` (no host-to-device copy),
        cached per (key, H, W, stride, dtype, device) so multiscale sizes are built once each. Same values as
        upstream's CPU-built grids: small integers, exactly representable in every float dtype."""
        cache = self.__dict__.setdefault("_nosync_cache", {})
        ck = (key, hsize, wsize, stride, dtype, device)
        hit = cache.get(ck)
        if hit is None:
            if len(cache) >= 256:  # bound it (11 multiscale sizes x 3 levels in practice)
                cache.clear()
            yv, xv = meshgrid([torch.arange(hsize, device=device), torch.arange(wsize, device=device)])
            grid = torch.stack((xv, yv), 2).view(1, hsize * wsize, 2).to(dtype)
            row = torch.full((1, hsize * wsize), stride, dtype=dtype, device=device)
            hit = cache[ck] = (grid, row)
        return hit

    def get_output_and_grid(self, output, k, stride, dtype, device):
        """Decode one level's training output in place: [B, C, H, W] -> [B, H*W, C] with boxes in pixels. Returns
        (output, grid [1, H*W, 2], stride row [1, H*W]); grid and stride row come from the device cache."""
        batch_size = output.shape[0]
        n_ch = 5 + self.num_classes
        hsize, wsize = output.shape[-2:]
        grid, row = self._device_grid(("train", k), hsize, wsize, stride, dtype, device)
        self.grids[k] = grid.view(1, 1, hsize, wsize, 2)
        output = output.view(batch_size, 1, n_ch, hsize, wsize)
        output = output.permute(0, 1, 3, 4, 2).reshape(
            batch_size, hsize * wsize, -1
        )
        output[..., :2] = (output[..., :2] + grid) * stride
        output[..., 2:4] = torch.exp(output[..., 2:4]) * stride
        return output, grid, row

    def decode_outputs(self, outputs, dtype=None):
        """Inference decode of [B, A, 5 + C] raw outputs. ``dtype`` is accepted for upstream callers
        (tools/eval.py, tools/demo.py pass ``outputs.type()``) and ignored: the grids follow ``outputs``."""
        dtype, device = outputs.dtype, outputs.device
        grids = []
        strides = []
        for k, ((hsize, wsize), stride) in enumerate(zip(self.hw, self.strides)):
            grid, row = self._device_grid(("decode", k), int(hsize), int(wsize), stride, dtype, device)
            grids.append(grid)
            strides.append(row.unsqueeze(-1))
        grids = torch.cat(grids, dim=1)
        strides = torch.cat(strides, dim=1)

        outputs = torch.cat([
            (outputs[..., 0:2] + grids) * strides,
            torch.exp(outputs[..., 2:4]) * strides,
            outputs[..., 4:]
        ], dim=-1)
        return outputs

    def get_losses(
        self,
        imgs,
        x_shifts,
        y_shifts,
        expanded_strides,
        labels,
        outputs,
        origin_preds,
        dtype,
        counts="take",
        one_to_one=False,
    ):
        """``counts``: host label counts, or "take" to consume the ones the trainer set (the dual head takes them
        once and passes them to both branches). ``one_to_one``: one positive per gt (arm A's second branch)."""
        bbox_preds = outputs[:, :, :4]  # [batch, n_anchors_all, 4]
        obj_preds = outputs[:, :, 4:5]  # [batch, n_anchors_all, 1]
        cls_preds = outputs[:, :, 5:]  # [batch, n_anchors_all, n_cls]

        # calculate targets
        nlabel = (labels.sum(dim=2) > 0).sum(dim=1)  # number of objects

        if isinstance(x_shifts, (list, tuple)):
            x_shifts = torch.cat(x_shifts, 1)  # [1, n_anchors_all]
            y_shifts = torch.cat(y_shifts, 1)  # [1, n_anchors_all]
            expanded_strides = torch.cat(expanded_strides, 1)
        if self.use_l1 and isinstance(origin_preds, (list, tuple)):
            origin_preds = torch.cat(origin_preds, 1)
        if isinstance(counts, str):
            counts = self.take_host_label_counts(labels.shape[0])

        with stage("head_targets"):  # SimOTA assignment, the whole batch at once
            (cls_targets, reg_targets, obj_targets, fg, l1_targets, num_fg,
             num_gts) = self.get_targets_batched(
                labels, nlabel, bbox_preds, obj_preds, cls_preds, expanded_strides, x_shifts, y_shifts, dtype,
                counts=counts, one_to_one=one_to_one)

        # Losses summed over every anchor with the positive mask (upstream gathers the positives first; the sums
        # differ only in order). Non-positive rows contribute exactly 0 to the loss and to every gradient: their IoU
        # inputs are replaced by a unit box rather than multiplied by 0, so a non-finite prediction on a background
        # anchor cannot turn the sum into NaN. No host sync, no data-dependent shape.
        with stage("head_loss"):
            fgf = fg.to(cls_targets.dtype)
            fg4 = fg[:, None]
            nfg = num_fg.clamp(min=1).to(torch.float32)
            unit = reg_targets.new_ones(())
            pred = torch.where(fg4, bbox_preds.reshape(-1, 4), unit.to(bbox_preds.dtype))
            tgt = torch.where(fg4, reg_targets, unit)
            # per-positive box weights and the normaliser: 1 and num_fg, or (tal_weighted) t_hat and sum(t_hat)
            wbox, norm = fgf, nfg
            if self.tal and self.tal_joint and self.tal_weighted:
                wbox = cls_targets.sum(-1).to(fgf.dtype)  # t_hat of each positive (0 elsewhere)
                norm = wbox.float().sum().clamp(min=1.0)
            loss_iou = (self.iou_loss(pred, tgt) * wbox).sum() / norm
            cls_logits = cls_preds.reshape(-1, self.num_classes)
            if self.tal and self.tal_joint:
                # joint score q = sigmoid(obj) * sigmoid(cls) vs the alignment target (0 on every negative), BCE in
                # log space on every anchor and class; replaces the objectness and class losses
                with torch.amp.autocast("cuda", enabled=False):
                    logq = F.logsigmoid(obj_preds.reshape(-1, 1).float()) + F.logsigmoid(cls_logits.float())
                    log1mq = torch.log1p(-logq.exp().clamp(max=1.0 - 1e-6))
                    tq = cls_targets.float()
                    loss_cls = -(tq * logq.clamp(min=-100) + (1.0 - tq) * log1mq).sum() / norm
                loss_obj = loss_cls.new_zeros(())
            else:
                loss_obj = (self.bcewithlog_loss(obj_preds.reshape(-1, 1), obj_targets)).sum() / nfg
                loss_cls = self.bcewithlog_loss(cls_logits, cls_targets)
                if self.qfl_cls:  # E: quality focal loss, BCE * |t - sigmoid(logit)|^beta (GFL, arXiv 2006.04388)
                    m = (cls_targets - cls_logits.float().sigmoid()).abs().pow(self.qfl_beta)
                    if self.qfl_norm:  # rescale so the loss value equals plain BCE's (base scale), QFL's weighting kept
                        bce = (loss_cls.detach().float() * fgf[:, None]).sum()
                        m = m * (bce / (loss_cls.detach().float() * m.detach() * fgf[:, None]).sum().clamp(min=1e-12))
                    loss_cls = loss_cls * m
                loss_cls = (loss_cls * fgf[:, None]).sum() / nfg
            if self.use_l1:
                opred = origin_preds.reshape(-1, 4)
                loss_l1 = (self.l1_loss(opred, torch.where(fg4, l1_targets, opred.detach()))
                           * wbox[:, None]).sum() / norm
            else:
                loss_l1 = 0.0
            reg_weight = 5.0
            loss = reg_weight * loss_iou + loss_obj + loss_cls + loss_l1
        return (loss, reg_weight * loss_iou, loss_obj, loss_cls, loss_l1, nfg / max(num_gts, 1))

    def take_host_label_counts(self, batch_size):
        """The per-image label counts the trainer computed from the CPU targets (``perf.set_label_counts``, flag
        ``host_label_counts``), consumed once so a stale list can never be applied to a later batch. Returns None
        (SimOTA then counts on the device: one host sync) when none were provided, e.g. a caller that drives the
        model directly; a wrong-length list is a caller bug and raises."""
        counts = getattr(self, "host_label_counts", None)
        self.host_label_counts = None
        if counts is None:
            return None
        if len(counts) != batch_size:
            raise ValueError(f"perf host_label_counts: {len(counts)} host label counts for a batch of {batch_size}")
        return counts

    @torch.no_grad()
    def get_targets_batched(self, labels, nlabel, bbox_preds, obj_preds, cls_preds, expanded_strides,
                            x_shifts, y_shifts, dtype, counts=None, one_to_one=False):
        """SimOTA for the whole batch at once.

        Same element-wise maths as upstream's per-image ``get_assignments`` / ``simota_matching``, with ground
        truths padded to the batch maximum and every anchor kept (non-candidates masked) instead of a Python loop
        per image and per ground truth. Returns targets for every anchor (image-major, anchor order) and the
        positive mask; rows of non-positive anchors hold arbitrary finite values. ``num_fg`` stays on the device.
        The only host sync is ``nlabel.tolist()``, and only when ``counts`` (host label counts) is None.
        """
        B, A = bbox_preds.shape[:2]
        C = self.num_classes
        dev = bbox_preds.device
        if counts is None:
            counts = nlabel.tolist()  # host sync 1 (host_label_counts passes the host list instead)
        num_gts = float(sum(counts))
        G = max(counts) if counts else 0
        if G == 0:
            z = bbox_preds.new_zeros
            fg = torch.zeros(B * A, dtype=torch.bool, device=dev)
            return (z((B * A, C)), z((B * A, 4)), z((B * A, 1)).to(dtype), fg, z((B * A, 4)), fg.sum(), num_gts)

        gt = labels[:, :G]  # [B, G, 5] = cls, cx, cy, w, h (valid rows first)
        valid = torch.arange(G, device=dev)[None, :] < nlabel[:, None]  # [B, G]
        gt_boxes = gt[..., 1:5]
        gt_classes = gt[..., 0]

        # geometry constraint (get_geometry_constraint), per anchor and gt
        strides = expanded_strides[0]  # [A]
        xc = ((x_shifts[0] + 0.5) * strides).unsqueeze(0)  # [1, A]
        yc = ((y_shifts[0] + 0.5) * strides).unsqueeze(0)
        center_dist = strides.unsqueeze(0) * 1.5
        gl = gt_boxes[..., 0:1] - center_dist  # [B, G, A]
        gr = gt_boxes[..., 0:1] + center_dist
        gtp = gt_boxes[..., 1:2] - center_dist
        gb = gt_boxes[..., 1:2] + center_dist
        center_deltas = torch.stack([xc - gl, yc - gtp, gr - xc, gb - yc], 3)
        is_in_centers = (center_deltas.min(dim=-1).values > 0.0) & valid[..., None]  # [B, G, A]
        del center_deltas, gl, gr, gtp, gb
        cand = is_in_centers.any(dim=1)  # [B, A]  == fg_mask before matching

        # pairwise IoU (bboxes_iou, xyxy=False), same ops broadcast over [B, G, A]
        a = gt_boxes[:, :, None, :]
        b = bbox_preds[:, None, :, :]
        tl = torch.max(a[..., :2] - a[..., 2:] / 2, b[..., :2] - b[..., 2:] / 2)
        br = torch.min(a[..., :2] + a[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2)
        area_a = torch.prod(a[..., 2:], -1)
        area_b = torch.prod(b[..., 2:], -1)
        en = (tl < br).to(tl.dtype).prod(dim=-1)
        area_i = torch.prod(br - tl, -1) * en
        ious = area_i / (area_a + area_b - area_i)  # [B, G, A]
        del tl, br, en, area_i, area_a, area_b
        if self.tal:
            return self._tal_targets(ious, valid, gt_boxes, gt_classes, xc, yc, obj_preds, cls_preds, bbox_preds,
                                     strides, x_shifts, y_shifts, dtype, num_gts, one_to_one)
        keep = cand[:, None, :] & valid[..., None]
        ious = torch.where(keep, ious, ious.new_zeros(()))
        tiny = None
        if self.tiny_px > 0:  # C: price tiny gts' candidates relative to their best one (their IoUs are all low)
            tiny = (gt_boxes[..., 2:4].max(dim=-1).values < self.tiny_px) & valid  # [B, G]
            best = ious.max(dim=2, keepdim=True).values.clamp(min=1e-8)
            ious_loss = -torch.log(torch.where(tiny[..., None], ious / best, ious) + 1e-8)
        else:
            ious_loss = -torch.log(ious + 1e-8)

        # class cost
        with torch.amp.autocast("cuda", enabled=False):
            p = (cls_preds.float().sigmoid() * obj_preds.float().sigmoid()).sqrt()  # [B, A, C]
            gcls = gt_classes.to(torch.int64).clamp(0, C - 1)
            # BCE summed over classes with a one-hot target = sum_k -log(1-p_k) + log(1-p_c) - log(p_c), with the
            # same -100 clamp as F.binary_cross_entropy
            l1m = torch.clamp(torch.log1p(-p), min=-100)  # log(1-p)
            l0 = torch.clamp(torch.log(p), min=-100)
            base = -l1m.sum(-1)  # [B, A]
            idx = gcls[:, :, None].expand(B, G, A)
            pick1 = torch.gather(l1m[:, None].expand(B, G, A, C), 3, idx[..., None])[..., 0]
            pick0 = torch.gather(l0[:, None].expand(B, G, A, C), 3, idx[..., None])[..., 0]
            cls_cost = base[:, None, :] + pick1 - pick0
            if self.soft_cls_cost:
                cls_cost = soft_class_cost(p, gcls, ious.float())
            del p

        cost = cls_cost + 3.0 * ious_loss + float(1e6) * (~is_in_centers)
        cost = torch.where(keep, cost, cost.new_full((), float("inf")))  # non-candidates and padded gts never match
        del cls_cost, ious_loss

        if one_to_one:
            # A (dual head): exactly one positive per gt, the cheapest candidate under the same cost (consistent
            # matching, YOLOv10 / YOLO26); gts without a finite-cost candidate get none
            best_a = cost.argmin(dim=2)  # [B, G]
            ok = valid & torch.isfinite(torch.gather(cost, 2, best_a[..., None])[..., 0])
            matching = torch.zeros((B, G, A), dtype=torch.uint8, device=dev)
            matching.scatter_(2, best_a[..., None], ok[..., None].to(torch.uint8))
            return self._targets_from_matching(matching, cost, ious, gt_boxes, gt_classes, bbox_preds, strides,
                                               x_shifts, y_shifts, dtype, num_gts)

        # dynamic k (simota_matching)
        n_candidate_k = min(10, A)
        topk_ious, _ = torch.topk(ious, n_candidate_k, dim=2)
        dynamic_ks = torch.clamp(topk_ious.sum(2).int(), min=1) * valid  # [B, G]
        if tiny is not None:  # C: at least tiny_min_k positives for tiny gts (never more than they have candidates)
            dynamic_ks = torch.where(tiny, dynamic_ks.clamp(min=self.tiny_min_k), dynamic_ks)
        kmax = n_candidate_k  # dynamic_k <= n_candidate_k (sum of <= 10 IoUs <= 10); ranks >= dynamic_k are masked
        _, pos = torch.topk(cost, kmax, dim=2, largest=False)  # [B, G, kmax]
        rank_ok = torch.arange(kmax, device=dev)[None, None, :] < dynamic_ks[..., None]
        if tiny is not None:  # a raised k can exceed a gt's candidates: never pick a non-candidate (inf cost)
            rank_ok &= torch.isfinite(torch.gather(cost, 2, pos))
        matching = torch.zeros((B, G, A), dtype=torch.uint8, device=dev)
        matching.scatter_(2, pos, rank_ok.to(torch.uint8))
        return self._targets_from_matching(matching, cost, ious, gt_boxes, gt_classes, bbox_preds, strides,
                                           x_shifts, y_shifts, dtype, num_gts)

    def _tal_targets(self, ious, valid, gt_boxes, gt_classes, xc, yc, obj_preds, cls_preds, bbox_preds, strides,
                     x_shifts, y_shifts, dtype, num_gts, one_to_one):
        """Task-aligned assignment for the whole batch (see ``self.tal``). ``ious``: [B, G, A] unmasked pairwise IoU
        of every gt with every predicted box. One positive per gt (the largest t) when ``one_to_one``."""
        B, G, A = ious.shape
        C = self.num_classes
        dev = ious.device
        half = gt_boxes[..., 2:4] / 2  # [B, G, 2]
        if self.tiny_px > 0:  # STAL-style: tiny gts get a candidate region at least tiny_px wide
            half = half.clamp(min=self.tiny_px / 2)
        dx = (xc - gt_boxes[..., 0:1]).abs()  # [B, G, A]
        dy = (yc - gt_boxes[..., 1:2]).abs()
        inside = (dx < half[..., 0:1]) & (dy < half[..., 1:2]) & valid[..., None]  # [B, G, A]
        del dx, dy
        with torch.amp.autocast("cuda", enabled=False):
            gcls = gt_classes.to(torch.int64).clamp(0, C - 1)  # [B, G]
            s_all = cls_preds.float().sigmoid() * obj_preds.float().sigmoid()  # [B, A, C]
            s = torch.gather(s_all.permute(0, 2, 1), 1, gcls[..., None].expand(B, G, A))  # [B, G, A]
            del s_all
            u = ious.float().clamp(min=0.0)
            t = s.pow(self.tal_alpha) * u.pow(self.tal_beta)
            t = torch.where(inside, t, t.new_zeros(()))
            del s
            k = 1 if one_to_one else min(int(self.tal_topk), A)
            # rank candidates by t; non-candidates sort below every candidate (t >= 0 for candidates)
            _, pos = torch.topk(torch.where(inside, t, t.new_full((), -1.0)), k, dim=2)  # [B, G, k]
            ok = torch.gather(inside, 2, pos)  # fewer than k candidates -> the extra picks are dropped
            matching = torch.zeros((B, G, A), dtype=torch.uint8, device=dev)
            matching.scatter_(2, pos, ok.to(torch.uint8))
            # an anchor claimed by several gts keeps the gt it overlaps most (cost = -IoU over its claimants)
            cost = torch.where(matching.bool(), -u, u.new_full((), float("inf")))
            claims = matching.sum(1)  # [B, A]
            best = F.one_hot(cost.argmin(dim=1), G).permute(0, 2, 1).to(torch.uint8)
            matching = torch.where((claims > 1)[:, None, :], best, matching)
            # normalised alignment target (TOOD): per gt, t * (max IoU) / (max t) over the gt's positives
            m = matching.bool()
            t_pos = torch.where(m, t, t.new_zeros(()))
            u_pos = torch.where(m, u, u.new_zeros(()))
            t_hat = t_pos * (u_pos.amax(2, keepdim=True) / t_pos.amax(2, keepdim=True).clamp(min=1e-12))
            t_hat = t_hat.sum(1)  # [B, A], each positive anchor has exactly one gt now
        out = list(self._targets_from_matching(matching, cost, ious, gt_boxes, gt_classes, bbox_preds, strides,
                                               x_shifts, y_shifts, dtype, num_gts))
        if self.tal_joint:  # class targets carry the alignment quality instead of the IoU
            fg = matching.sum(1) > 0
            onehot = F.one_hot(torch.gather(gcls, 1, matching.argmax(dim=1)), C)  # [B, A, C]
            out[0] = (onehot * (t_hat * fg).unsqueeze(-1)).reshape(B * A, C).to(out[0].dtype)
        return tuple(out)

    def _targets_from_matching(self, matching, cost, ious, gt_boxes, gt_classes, bbox_preds, strides, x_shifts,
                               y_shifts, dtype, num_gts):
        """Resolve anchors claimed by several gts (keep the cheapest) and build the per-anchor targets."""
        B, G, A = matching.shape
        C = self.num_classes
        dev = matching.device
        # one anchor matched to several gts -> keep the cheapest gt
        anchor_matching_gt = matching.sum(1)  # [B, A]
        multiple = anchor_matching_gt > 1
        cost_argmin = cost.argmin(dim=1)  # [B, A]
        best = F.one_hot(cost_argmin, G).permute(0, 2, 1).to(torch.uint8)  # [B, G, A]
        matching = torch.where(multiple[:, None, :], best, matching)
        fg = anchor_matching_gt > 0  # [B, A]

        fg_flat = fg.reshape(-1)
        matched_gt_inds = matching.argmax(dim=1)  # [B, A]
        pred_ious = (matching * ious).sum(1)  # [B, A]
        # targets for every anchor (image-major, the order of fg_flat), gathered with the matched gt index; rows
        # of non-positive anchors hold arbitrary finite values and are masked out in get_losses. No nonzero(),
        # so no host sync and no data-dependent shape; num_fg stays a device tensor.
        bidx = torch.arange(B, device=dev)[:, None].expand(B, A)
        gt_matched_classes = gt_classes[bidx, matched_gt_inds]  # [B, A]
        cls_targets = F.one_hot(gt_matched_classes.to(torch.int64).clamp(0, C - 1), C) * \
            (pred_ious * fg).unsqueeze(-1)
        cls_targets = cls_targets.reshape(B * A, C)
        reg_targets = gt_boxes[bidx, matched_gt_inds].reshape(B * A, 4)
        if self.obj_rel_target:
            pos_iou = torch.where(fg, pred_ious, pred_ious.new_zeros(()))
            gmax = pos_iou.new_zeros((B, G)).scatter_reduce(1, matched_gt_inds, pos_iou, "amax", include_self=True)
            rel = pos_iou / gmax.gather(1, matched_gt_inds).clamp(min=1e-6)  # 1 for each gt's best positive
            obj_targets = rel.reshape(-1, 1).to(dtype)
        else:
            obj_targets = fg_flat.unsqueeze(-1).to(dtype)
        l1_targets = None
        if self.use_l1:
            # padded gts (zero boxes) only ever land on non-positive rows; clamp keeps their log finite
            safe = torch.where(fg_flat[:, None], reg_targets, reg_targets.new_ones(()))
            l1_targets = self.get_l1_target(
                bbox_preds.new_zeros((B * A, 4)),
                safe,
                strides.repeat(B),
                x_shifts=x_shifts[0].repeat(B),
                y_shifts=y_shifts[0].repeat(B),
            )
        return cls_targets, reg_targets, obj_targets, fg_flat, l1_targets, fg_flat.sum(), num_gts

    def get_l1_target(self, l1_target, gt, stride, x_shifts, y_shifts, eps=1e-8):
        l1_target[:, 0] = gt[:, 0] / stride - x_shifts
        l1_target[:, 1] = gt[:, 1] / stride - y_shifts
        l1_target[:, 2] = torch.log(gt[:, 2] / stride + eps)
        l1_target[:, 3] = torch.log(gt[:, 3] / stride + eps)
        return l1_target

    @torch.no_grad()
    def get_assignments(
        self,
        batch_idx,
        num_gt,
        gt_bboxes_per_image,
        gt_classes,
        bboxes_preds_per_image,
        expanded_strides,
        x_shifts,
        y_shifts,
        cls_preds,
        obj_preds,
        mode="gpu",
    ):

        if mode == "cpu":
            logger.warning("Using CPU for the current batch due to memory constraints")
            gt_bboxes_per_image = gt_bboxes_per_image.cpu().float()
            bboxes_preds_per_image = bboxes_preds_per_image.cpu().float()
            gt_classes = gt_classes.cpu().float()
            expanded_strides = expanded_strides.cpu().float()
            x_shifts = x_shifts.cpu()
            y_shifts = y_shifts.cpu()

        fg_mask, geometry_relation = self.get_geometry_constraint(
            gt_bboxes_per_image,
            expanded_strides,
            x_shifts,
            y_shifts,
        )

        bboxes_preds_per_image = bboxes_preds_per_image[fg_mask]
        cls_preds_ = cls_preds[batch_idx][fg_mask]
        obj_preds_ = obj_preds[batch_idx][fg_mask]
        num_in_boxes_anchor = bboxes_preds_per_image.shape[0]

        if mode == "cpu":
            gt_bboxes_per_image = gt_bboxes_per_image.cpu()
            bboxes_preds_per_image = bboxes_preds_per_image.cpu()

        pair_wise_ious = bboxes_iou(gt_bboxes_per_image, bboxes_preds_per_image, False)

        gt_cls_per_image = (
            F.one_hot(gt_classes.to(torch.int64), self.num_classes)
            .float()
        )
        pair_wise_ious_loss = -torch.log(pair_wise_ious + 1e-8)

        if mode == "cpu":
            cls_preds_, obj_preds_ = cls_preds_.cpu(), obj_preds_.cpu()

        with torch.amp.autocast("cuda", enabled=False):
            cls_preds_ = (
                cls_preds_.float().sigmoid_() * obj_preds_.float().sigmoid_()
            ).sqrt()
            pair_wise_cls_loss = F.binary_cross_entropy(
                cls_preds_.unsqueeze(0).repeat(num_gt, 1, 1),
                gt_cls_per_image.unsqueeze(1).repeat(1, num_in_boxes_anchor, 1),
                reduction="none"
            ).sum(-1)
        del cls_preds_

        cost = (
            pair_wise_cls_loss
            + 3.0 * pair_wise_ious_loss
            + float(1e6) * (~geometry_relation)
        )

        (
            num_fg,
            gt_matched_classes,
            pred_ious_this_matching,
            matched_gt_inds,
        ) = self.simota_matching(cost, pair_wise_ious, gt_classes, num_gt, fg_mask)
        del pair_wise_cls_loss, cost, pair_wise_ious, pair_wise_ious_loss

        if mode == "cpu":
            gt_matched_classes = gt_matched_classes.cuda()
            fg_mask = fg_mask.cuda()
            pred_ious_this_matching = pred_ious_this_matching.cuda()
            matched_gt_inds = matched_gt_inds.cuda()

        return (
            gt_matched_classes,
            fg_mask,
            pred_ious_this_matching,
            matched_gt_inds,
            num_fg,
        )

    def get_geometry_constraint(
        self, gt_bboxes_per_image, expanded_strides, x_shifts, y_shifts,
    ):
        """
        Calculate whether the center of an object is located in a fixed range of
        an anchor. This is used to avert inappropriate matching. It can also reduce
        the number of candidate anchors so that the GPU memory is saved.
        """
        expanded_strides_per_image = expanded_strides[0]
        x_centers_per_image = ((x_shifts[0] + 0.5) * expanded_strides_per_image).unsqueeze(0)
        y_centers_per_image = ((y_shifts[0] + 0.5) * expanded_strides_per_image).unsqueeze(0)

        # in fixed center
        center_radius = 1.5
        center_dist = expanded_strides_per_image.unsqueeze(0) * center_radius
        gt_bboxes_per_image_l = (gt_bboxes_per_image[:, 0:1]) - center_dist
        gt_bboxes_per_image_r = (gt_bboxes_per_image[:, 0:1]) + center_dist
        gt_bboxes_per_image_t = (gt_bboxes_per_image[:, 1:2]) - center_dist
        gt_bboxes_per_image_b = (gt_bboxes_per_image[:, 1:2]) + center_dist

        c_l = x_centers_per_image - gt_bboxes_per_image_l
        c_r = gt_bboxes_per_image_r - x_centers_per_image
        c_t = y_centers_per_image - gt_bboxes_per_image_t
        c_b = gt_bboxes_per_image_b - y_centers_per_image
        center_deltas = torch.stack([c_l, c_t, c_r, c_b], 2)
        is_in_centers = center_deltas.min(dim=-1).values > 0.0
        anchor_filter = is_in_centers.sum(dim=0) > 0
        geometry_relation = is_in_centers[:, anchor_filter]

        return anchor_filter, geometry_relation

    def simota_matching(self, cost, pair_wise_ious, gt_classes, num_gt, fg_mask):
        matching_matrix = torch.zeros_like(cost, dtype=torch.uint8)

        n_candidate_k = min(10, pair_wise_ious.size(1))
        topk_ious, _ = torch.topk(pair_wise_ious, n_candidate_k, dim=1)
        dynamic_ks = torch.clamp(topk_ious.sum(1).int(), min=1)
        for gt_idx in range(num_gt):
            _, pos_idx = torch.topk(
                cost[gt_idx], k=dynamic_ks[gt_idx], largest=False
            )
            matching_matrix[gt_idx][pos_idx] = 1

        del topk_ious, dynamic_ks, pos_idx

        anchor_matching_gt = matching_matrix.sum(0)
        # deal with the case that one anchor matches multiple ground-truths
        if anchor_matching_gt.max() > 1:
            multiple_match_mask = anchor_matching_gt > 1
            _, cost_argmin = torch.min(cost[:, multiple_match_mask], dim=0)
            matching_matrix[:, multiple_match_mask] *= 0
            matching_matrix[cost_argmin, multiple_match_mask] = 1
        fg_mask_inboxes = anchor_matching_gt > 0
        num_fg = fg_mask_inboxes.sum().item()

        fg_mask[fg_mask.clone()] = fg_mask_inboxes

        matched_gt_inds = matching_matrix[:, fg_mask_inboxes].argmax(0)
        gt_matched_classes = gt_classes[matched_gt_inds]

        pred_ious_this_matching = (matching_matrix * pair_wise_ious).sum(0)[
            fg_mask_inboxes
        ]
        return num_fg, gt_matched_classes, pred_ious_this_matching, matched_gt_inds

    def visualize_assign_result(self, xin, labels=None, imgs=None, save_prefix="assign_vis_"):
        # original forward logic
        outputs, x_shifts, y_shifts, expanded_strides = [], [], [], []
        # TODO: use forward logic here.

        for k, (cls_conv, reg_conv, stride_this_level, x) in enumerate(
            zip(self.cls_convs, self.reg_convs, self.strides, xin)
        ):
            x = self.stems[k](x)
            cls_x = x
            reg_x = x

            cls_feat = cls_conv(cls_x)
            cls_output = self.cls_preds[k](cls_feat)
            reg_feat = reg_conv(reg_x)
            reg_output = self.reg_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)

            output = torch.cat([reg_output, obj_output, cls_output], 1)
            output, grid, stride_row = self.get_output_and_grid(
                output, k, stride_this_level, xin[0].dtype, xin[0].device
            )
            x_shifts.append(grid[:, :, 0])
            y_shifts.append(grid[:, :, 1])
            expanded_strides.append(stride_row)
            outputs.append(output)

        outputs = torch.cat(outputs, 1)
        bbox_preds = outputs[:, :, :4]  # [batch, n_anchors_all, 4]
        obj_preds = outputs[:, :, 4:5]  # [batch, n_anchors_all, 1]
        cls_preds = outputs[:, :, 5:]  # [batch, n_anchors_all, n_cls]

        # calculate targets
        total_num_anchors = outputs.shape[1]
        x_shifts = torch.cat(x_shifts, 1)  # [1, n_anchors_all]
        y_shifts = torch.cat(y_shifts, 1)  # [1, n_anchors_all]
        expanded_strides = torch.cat(expanded_strides, 1)

        nlabel = (labels.sum(dim=2) > 0).sum(dim=1)  # number of objects
        for batch_idx, (img, num_gt, label) in enumerate(zip(imgs, nlabel, labels)):
            img = imgs[batch_idx].permute(1, 2, 0).to(torch.uint8)
            num_gt = int(num_gt)
            if num_gt == 0:
                fg_mask = outputs.new_zeros(total_num_anchors).bool()
            else:
                gt_bboxes_per_image = label[:num_gt, 1:5]
                gt_classes = label[:num_gt, 0]
                bboxes_preds_per_image = bbox_preds[batch_idx]
                _, fg_mask, _, matched_gt_inds, _ = self.get_assignments(  # noqa
                    batch_idx, num_gt, gt_bboxes_per_image, gt_classes,
                    bboxes_preds_per_image, expanded_strides, x_shifts,
                    y_shifts, cls_preds, obj_preds,
                )

            img = img.cpu().numpy().copy()  # copy is crucial here
            coords = torch.stack([
                ((x_shifts + 0.5) * expanded_strides).flatten()[fg_mask],
                ((y_shifts + 0.5) * expanded_strides).flatten()[fg_mask],
            ], 1)

            xyxy_boxes = cxcywh2xyxy(gt_bboxes_per_image)
            save_name = save_prefix + str(batch_idx) + ".png"
            img = visualize_assign(img, xyxy_boxes, coords, matched_gt_inds, save_name)
            logger.info(f"save img to {save_name}")
