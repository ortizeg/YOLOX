"""TAL: task-aligned assignment (TOOD, arXiv 2108.07755) as an alternative to SimOTA, plus the joint-score loss.
Off by default (== SimOTA, see test_head_reference.py). Checked against a brute-force per-image, per-gt loop:

- positives: the tal_topk anchors with the largest t = (sigmoid(cls_c) * sigmoid(obj))^alpha * IoU^beta among the
  anchors whose centre lies inside the gt box; an anchor claimed by several gts keeps the one it overlaps most
- tal_joint: class targets = TOOD's normalised t_hat (per gt t * max IoU / max t), and loss_cls is BCE of the joint
  score sigmoid(obj) * sigmoid(cls) against it on every anchor and class, with loss_obj = 0
- tiny_px widens tiny gts' candidate region (STAL-style); one_to_one keeps only each gt's largest-t candidate
- Exp.configure_head copies the options; dual head + TAL and the joint loss train with finite gradients
"""

import pytest
import torch

from yolox.exp import Exp
from yolox.models import YOLOXHead

from .test_head_options import capture_targets, feats, head
from .test_perf_model import make_labels

SIZE, STRIDES = 160, (8, 16, 32)


def grid():
    xs, ys, st = [], [], []
    for s in STRIDES:
        n = SIZE // s
        yv, xv = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        xs.append(xv.reshape(-1).float())
        ys.append(yv.reshape(-1).float())
        st.append(torch.full((n * n,), float(s)))
    return torch.cat(xs)[None], torch.cat(ys)[None], torch.cat(st)[None]


def synthetic(B=2, C=4, counts=(6, 3), seed=0):
    """Predicted boxes near every anchor centre and at least 30 px wide, so every candidate overlaps its gt and the
    alignment metric has no ties (the brute-force reference then has a unique answer)."""
    g = torch.Generator().manual_seed(seed)
    xs, ys, st = grid()
    A = xs.shape[1]
    xc, yc = (xs + 0.5) * st, (ys + 0.5) * st
    boxes = torch.stack([xc[0] + torch.randn(A, generator=g) * 3, yc[0] + torch.randn(A, generator=g) * 3,
                         30 + torch.rand(A, generator=g) * 60, 30 + torch.rand(A, generator=g) * 60], -1)
    bbox = boxes[None].repeat(B, 1, 1) + torch.randn(B, A, 4, generator=g) * 0.5
    obj = torch.randn(B, A, 1, generator=g)
    cls = torch.randn(B, A, C, generator=g)
    labels = make_labels(B, 10, C, SIZE, list(counts), seed + 1)
    nlabel = (labels.sum(dim=2) > 0).sum(dim=1)
    return labels, nlabel, bbox, obj, cls, st, xs, ys


def iou(a, b):
    """cx, cy, w, h IoU of one box with each row of b."""
    tl = torch.max(a[:2] - a[2:] / 2, b[:, :2] - b[:, 2:] / 2)
    br = torch.min(a[:2] + a[2:] / 2, b[:, :2] + b[:, 2:] / 2)
    inter = (br - tl).clamp(min=0).prod(-1)
    return inter / (a[2:].prod() + b[:, 2:].prod(-1) - inter)


def brute_force(labels, nlabel, bbox, obj, cls, st, xs, ys, topk=13, alpha=1.0, beta=6.0, tiny_px=0.0, o2o=False):
    """Per image: (fg [A] bool, matched gt index [A], t_hat [A])."""
    B, A = bbox.shape[:2]
    xc, yc = ((xs + 0.5) * st)[0], ((ys + 0.5) * st)[0]
    out = []
    for b in range(B):
        claims = {}  # anchor -> list of gts
        T, U = {}, {}
        for j in range(int(nlabel[b])):
            c, cx, cy, w, h = labels[b, j].tolist()
            hw, hh = max(w / 2, tiny_px / 2), max(h / 2, tiny_px / 2)
            cand = [a for a in range(A) if abs(xc[a] - cx) < hw and abs(yc[a] - cy) < hh]
            u = iou(labels[b, j, 1:], bbox[b])
            s = torch.sigmoid(cls[b, :, int(c)]) * torch.sigmoid(obj[b, :, 0])
            t = s.pow(alpha) * u.clamp(min=0).pow(beta)
            T[j], U[j] = t, u
            for a in sorted(cand, key=lambda a: -float(t[a]))[:1 if o2o else topk]:
                claims.setdefault(a, []).append(j)
        fg = torch.zeros(A, dtype=torch.bool)
        gidx = torch.zeros(A, dtype=torch.long)
        for a, js in claims.items():
            fg[a] = True
            gidx[a] = max(js, key=lambda j: float(U[j][a]))
        t_hat = torch.zeros(A)
        for j in T:
            pos = [a for a in range(A) if fg[a] and gidx[a] == j]
            if pos:
                tmax = max(float(T[j][a]) for a in pos)
                umax = max(float(U[j][a]) for a in pos)
                for a in pos:
                    t_hat[a] = float(T[j][a]) * umax / max(tmax, 1e-12)
        out.append((fg, gidx, t_hat))
    return out


def run(h, data, one_to_one=False):
    labels, nlabel, bbox, obj, cls, st, xs, ys = data
    return h.get_targets_batched(labels, nlabel, bbox, obj, cls, st, xs, ys, torch.float32,
                                 counts=nlabel.tolist(), one_to_one=one_to_one)


@pytest.mark.parametrize("o2o", [False, True])
@pytest.mark.parametrize("topk", [13, 4])
def test_tal_matches_bruteforce(topk, o2o):
    data = synthetic()
    labels = data[0]
    C = data[4].shape[-1]
    h = head(C=C, tal=True, tal_topk=topk, tal_joint=True)
    cls_t, reg_t, obj_t, fg, _, num_fg, _ = run(h, data, one_to_one=o2o)
    B, A = data[2].shape[:2]
    ref = brute_force(*data, topk=topk, o2o=o2o)
    fg = fg.view(B, A)
    assert int(num_fg) == int(fg.sum()) > 0
    for b, (rfg, rgidx, rthat) in enumerate(ref):
        assert torch.equal(fg[b], rfg)
        pos = torch.nonzero(rfg).squeeze(1)
        torch.testing.assert_close(reg_t.view(B, A, 4)[b, pos], labels[b, rgidx[pos], 1:5])
        got = cls_t.view(B, A, C)[b, pos].gather(1, labels[b, rgidx[pos], 0].long()[:, None])[:, 0]
        torch.testing.assert_close(got, rthat[pos], rtol=1e-5, atol=1e-7)
        assert float(cls_t.view(B, A, C)[b, ~rfg].abs().sum()) == 0.0
        assert torch.equal(obj_t.view(B, A)[b], rfg.float())
        if o2o:
            assert len(set(rgidx[pos].tolist())) == len(pos)  # at most one positive per gt


def test_tal_without_joint_keeps_yolox_targets():
    data = synthetic()
    labels, _, bbox = data[:3]
    C = data[4].shape[-1]
    h = head(C=C, tal=True)
    cls_t = run(h, data)[0]
    B, A = bbox.shape[:2]
    ref = brute_force(*data)
    for b, (rfg, rgidx, _) in enumerate(ref):
        pos = torch.nonzero(rfg).squeeze(1)
        u = torch.stack([iou(labels[b, j, 1:], bbox[b, a:a + 1])[0] for a, j in zip(pos.tolist(), rgidx[pos].tolist())])
        got = cls_t.view(B, A, C)[b, pos].gather(1, labels[b, rgidx[pos], 0].long()[:, None])[:, 0]
        torch.testing.assert_close(got, u, rtol=1e-5, atol=1e-6)  # YOLOX's class target: one-hot * IoU


def test_tiny_px_gives_tiny_gts_candidates():
    data = list(synthetic(counts=(1, 1)))
    labels = data[0]
    labels[:, 0] = torch.tensor([1.0, 18.0, 18.0, 3.0, 3.0])  # between every level's anchor centres
    data[1] = torch.tensor([1, 1])
    C = data[4].shape[-1]
    B, A = data[2].shape[:2]
    _, _, _, fg0, _, _, _ = run(head(C=C, tal=True), data)
    assert int(fg0.sum()) == 0
    _, _, _, fg1, _, _, _ = run(head(C=C, tal=True, tiny_px=16.0), data)
    assert int(fg1.view(B, A)[0].sum()) > 0
    ref = brute_force(*data, tiny_px=16.0)
    assert torch.equal(fg1.view(B, A)[0], ref[0][0])


def test_joint_loss_matches_bruteforce_and_trains():
    C = 5
    counts = [7, 3]
    h = head(C=C, tal=True, tal_joint=True)
    got = capture_targets(h)
    h.host_label_counts = counts
    out = h(feats(2, 256, 1), labels=make_labels(2, 20, C, 256, counts, 2), imgs=None)
    cls_t = got["out"][0].double()
    nfg = float(got["out"][5].clamp(min=1))
    obj, cls = got["args"][3].double(), got["args"][4].double()
    q = (torch.sigmoid(obj.reshape(-1, 1)) * torch.sigmoid(cls.reshape(-1, C))).clamp(max=1 - 1e-6)
    ref = -(cls_t * torch.log(q) + (1 - cls_t) * torch.log1p(-q)).sum() / nfg
    torch.testing.assert_close(torch.as_tensor(out[3]).double(), ref, rtol=1e-4, atol=1e-5)
    assert float(out[2]) == 0.0  # no separate objectness loss
    out[0].backward()
    for name in ("cls_preds", "obj_preds", "reg_preds"):
        g = [p.grad for p in getattr(h, name).parameters()]
        assert all(x is not None and torch.isfinite(x).all() for x in g), name
        assert any(float(x.abs().sum()) > 0 for x in g), name


def test_weighted_losses_match_bruteforce():
    """tal_weighted: loss_iou = 5 * sum(t_hat * IoU loss) / sum(t_hat), loss_cls = joint BCE / sum(t_hat), and the
    L1 loss weighted the same way."""
    C = 5
    counts = [7, 3]
    h = head(C=C, tal=True, tal_joint=True, tal_weighted=True)
    h.use_l1 = True
    got = capture_targets(h)
    seen = {}
    orig_losses = h.get_losses

    def wrap(*a, **k):
        seen["origin"] = a[6]
        return orig_losses(*a, **k)
    h.get_losses = wrap
    h.host_label_counts = counts
    out = h(feats(2, 256, 1), labels=make_labels(2, 20, C, 256, counts, 2), imgs=None)
    cls_t, reg_t, _, fg, l1_t = (got["out"][i] for i in range(5))
    bbox, obj, cls = got["args"][2].double(), got["args"][3].double(), got["args"][4].double()
    w = cls_t.double().sum(-1)
    assert float(w[~fg].abs().sum()) == 0.0 and float(w[fg].min()) >= 0 and float(w.max()) > 0
    norm = w.sum().clamp(min=1)
    pos = torch.nonzero(fg).squeeze(1)
    il = h.iou_loss(bbox.reshape(-1, 4)[pos].float(), reg_t[pos].float()).double()
    torch.testing.assert_close(torch.as_tensor(out[1]).double(), 5.0 * (w[pos] * il).sum() / norm, rtol=1e-4, atol=1e-5)
    q = (torch.sigmoid(obj.reshape(-1, 1)) * torch.sigmoid(cls.reshape(-1, C))).clamp(max=1 - 1e-6)
    ref = -(cls_t.double() * torch.log(q) + (1 - cls_t.double()) * torch.log1p(-q)).sum() / norm
    torch.testing.assert_close(torch.as_tensor(out[3]).double(), ref, rtol=1e-4, atol=1e-5)
    origin = torch.cat(seen["origin"], 1) if isinstance(seen["origin"], (list, tuple)) else seen["origin"]
    l1 = (origin.reshape(-1, 4)[pos].double() - l1_t[pos].double()).abs().sum(-1)
    torch.testing.assert_close(torch.as_tensor(out[4]).double(), (w[pos] * l1).sum() / norm, rtol=1e-4, atol=1e-5)
    out[0].backward()
    assert all(torch.isfinite(p.grad).all() for p in h.reg_preds.parameters())


def test_weighted_needs_joint():
    """tal_weighted only acts together with tal_joint: on its own the losses are those of plain TAL."""
    C, counts = 5, [5, 2]
    lab = make_labels(2, 20, C, 256, counts, 4)
    a, b = head(C=C, tal=True), head(C=C, tal=True, tal_weighted=True)
    a.host_label_counts = counts
    b.host_label_counts = counts
    xa = feats(2, 256, 4)
    la, lb = a(xa, labels=lab, imgs=None), b(xa, labels=lab, imgs=None)
    for x, y in zip(la, lb):
        torch.testing.assert_close(torch.as_tensor(x), torch.as_tensor(y))


def test_dual_head_with_tal_trains():
    C = 5
    h = head(C=C, tal=True, tal_joint=True)
    h.enable_dual_head()
    h.init_o2o_from_o2m()
    h.host_label_counts = [6, 2]
    out = h(feats(2, 256, 3), labels=make_labels(2, 20, C, 256, [6, 2], 3), imgs=None)
    assert all(torch.isfinite(torch.as_tensor(x)).all() for x in out[:5])
    out[0].backward()
    assert any(float(p.grad.abs().sum()) > 0 for p in h.cls_preds_o2o.parameters())


def test_configure_head_tal():
    e = Exp()
    e.merge(["tal", "1", "tal_topk", "10", "tal_beta", "4", "tal_joint", "1", "tal_weighted", "1"])
    h = YOLOXHead(5, width=0.25)
    changed = e.configure_head(h)
    assert changed == {"tal": True, "tal_topk": 10, "tal_beta": 4.0, "tal_joint": True, "tal_weighted": True}
    assert e.configure_head(h) == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("joint", [False, True])
def test_tal_fp16_cuda_graphs_large_boxes(joint):
    """fp16 autocast with COCO-scale boxes (up to the whole 640 image) stays finite, and the CUDA-graph trunk trains
    like eager with TAL on."""
    from yolox.models import YOLOPAFPN, YOLOX
    from yolox.utils import cuda_graphs

    from .conftest import flags
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    B, S = 2, 640
    lab = make_labels(B, 20, 5, S, [12, 4], 7)
    lab[0, 0] = torch.tensor([1.0, 320.0, 320.0, 630.0, 620.0])

    def train(capture):
        torch.manual_seed(0)
        m = YOLOX(YOLOPAFPN(0.33, 0.25), YOLOXHead(5, 0.25)).cuda().train()
        m.head.tal, m.head.tal_joint = True, joint
        opt = torch.optim.SGD(m.parameters(), lr=1e-3, momentum=0.9)
        scaler = torch.amp.GradScaler("cuda")
        losses = []
        with flags("cuda_graphs" if capture else ""):
            if capture:
                cuda_graphs.capture(m, [(S, S)], B, torch.float32, False, torch.float16)
            for i in range(3):
                x = torch.randn(B, 3, S, S, generator=torch.Generator().manual_seed(i)).cuda()
                m.head.host_label_counts = [12, 4]
                with torch.autocast("cuda", dtype=torch.float16, cache_enabled=not capture):
                    out = m(x, lab.cuda())
                assert torch.isfinite(out["total_loss"]).all()
                opt.zero_grad(set_to_none=True)
                scaler.scale(out["total_loss"]).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(out["total_loss"].detach().float())
        cuda_graphs.release(m)
        return losses
    for a, b in zip(train(False), train(True)):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=1e-3)
