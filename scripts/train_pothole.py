"""Train RF-DETR Nano on potholes and speed bumps (CPU friendly), step by step:

  python scripts/train_pothole.py data    download images (needs ROBOFLOW_API_KEY)
  python scripts/train_pothole.py train   train; may be stopped early
  python scripts/train_pothole.py export  write pothole.onnx and metrics.md

Images: "Pothole and Speed Breaker Dataset-400B" by CSE400B, CC BY 4.0.
"""
import json
import os
import shutil
import sys

DATA, OUT, EPOCHS = "pothole_data", "pothole_out", int(os.environ.get("EPOCHS", "10"))
EXPECTED = ["Pothole", "SpeedBreaker"]  # same order as POTHOLE_CLASSES in ModelIo.kt


def data():
    from roboflow import Roboflow
    project = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"]).workspace("sahbanial") \
        .project("pothole-and-speed-breaker-dataset-400b-29qto")
    project.version(1).download("coco", location=DATA)


def train():
    from rfdetr import RFDETRNano
    # The pretrained image encoder stays frozen: much faster without a GPU.
    options = {"pretrain_weights": None} if os.environ.get("SMOKE_TEST") else {}
    RFDETRNano(freeze_encoder=True, **options).train(
        dataset_dir=DATA, output_dir=OUT, epochs=EPOCHS, batch_size=4, grad_accum_steps=4,
        multi_scale=False, expanded_scales=False, num_workers=int(os.environ.get("WORKERS", "2")),
        tensorboard=False)


def iou(a, b):
    inter = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)


def export():
    import numpy as np
    import onnxruntime as ort
    import torchvision.transforms.functional as F
    from PIL import Image
    from rfdetr import RFDETRNano
    names = ["checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth"]
    best = next(p for p in (os.path.join(OUT, n) for n in names) if os.path.exists(p))
    print("Using", best)
    model = RFDETRNano.from_checkpoint(best)
    assert list(model.class_names) == EXPECTED, model.class_names
    shutil.copy(str(model.export(output_dir="onnx_pothole", verbose=False)), "pothole.onnx")

    session = ort.InferenceSession("pothole.onnx")
    coco = json.load(open(f"{DATA}/test/_annotations.coco.json"))
    label = {c["id"]: c["name"] for c in coco["categories"]}
    truth = {i["id"]: [] for i in coco["images"]}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        truth[a["image_id"]].append((label[a["category_id"]], [x, y, x + w, y + h]))
    found = {}
    for i in coco["images"]:
        image = Image.open(f"{DATA}/test/{i['file_name']}").convert("RGB")
        w, h = image.size
        x = F.resize(F.to_tensor(image), [384, 384], antialias=False)
        x = F.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])[None].numpy()
        boxes, logits = session.run(["dets", "labels"], {"input": x})
        scores = 1 / (1 + np.exp(-logits[0, :, :len(EXPECTED)]))
        hits = []
        for q, k in zip(*np.where(scores > 0.2)):
            cx, cy, bw, bh = boxes[0, q]
            hits.append((float(scores[q, k]), EXPECTED[k],
                         [(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h]))
        found[i["id"]] = sorted(hits, key=lambda d: -d[0])

    rows = [f"Test: {len(found)} images the model never saw. A match needs IoU 0.5 or more.", "",
            "| Threshold | Object | Precision | Recall | Real objects |", "|---|---|---|---|---|"]
    for t in (0.3, 0.4, 0.5, 0.6):
        for name in EXPECTED:
            good = alerts = real = 0
            for i, objects in truth.items():
                left = [b for n, b in objects if n == name]
                real += len(left)
                for s, n, b in found[i]:
                    if n != name or s <= t:
                        continue
                    alerts += 1
                    match = max(left, key=lambda g: iou(b, g), default=None)
                    if match is not None and iou(b, match) >= 0.5:
                        good += 1
                        left.remove(match)
            rows.append(f"| {t} | {name} | {good/max(alerts, 1):.0%} | {good/max(real, 1):.0%} | {real} |")
    rows += ["", "Images: Pothole and Speed Breaker Dataset-400B by CSE400B, CC BY 4.0."]
    open("metrics.md", "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


{"data": data, "train": train, "export": export}[sys.argv[1]]()
