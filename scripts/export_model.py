"""Export pretrained RF-DETR Nano to app/src/main/assets/model.onnx and check it on a photo."""
import io
import shutil
import urllib.request

import numpy as np
import onnxruntime as ort
import torchvision.transforms.functional as F
from PIL import Image
from rfdetr import RFDETRNano

TARGET = "app/src/main/assets/model.onnx"
PHOTO = "https://ultralytics.com/images/bus.jpg"  # test only, not shipped

model = RFDETRNano()
shutil.copy(str(model.export(output_dir="onnx_out", verbose=False)), TARGET)

request = urllib.request.Request(PHOTO, headers={"User-Agent": "Mozilla/5.0"})
image = Image.open(io.BytesIO(urllib.request.urlopen(request, timeout=60).read())).convert("RGB")
x = F.resize(F.to_tensor(image), [384, 384], antialias=False)
x = F.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])[None].numpy()
_, logits = ort.InferenceSession(TARGET).run(["dets", "labels"], {"input": x})
scores = 1 / (1 + np.exp(-logits[0]))
people, buses = int((scores[:, 1] > 0.4).sum()), int((scores[:, 6] > 0.4).sum())
reference = model.predict(image, threshold=0.4).class_id
print(f"ONNX: {people} people, {buses} buses | original: {(reference == 1).sum()} people, {(reference == 6).sum()} buses")
assert people == (reference == 1).sum() and buses == (reference == 6).sum(), "ONNX does not match the original"
assert people >= 1 and buses >= 1, "Model missed obvious objects"
