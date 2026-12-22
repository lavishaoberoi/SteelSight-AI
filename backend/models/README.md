# Custom YOLOv8 Weights Directory

Place your NEU-DET trained YOLOv8 weights file here as `best.pt`:

```
backend/models/best.pt
```

If `best.pt` is not present, `detector.py` automatically falls back to **Demo Mode** (using OpenCV surface-anomaly localization + NEU-DET class mapping, or `yolov8n.pt` if available) so the full application can be tested end-to-end immediately.
