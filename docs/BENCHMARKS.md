# Reproducible Rule-Engine Benchmarks (`smart-site-safety`)

Run locally without GPU or Streamlit:

```bash
python3 -m safety_engine.cli bench           # or: make bench
python3 -m safety_engine.cli audit-dataset   # or: make audit
```

## Measured Baseline (`Python 3.13.16 · Linux x86_64`)

- **17-Keypoint Pose Risk Rules** (`upright / fallen / bending`, 20,000 evaluations): **75.37 µs/pose** (**13,267 poses/s**)
- **Bundled `data/HelmetHead` YOLO Audit**: 12 images · 59 bounding boxes (`head: 13`, `helmet: 46`) · **0 annotation errors**
