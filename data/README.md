# Datasets

Datasets are **not** stored in git (size and licences). Download them yourself and place them exactly like this:

```
data/
├── ksdd2/
│   ├── train/   10000.png, 10000_GT.png, ...
│   └── test/    20000.png, 20000_GT.png, ...
└── mvtec_ad/
    ├── tile/        train/good, test/<defect types>, ground_truth/...
    ├── wood/        (optional)
    ├── metal_nut/   (optional, used later for LLM evaluation)
    └── screw/       (optional)
```

## 1. KolektorSDD2 (required, ~0.8 GB)
- Page: https://www.vicos.si/resources/kolektorsdd2/
- Click **DOWNLOAD HERE**, unzip, and move the `train` and `test` folders into `data/ksdd2/`.
- Licence: CC BY-NC-SA 4.0. Cite: Božič, Tabernik, Skočaj, "Mixed supervision for surface-defect detection:
  from weakly to fully supervised learning", Computers in Industry, 2021.

## 2. MVTec AD (required: `tile`; optional: `wood`, `metal_nut`, `screw`)
- Page: https://www.mvtec.com/company/research/datasets/mvtec-ad (the download page asks for a short form)
- Download the single categories you need (each is a `.tar.xz`), extract, and move each category folder into
  `data/mvtec_ad/`.
- Licence: CC BY-NC-SA 4.0. Cite: Bergmann et al., "The MVTec Anomaly Detection Dataset", IJCV 2021.

Note: some libraries' automatic MVTec download links currently return 404, so download from the official page.

## Check
Open `notebooks/01_explore_datasets.ipynb` and run it. It prints the image counts for every dataset it finds.
