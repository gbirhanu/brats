# Brain tumour segmentation demo (BraTS, 3D U-Net)

A Streamlit app that runs a trained 3D U-Net on one BraTS case. It shows three slices of the input, the ground-truth labels and the predicted labels side by side, and lets you download the prediction as a NIfTI file.

## Input

A ZIP file with one case in NIfTI format (`.nii.gz`). File names must contain:

- `t1n`: T1
- `t1c`: T1 with contrast
- `t2f`: T2-FLAIR
- `t2w`: T2
- `seg`: the label file (the app currently expects it)

Each sequence is min–max scaled, the four are stacked as channels, and the volume is cropped to 128 × 128 × 128.

## Run

```bash
pip install -r requirements.txt
git lfs pull          # downloads model.keras (about 68 MB)
streamlit run app.py
```

Another trained `.keras` model can be uploaded from the sidebar.
