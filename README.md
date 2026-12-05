# Brain MRI Tumor Classifier

> ⚠️ **Educational project — not for medical diagnosis.** This is a student deep-learning
> project. It is not a medical device, has not been clinically validated, and must not be
> used for any health decision.

A PyTorch project that classifies brain MRI slices into **4 classes** (glioma, meningioma,
no tumor, pituitary). It compares an MLP, a CNN built from scratch and a pretrained
DenseNet-121. It also studies optimizers and regularization, uses a **denoising autoencoder**
to reject images that are not brain MRIs, and explains each prediction with **Grad-CAM**.
A FastAPI backend and a Streamlit UI serve the final model.

## What is inside

| # | Part | Where |
|---|------|-------|
| 1 | Duplicate check (MD5 + perceptual hash), 80/20 train/val split, Testing kept for final test | `src/dedup.py`, `src/data.py`, `experiments/prepare_data.py` |
| 2 | Models: MLP with sigmoid, SmallCNN from scratch, pretrained DenseNet-121 | `src/models.py`, `src/train.py`, `experiments/run_models.py` |
| 3 | Optimizers on SmallCNN: SGD, Momentum, Nesterov, AdaGrad, RMSProp (loss graphs) | `experiments/run_optimizers.py` |
| 4 | Regularization: with/without L2, early stopping, data augmentation, batch norm | `experiments/run_regularization.py` |
| 5 | Denoising autoencoder; reconstruction-error threshold picked on validation data; tested on non-MRI images | `src/autoencoder.py`, `experiments/run_autoencoder.py` |
| 6 | Accuracy, precision, recall, F1, confusion matrix on the Testing folder | `src/evaluate.py`, `experiments/evaluate_models.py` |
| 7 | Grad-CAM heatmaps (written by hand with PyTorch hooks) | `src/gradcam.py`, `experiments/run_gradcam.py` |
| 8 | App: upload → MRI check → prediction + confidence + heatmap | `backend/main.py`, `app/streamlit_app.py`, `src/predict.py` |

## Folder structure

```
NeuroX/
├── notebooks/train_colab.ipynb   # run everything on Google Colab (GPU)
├── src/                          # reusable code (data, models, training, metrics, Grad-CAM)
├── experiments/                  # one script per step; each writes to results/
├── backend/main.py               # FastAPI server
├── app/streamlit_app.py          # Streamlit user interface
├── results/                      # metrics (JSON/CSV) and figures (PNG) from the Colab run
├── weights/                      # trained models (.pt, not stored in git)
└── requirements.txt
```

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
by Masoud Nickparvar (Kaggle). It has `Training/` and `Testing/` folders, each with the four
class folders.

- `Training/` is cleaned of duplicates and split **80% train / 20% validation** (stratified, seed 42).
- `Testing/` is never changed and is used **only for the final test**.
- A Training image that also appears in Testing (same MD5 or same dHash) is removed from Training to avoid data leakage.

## How to run

### 1. Train on Google Colab

1. Open `notebooks/train_colab.ipynb` in Colab and pick a GPU runtime (*Runtime → Change runtime type → T4 GPU*).
2. Run all cells. The notebook clones this repo, downloads the dataset with `kagglehub`
   (you may need your Kaggle API token), and runs Steps 1–7.
3. The last cells write `results/SUMMARY.md` and download `neurox_outputs.zip`, which holds `results/` and `weights/`.

Each step can also be run on its own from the project root, for example:

```bash
python -m experiments.prepare_data --data_dir /path/to/brain-tumor-mri-dataset
```

```bash
python -m experiments.run_models --model all
```

### 2. Run the app locally

Unzip `neurox_outputs.zip` into the project folder. The app needs `weights/densenet.pt`,
`weights/autoencoder.pt` and `results/autoencoder.json`.

```bash
pip install -r requirements.txt
```

```bash
uvicorn backend.main:app --port 8000
```

In a second terminal:

```bash
streamlit run app/streamlit_app.py
```

The app first checks the image with the autoencoder. If the reconstruction error is above
the threshold, it says the image does not look like a brain MRI and makes no prediction.
Otherwise it shows the class, the confidence, all four probabilities and the Grad-CAM heatmap.

## Results

> All numbers and graphs below come from `results/`, written by the Colab notebook.
> Cells marked *pending* are filled in after the run, from `results/SUMMARY.md`.
> Graphs show once the `results/` folder from Colab is committed.

### Model comparison (Testing folder)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| MLP (sigmoid) | *pending* | *pending* | *pending* | *pending* |
| SmallCNN | *pending* | *pending* | *pending* | *pending* |
| DenseNet-121 | *pending* | *pending* | *pending* | *pending* |

![DenseNet-121 confusion matrix](results/confusion_densenet.png)
![DenseNet-121 training curves](results/curves_densenet.png)

### Optimizers (SmallCNN)

| Optimizer | Final val loss | Best val accuracy |
|---|---|---|
| SGD | *pending* | *pending* |
| Momentum | *pending* | *pending* |
| Nesterov | *pending* | *pending* |
| AdaGrad | *pending* | *pending* |
| RMSProp | *pending* | *pending* |

![Training loss by optimizer](results/optimizers_train_loss.png)
![Validation loss by optimizer](results/optimizers_val_loss.png)

### Regularization (SmallCNN)

| Run | Epochs run | Train acc | Val acc | Train−val gap | Test acc |
|---|---|---|---|---|---|
| baseline | *pending* | *pending* | *pending* | *pending* | *pending* |
| + L2 | *pending* | *pending* | *pending* | *pending* | *pending* |
| + early stopping | *pending* | *pending* | *pending* | *pending* | *pending* |
| + augmentation | *pending* | *pending* | *pending* | *pending* | *pending* |
| + batch norm | *pending* | *pending* | *pending* | *pending* | *pending* |
| all | *pending* | *pending* | *pending* | *pending* | *pending* |

![Validation loss by regularization](results/regularization_val_loss.png)

### Autoencoder MRI gate

| | Value |
|---|---|
| Threshold (95th percentile of validation MRI error) | *pending* |
| Test MRIs accepted | *pending* |
| CIFAR-10 rejected / ROC-AUC | *pending* |
| Flowers-102 rejected / ROC-AUC | *pending* |
| Random pixels rejected / ROC-AUC | *pending* |

![Reconstruction error histogram](results/autoencoder_error_hist.png)

### Grad-CAM

![Grad-CAM examples](results/gradcam_examples.png)

## Experiment settings

| Experiment | Settings |
|---|---|
| Model comparison | Adam; lr 1e-3 (MLP, CNN), 1e-4 (DenseNet); augmentation on; early stopping patience 5; max 30/30/15 epochs |
| Optimizers | SmallCNN with BN, 15 epochs, no augmentation / L2 / early stopping; lr 0.01 (SGD, Momentum 0.9, Nesterov 0.9, AdaGrad), 0.001 (RMSProp); same seed for all |
| Regularization | SmallCNN, Adam lr 1e-3, up to 30 epochs; L2 = weight_decay 1e-4; early stopping patience 5 |
| Autoencoder | 3 conv + 3 transposed-conv layers, Gaussian noise std 0.2, MSE loss, 20 epochs; threshold = 95th percentile of validation MRI error; non-MRI test sets: CIFAR-10 test, Flowers-102 test, random pixels (1,000 each) |
| Image sizes | MLP 64×64 gray, SmallCNN / autoencoder 128×128 gray, DenseNet 224×224 RGB |

## Limitations

- One public dataset, 2-D slices only, no patient IDs. Different slices of the same patient can still land in both train and test.
- The near-duplicate check only catches images with an identical 64-bit dHash. On smooth synthetic test images it matched 37 of 40 resized or re-compressed copies, so some near-duplicates can slip through.
- The autoencoder gate only knows "looks like the training MRIs". It may accept other grayscale medical images (CT, other MRI views) and may reject unusual real MRIs. The tested non-MRI sets do not cover every kind of image.
- Grad-CAM shows where the model looked, not *why*, and it is not a tumor segmentation.
- Confidence is the softmax probability. It is not calibrated and is not a measure of medical certainty.
