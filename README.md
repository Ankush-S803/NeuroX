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
| 9 | Web app (landing page + analyze page) served by FastAPI, ready for Hugging Face Spaces | `web/`, `deploy/huggingface/` |

## Folder structure

```
NeuroX/
├── notebooks/train_colab.ipynb   # run everything on Google Colab (GPU)
├── src/                          # reusable code (data, models, training, metrics, Grad-CAM)
├── experiments/                  # one script per step; each writes to results/
├── backend/main.py               # FastAPI server
├── app/streamlit_app.py          # Streamlit user interface
├── web/                          # web app pages (landing + analyze), served by FastAPI
├── deploy/huggingface/           # Dockerfile and Space README for Hugging Face Spaces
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
(This check catches noise-like images but not most photos; see Results.)
Otherwise it shows the class, the confidence, all four probabilities and the Grad-CAM heatmap.

The same FastAPI server also serves a web app: open http://localhost:8000 for the landing page
and http://localhost:8000/analyze to upload a scan. It gives the same results as the Streamlit app.

### 3. Deploy on Hugging Face Spaces (free)

1. Sign in at huggingface.co and create a new Space. Choose **Docker** as the SDK and the free CPU hardware.
2. In the Space's **Files** tab, upload `README.md` and `Dockerfile` from `deploy/huggingface/`
   (replace the Space's own README).
3. In the Space, create a folder `weights/` and upload `densenet.pt` and `autoencoder.pt` into it.
4. Wait for the build to finish (a few minutes). The Space then shows the landing page.

The Dockerfile downloads this GitHub repository, so after you push new code,
open the Space's **Settings** and select **Factory rebuild** to update it.

## Results

All numbers below come from one Colab run (T4 GPU, seed 42) and were copied from the files in
`results/`, generated by `experiments/summarize.py`. Single run, so small differences between
rows can be run-to-run noise.

### Data after duplicate check

| Split | glioma | meningioma | notumor | pituitary | Total |
|---|---|---|---|---|---|
| train | 1116 | 1022 | 521 | 1074 | 3733 |
| val | 279 | 256 | 130 | 269 | 934 |
| test | 400 | 400 | 400 | 400 | 1600 |

- Training had 5600 images. 381 were dropped as duplicates inside Training, and **552 were dropped because they also appear in Testing** (data leakage that would have inflated test scores).
- Duplicate groups — exact (MD5): 138 in Training, 15 in Testing; near (dHash): 340 in Training, 101 in Testing. No group had conflicting labels.
- After cleaning, *notumor* is the smallest class in train/val (521 / 130 images), while the test set is balanced (400 per class).

### Model comparison (Testing folder, 1600 images)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| MLP (sigmoid) | 0.6212 | 0.6044 | 0.6212 | 0.5945 |
| SmallCNN | 0.6106 | 0.6418 | 0.6106 | 0.5999 |
| **DenseNet-121** | **0.9300** | **0.9376** | **0.9300** | **0.9302** |

![DenseNet-121 confusion matrix](results/confusion_densenet.png)
![DenseNet-121 training curves](results/curves_densenet.png)

- DenseNet-121 (transfer learning) is clearly best. Per-class recall: glioma 0.858, meningioma 0.870, notumor 0.998, pituitary 0.995.
- Its main error is predicting **notumor for real tumors** (47 glioma and 38 meningioma test images), which is the most dangerous kind of mistake.
- The SmallCNN row is **not** a fair picture of the CNN: early stopping (patience 5) kept the weights from **epoch 1**, because its validation loss jumped around (see `results/curves_cnn.png`). The same SmallCNN reaches 0.7244–0.7725 test accuracy in the first five regularization runs below.

![SmallCNN training curves](results/curves_cnn.png)

### Optimizers (SmallCNN with batch norm, 15 epochs)

| Optimizer | Learning rate | Final train loss | Final val loss | Best val accuracy (epoch) |
|---|---|---|---|---|
| SGD | 0.01 | 0.3855 | 0.5488 | 0.8448 (12) |
| Momentum | 0.01 | 0.2435 | 0.9200 | 0.8169 (11) |
| Nesterov | 0.01 | 0.1922 | 0.9020 | 0.8672 (12) |
| AdaGrad | 0.01 | 0.2259 | 0.3112 | **0.9154** (11) |
| RMSProp | 0.001 | 0.2111 | 0.3439 | 0.9111 (9) |

![Training loss by optimizer](results/optimizers_train_loss.png)
![Validation loss by optimizer](results/optimizers_val_loss.png)

- The adaptive methods (AdaGrad, RMSProp) reached the best validation accuracy and lowest validation loss.
- Momentum and Nesterov lowered the training loss faster than plain SGD, but their validation loss ended much higher (≈0.9), a sign of overfitting / unstable validation at this learning rate.

### Regularization (SmallCNN, Adam, up to 30 epochs)

| Run | Epochs run | Train acc | Val acc | Train − val gap | Test acc |
|---|---|---|---|---|---|
| baseline | 30 | 0.8677 | 0.8351 | 0.0325 | 0.7494 |
| + L2 | 30 | 0.8363 | 0.8137 | 0.0226 | 0.7244 |
| + early stopping | 30 | 0.8642 | 0.8191 | 0.0451 | 0.7450 |
| + augmentation | 30 | 0.8267 | 0.8415 | −0.0149 | 0.7469 |
| + batch norm | 30 | 0.9853 | 0.8619 | 0.1234 | **0.7725** |
| all | 6 | 0.8307 | 0.6831 | 0.1476 | 0.6312 |

![Validation loss by regularization](results/regularization_val_loss.png)

- **L2** and **augmentation** shrank the train−val gap (augmentation even made validation accuracy higher than training accuracy), but did not raise test accuracy in 30 epochs.
- **Batch norm** gave the best validation and test accuracy, but also the largest gap (it fits the training set very well).
- **Early stopping** never triggered on its own (validation loss kept improving within 5 epochs).
- **All together** stopped after 6 epochs: with batch norm, validation loss jumps from epoch to epoch, so patience 5 stopped training too early. Combining techniques is not automatically better.
- Test accuracy is 0.07–0.09 lower than validation accuracy in the first five runs (0.05 for "all"), so the Testing folder is harder than, or differs from, the Training folder.

### Autoencoder MRI gate

| | Value |
|---|---|
| Threshold (95th percentile of validation MRI error) | 0.009993 |
| Test MRIs accepted | 0.9500 (1600 images) |
| CIFAR-10 rejected / ROC-AUC | 0.000 / 0.113 |
| Flowers-102 rejected / ROC-AUC | 0.126 / 0.688 |
| Random pixels rejected / ROC-AUC | 1.000 / 0.998 |

![Reconstruction error histogram](results/autoencoder_error_hist.png)

- The threshold behaves as designed on MRIs: 95% of unseen test MRIs pass.
- **The gate does not work for natural photos.** Upscaled CIFAR-10 images are blurry and smooth, so the autoencoder rebuilds them *better* than MRIs (ROC-AUC 0.11 means their error is usually lower). Flowers-102 overlaps heavily with MRIs. Only random-pixel images are reliably rejected.
- Conclusion: low reconstruction error means "smooth and simple", not "brain MRI". A different method would be needed for a real non-MRI filter.

### Grad-CAM

![Grad-CAM examples](results/gradcam_examples.png)

- For the pituitary and meningioma examples the heatmap covers the tumor region.
- For the misclassified glioma (first column, predicted notumor, 0.53) the heatmap is away from the visible lesion, matching the wrong prediction.
- One *notumor* image has a "Medscape" banner and the heatmap partly covers it: some dataset images carry source watermarks the model may use as shortcuts.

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
- The autoencoder gate rejects random noise but **not** natural photos (0% of CIFAR-10 and 12.6% of Flowers-102 rejected), so the app will still classify many non-MRI images. It also rejects about 5% of real MRIs by design.
- Grad-CAM shows where the model looked, not *why*, and it is not a tumor segmentation.
- Confidence is the softmax probability. It is not calibrated and is not a measure of medical certainty.
