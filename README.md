# CIFAKE AI-Generated Image Detection (PyTorch + Google Colab)

## Step-by-Step Launch Guide

1. **Upload the Notebook to Google Drive**
   - Go to [Google Drive](https://drive.google.com).
   - Create a folder named `DL_CIFAKE_Project` (or upload anywhere in your Drive).
   - Upload `cifake_detection_pytorch.ipynb` into it.

2. **Open in Google Colab**
   - Double-click `cifake_detection_pytorch.ipynb` in Google Drive (or right-click $\to$ **Open with** $\to$ **Google Colaboratory**).

3. **Enable the Free GPU (Very Important!)**
   - In the Colab top menu, click **Runtime** $\to$ **Change runtime type**.
   - Under **Hardware accelerator**, select **T4 GPU**, then click **Save**.

4. **Run the Notebook**
   - Run the cells top-to-bottom (`Shift + Enter`).
   - **Cell 1 (`drive.mount`)**: Google will pop up a permission dialog in your browser. Click **Connect to Google Drive** and allow access.
   - **Dataset Download**: `kagglehub` will download CIFAKE automatically. If Kaggle requests authentication, go to [kaggle.com/settings](https://www.kaggle.com/settings) $\to$ **Create New Token** to download `kaggle.json`, and upload it when prompted (or save it inside `MyDrive/DL_CIFAKE_Project/kaggle.json`).

5. **Saved Outputs**
   - All best model checkpoints (`.pth`), CSV evaluation tables, and PNG plots (`baseline_curves.png`, `mobilenet_full_curves.png`, `confusion_matrices.png`, `robustness_curves.png`, `calibration_curve.png`, `error_analysis_gradcam.png`) are saved automatically in `MyDrive/DL_CIFAKE_Project/`.
