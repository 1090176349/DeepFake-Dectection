## Requirements

To run this project, you'll need to have the following libraries installed:

- Python 3.9+
- PyTorch
- torchvision
- matplotlib
- scikit-learn
- Pillow (PIL)
- numpy
- opencv-python
- dlib
- pandas
- tqdm

You can install the required libraries using pip:

```bash
pip install torch torchvision matplotlib scikit-learn pillow numpy opencv-python
```

The dataset can be downloaded from the links provided below:
1. FaceForensics++: https://github.com/ondyari/FaceForensics
2. Celeb-DF: https://www.kaggle.com/datasets/reubensuju/celeb-df-v2
3. DFDC (DeepFake Detection Challenge): https://www.kaggle.com/c/deepfake-detection-challenge
4. WildDeepfake: https://drive.google.com/drive/folders/1Cb_OqksBU3x7HFIo8EvDTigU6IjM7tmp 


## Dataset Preparation

### Step 1: Convert Videos into Frames
Extract frames from videos using preprocessing scripts. Ensure to remove frames containing incomplete faces, non-face regions (e.g., hands, clothing), or irrelevant background content to focus on facial regions.

### Step 2: Dataset Structure

Organize your dataset in the following structure:

```
video_dataset/
    dataset_name1/
        REAL/
            video1/
                frame1.jpg
                frame2.jpg
                ...
            video2/
                ...
        FAKE/
            video1/
                frame1.jpg
                frame2.jpg
                ...
            video2/
                ...
    dataset_name2/
        ... (same structure as dataset_name1)
```

### Step 3: Split Dataset into Train, Validation, and Test Sets

Configure dataset paths in `utils/config.py`.

## Training and Testing the Model

### Train the Model
Run the training script to start training and save the best model (based on validation AUC):

```bash
python train.py
```

The best model will be saved in the `./checkpoints` directory with a name generated based on the training datasets.

### Test the Model
Evaluate the trained model on the test set using:

```bash
python test.py
```

This will output test set metrics including Accuracy (ACC) and AUC-ROC.

```
