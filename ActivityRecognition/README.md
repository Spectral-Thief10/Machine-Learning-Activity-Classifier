Cameron Rodgers
Activity Recognition Model

## About the Algorithm
   The hypothesis that guides my design of the activity regonition algorithm is that different physical activities produce distinct patterns in accelerometer data; these distinct patterns can be captured through statistical, temporal, and frequency-domain features. Each activity has unique characteristics. For example, jogging has high-frequency repetitive patterns, stair climbing shows vertical acceleration peaks with regular intervals, sitting shows minimal movement, standing has subtle variations, and walking has moderate rhythmic patterns. By extracting features from the x, y, z axes, their magnitudes, statistical measures, peak-based metrics, and dominant frequency, a machine learning model can learn to differentiate between these activities and make accurate predictions for unspecified data sets.


## Applied Methodology for the Algorithm   
   The methodology that I applied in the algorithm is a supervised machine learning algorithm using a Random Forest Classifier with engineered features from accelerometer and time-series data. The approach that I took consists of: feature extraction, model training using Random Forest Classifier with 400 estimators, balanced class weights to handle class imbalance, and training on all available labeled data. I also validated the model by employing a 5-fold cross-validation to assess model generalization and a 70/30 train-validation split to evaluate performance metrics. Lastly, I made predictions by utilizing the trained model to extract features from unlabeled test files and classify activities based on their features.

## Implementation
   Implementation involved several key functions. The process_file() and process_pred_file() read accelerometer data from text files into pandas DataFrames with timestamps and x/y/z acceleration values. I had to use two seperate file processing methods because the test data set and the training data have differing file formats. get_features()extracts the feature vector by computing statistical measures, calls peak_features() to detect peaks using scipy's find_peaks with normalized signals and 0.6 prominence threshold for accurate peak readings, and calls dominant_frequency() to compute FFT using scipy.process_train_files() iterates through the folder structure to load all training files, extract features, and create feature matrices with corresponding activity labels. train_model() initializes and trains a RandomForestClassifier from sklearn with hyperparameters n_estimators=400, class_weight="balanced" to reduce the model's variance and assign greater importance to minority classes during training. validation() performs model evaluation using train_test_split and cross_val_score. validate_final_model() performs model evaluation on the final model that was trained using the entire data set and prints out the cross_val_score. Finally, predictions() processes test files, extracts features, and uses the trained model (fModel) to predict activities, with main() sorting the results by filename and writing to predictions.txt.
   

### Set Up

Please inform our TA about the correct local project directory. This is the file format that I used to run the project. I had a folder named CSC396Lab1 that contains the training data, testing data, predictions.txt, and the model code. I implemented this project in Google Colab using Google Drive paths (/content/drive/MyDrive/CSC396Lab1/...). If running locally, update all file paths in the code to match your local directory structure. Make sure the process_train_files in the validation method takes the folder mc_lab1_train_dataset/train, the get_model for fModel gets mc_lab1_train_dataset/train, the process_train_files in validate_final_model method gets mc_lab1_train_dataset/train, the predicitions() in main gets the file mc_lab1_test_dataset/test_preprocessed, and the writeFile in main is getting predictions.txt
```text
CSC396Lab1
├─── training_files
│    └─── train
│         ├─── JOG
│         ├─── SCH
│         ├─── STD
│         ├─── STN
│         ├─── STU
│         └─── WAL
├─── testing_files
│    └─── test_preprocessed
│         ├─── acc_1.txt
│         ├─── acc_2.txt
│         └─── ... (test files)
├─── ModelNotebook.ipynb
└─── predictions.txt
```

### Requirements

```
  Create a conda environment with Python 3.9 or higher
  conda create -n lab_one_env python=3.9
  conda activate lab_one_env
  
  Install required packages
  pip install pandas numpy matplotlib scikit-learn scipy
  
  install all at once:
  pip install pandas==2.0.3 numpy==1.24.3 matplotlib==3.7.2 scikit-learn==1.3.0 scipy==1.11.1
```

Alternatively, if using Google Colab (as the code was originally designed for):
```
  No installation should be needed
  Upload the notebook and mount Google Drive
```

## HOW to Run the Code
```
  If running as a Jupyter notebook:
  1. Open ModelNotebook.ipynb in Jupyter or Google Colab
  2. Update file paths in the code to point to your data directories
  3. Run all cells
  
  If converted to a Python script (main.py):
  python main.py
  
  The code will:
  Train the model on data in training_files/train/
  Validate the model using cross-validation
  Generate predictions for files in testing_files/test_preprocessed/
  Output results to predictions.txt
  
  Update these paths in the code before running:
  validation(): "/content/drive/MyDrive/ActivityRecognition/training_files/train"
  fModel: "/content/drive/MyDrive/ActivityRecognition/testing_files/train"
  main(): "/content/drive/MyDrive/ActivityRecognition/testing_files/test_preprocessed"
  main(): "/content/drive/MyDrive/ActivityRecognition/predictions.txt"
```


