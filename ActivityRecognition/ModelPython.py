
# Required Imports
import pandas as pd  # Data manipulation and analysis
import math  # Mathematical functions
import numpy as np  # Numerical computing and array operations
import matplotlib.pyplot as plt  # Plotting and visualization
import os  # Operating system interface for file operations
from sklearn.ensemble import RandomForestClassifier  # Random Forest classifier model
from sklearn.model_selection import train_test_split  # Split data into train and test sets
from scipy.signal import find_peaks  # Peak detection in signals
from sklearn.metrics import classification_report, confusion_matrix  # Model evaluation metrics
from sklearn.model_selection import cross_val_score, KFold  # Cross-validation tools
from sklearn.utils.class_weight import compute_sample_weight  # Compute sample weights for imbalanced data
from scipy.fft import rfft, rfftfreq  # Fast Fourier Transform for frequency analysis

# This gets the data from the training files and puts it into a data frame
def process_file(filePath):
  data = []  # Initialize empty list to store parsed data rows
  try:
    with open(filePath, 'r') as file:  # Open file in read mode
      check = 0  # Flag to start reading data after '@' symbol
      for line in file:  # Iterate through each line in the file
        if check > 0:  # Only process lines after '@' symbol is found
          cleanLine = line.strip().split(',')  # Remove whitespace and split by comma
          cleanLine[0] = float(cleanLine[0].strip())  # Convert timestamp to float
          cleanLine[1] = float(cleanLine[1].strip())  # Convert x-axis acceleration to float
          cleanLine[2] = float(cleanLine[2].strip())  # Convert y-axis acceleration to float
          cleanLine[3] = float(cleanLine[3].strip())  # Convert z-axis acceleration to float
          data.append(cleanLine)  # Add processed row to data list
        if '@' in line:  # Check if line contains '@' marker
          check = 1  # Set flag to start reading data on next iteration
      file.close()  # Close the file

  except FileNotFoundError:  # Handle case where file doesn't exist
    print("File was not found")
  except Exception as e:  # Handle any other exceptions
    print("An error has occurred: {e}")
  columns = ["Timestamps","x","y","z"]  # Define column names for DataFrame
  df = pd.DataFrame(data,columns=columns)  # Create DataFrame from data list
  return df  # Return the DataFrame

# This gets the data from the test files and creates a dataFrame with it
def process_pred_file(filePath):
  data = []  # Initialize empty list to store parsed data rows
  try:
    with open(filePath, 'r') as file:  # Open file in read mode
      check = 0  # Unused flag variable (kept for consistency)
      for line in file:  # Iterate through each line in the file
          cleanLine = line.strip().split(',')  # Remove whitespace and split by comma
          cleanLine[0] = float(cleanLine[0].strip())  # Convert timestamp to float
          cleanLine[1] = float(cleanLine[1].strip())  # Convert x-axis acceleration to float
          cleanLine[2] = float(cleanLine[2].strip())  # Convert y-axis acceleration to float
          cleanLine[3] = float(cleanLine[3].strip())  # Convert z-axis acceleration to float
          data.append(cleanLine)  # Add processed row to data list
      file.close()  # Close the file

  except FileNotFoundError:  # Handle case where file doesn't exist
    print("File was not found")
  except Exception as e:  # Handle any other exceptions
    print("An error has occurred: {e}")
  columns = ["Timestamps","x","y","z"]  # Define column names for DataFrame
  df = pd.DataFrame(data,columns=columns)  # Create DataFrame from data list
  return df  # Return the DataFrame

# processor for the training files
def process_train_files(folderPath):
  x_train = []  # Initialize list to store feature vectors
  y_train = []  # Initialize list to store activity labels

  for acc in os.listdir(folderPath):  # Loop through each activity folder (JOG, WAL, etc.)
    accFolder = os.path.join(folderPath,acc)  # Create full path to activity folder

    if os.path.isdir(accFolder):  # Check if it's a directory (not a file)

      for file in os.listdir(accFolder):  # Loop through each file in the activity folder
        if file.endswith(".txt"):  # Only process text files
          filepath = os.path.join(accFolder,file)  # Create full path to the file
          df = process_file(filepath)  # Read and parse the file into a DataFrame
          features = get_features(df)  # Extract feature vector from the DataFrame
          x_train.append(features)  # Add features to training data
          y_train.append(acc)  # Add activity label to training labels

  return np.array(x_train), np.array(y_train)  # Return features and labels as numpy arrays

# writes the output to the predictions.txt file
def writeFile(filePath,preds):
  with open(filePath,"w") as f:  # Open file in write mode (clears existing content)
    pass  # Do nothing, just clear the file
  with open(filePath,"a") as f:  # Open file in append mode
    for pred in preds:  # Loop through each prediction

      text = pred[0] + ", " + pred[1] + "\n"  # Format as "filename, activity\n"
      f.write(text)  # Write the formatted prediction to file
  f.close()  # Close the file
  return  # Return (no value)

def peak_features(check, Timestamps, df):
    # normalize signal
    check_norm = (check - check.mean()) / (check.std() + 1e-6)  # Normalize signal to zero mean and unit variance (add small value to avoid division by zero)
    peaks, properties = find_peaks(check_norm, prominence=0.6)  # Find peaks with minimum prominence of 0.6
    num_peaks = len(peaks)  # Count the number of peaks detected

    if num_peaks < 2:  # If fewer than 2 peaks found
        return [0, 0, 0, 0]  # Return zeros for all peak features

    peak_times = Timestamps.iloc[peaks].values / 1e9  # Convert peak timestamps from nanoseconds to seconds
    intervals = np.diff(peak_times)  # Calculate time intervals between consecutive peaks

    mean_interval = np.mean(intervals)  # Calculate mean time between peaks
    std_interval = np.std(intervals)  # Calculate standard deviation of peak intervals
    mean_prominence = np.mean(properties["prominences"])  # Calculate mean prominence of peaks
    duration = (df["Timestamps"].iloc[-1] - df["Timestamps"].iloc[0]) / 1e9  # Calculate total signal duration in seconds
    peaks_per_second = num_peaks / duration  # Calculate peak frequency (peaks per second)

    return [peaks_per_second, mean_interval, std_interval, mean_prominence]  # Return all peak-based features

def dominant_frequency(signal,Timestamps):
  time_sec = Timestamps / 1e9  # Convert timestamps from nanoseconds to seconds
  duration = time_sec.iloc[-1]-time_sec.iloc[0]  # Calculate total duration of signal
  sampling_rate = len(signal) / duration  # Calculate sampling rate (samples per second)

  fft_vals = np.abs(rfft(signal))  # Compute FFT and take absolute values (magnitude spectrum)
  freqs = rfftfreq(len(signal), d=1/sampling_rate)  # Generate corresponding frequency values

  fft_vals[0] = 0  # Remove DC component (zero frequency)
  return freqs[np.argmax(fft_vals)]  # Return frequency with maximum magnitude

# gets the features to train the model on
def get_features(df):
  features = []  # Initialize empty list to store all features
  magnitude = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)  # Calculate acceleration magnitude from x, y, z components

  for feature in [df['x'],df['y'],df['z'],magnitude]:  # Loop through x, y, z axes and magnitude
    features.append(feature.mean())  # Add mean value
    features.append(feature.std())  # Add standard deviation
    features.append(feature.min())  # Add minimum value
    features.append(feature.max())  # Add maximum value
    features.append(feature.var())  # Add variance
    rms = np.sqrt(np.mean(feature**2))  # Calculate root mean square
    features.append(rms)  # Add RMS value


  peaks = peak_features(magnitude,df["Timestamps"],df)  # Extract peak-based features from magnitude signal
  features.extend(peaks)  # Add all peak features to feature list
  domFreq = dominant_frequency(magnitude,df["Timestamps"])  # Calculate dominant frequency from magnitude signal
  features.append(domFreq)  # Add dominant frequency to feature list

  return features  # Return complete feature vector

def validation():
  x,y = process_train_files("/content/drive/MyDrive/CSC396Lab1/mc_lab1_train_dataset/train")  # Load all training data and labels
  x_train,x_val,y_train,y_val = train_test_split(x,y,test_size=0.30,stratify=y)  # Split into 70% train and 30% validation, maintaining class distribution
  model = RandomForestClassifier(n_estimators=400,max_depth=None,min_samples_split=4,class_weight="balanced")  # Initialize Random Forest with 400 trees, balanced class weights
  model.fit(x_train,y_train)  # Train model on training set
  y_pred = model.predict(x_val)  # Make predictions on validation set
  print("Validation accuracy:",model.score(x_val,y_val),"\n")  # Print validation accuracy
  scores = cross_val_score(model,x,y,cv=5)  # Perform 5-fold cross-validation on full dataset
  print("Cross Val Accuracy",scores.mean())  # Print mean cross-validation accuracy
  print("Cross Val Scores",scores)  # Print individual fold scores

  print("Classification Report:\n", classification_report(y_val,y_pred))  # Print detailed per-class metrics
  print("Confusion Matrix:\n", confusion_matrix(y_val,y_pred))  # Print confusion matrix


validation()  # Execute validation function

def train_model(folderPath):
  x_train, y_train = process_train_files(folderPath)  # Load all training data and labels from folder
  model = RandomForestClassifier(n_estimators = 400, max_depth=None,min_samples_split=4, class_weight="balanced")  # Initialize Random Forest with 400 trees, balanced class weights
  model.fit(x_train,y_train)  # Train model on entire training dataset
  return model  # Return trained model

def get_model(folderPath):
  model = train_model(folderPath)  # Train model using data from specified folder
  return model  # Return the trained model

fModel = get_model("/content/drive/MyDrive/CSC396Lab1/mc_lab1_train_dataset/train")  # Train final model on all training data and store as global variable

def predictions(folderPath):
  preds = []  # Initialize empty list to store predictions
  for fileName in os.listdir(folderPath):  # Loop through each file in test folder
    filePath = os.path.join(folderPath,fileName)  # Create full path to test file
    df = process_pred_file(filePath)  # Read and parse test file into DataFrame
    features = get_features(df)  # Extract features from test data
    prediction = fModel.predict([features])  # Predict activity using trained model
    preds.append([fileName,prediction[0]])  # Store filename and predicted activity

  return preds  # Return list of all predictions

def validate_final_model(model):
    x, y = process_train_files("/content/drive/MyDrive/CSC396Lab1/mc_lab1_train_dataset/train")  # Load all training data and labels

    # K-fold cross-validation on the actual model
    scores = cross_val_score(model, x, y, cv=5)  # Perform 5-fold cross-validation on the final model
    print("Cross Val Accuracy for fModel:", scores.mean())  # Print mean cross-validation accuracy
    print("Cross Val Scores:", scores)  # Print individual fold scores

# Validate it
validate_final_model(fModel)  # Run cross-validation on the final trained model

def main():
  preds = predictions("/content/drive/MyDrive/CSC396Lab1/mc_lab1_test_dataset/test_preprocessed")  # Get predictions for all test files
  for x in range(len(preds)):  # Loop through each prediction
    preds[x].append(int(preds[x][0].strip("acc_").strip(".txt")))  # Extract file number from filename and add as third element

  preds = sorted(preds,key=lambda x: x[2])  # Sort predictions by file number
  for x in range(len(preds)):  # Loop through sorted predictions
    preds[x].pop(2)  # Remove the file number (no longer needed)
  writeFile("/content/drive/MyDrive/CSC396Lab1/predictions.txt",preds)  # Write predictions to output file

main()  # Execute main function
