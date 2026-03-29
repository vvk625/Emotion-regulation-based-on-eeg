import numpy as np
import pickle
import os
import joblib 
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report 
from sklearn.preprocessing import StandardScaler
from scipy.signal import welch, iirfilter, lfilter, butter
from scipy.integrate import simpson 
import sys 
import time
import pandas as pd 

# --- CONFIGURATION ---
# IMPORTANT: Update this path to your local DEAP dataset location!
DATA_PATH = 'C:/USERS/vvkar/DOWNLOADS/DEAP-DATASET/data_preprocessed_python/' 
MODEL_FILENAME = 'best_svm_emotion_model.joblib'

# EEG data constants
NUM_EEG_CHANNELS = 32
SAMPLING_RATE = 128
NUM_CLASSES = 4
TEST_SIZE_PERCENT = 0.10   

# Define EEG Frequency Bands
BAND_DEFS = {
    'Delta': [0.5, 4],
    'Theta': [4, 8],
    'Alpha': [8, 13],
    'Beta': [13, 30],
    'Gamma': [30, 45],
}

# Emotion Labels
EMOTION_LABELS = {
    0: "Excited/Joy (HAHV)",
    1: "Calm/Relaxed (LAHV)", # Therapeutic Target
    2: "Sad/Depressed (LALV)",
    3: "Stressed/Anxious (HALV)",
}
EMOTION_NAMES = [EMOTION_LABELS[i] for i in range(NUM_CLASSES)]
ALL_CLASS_INDICES = list(EMOTION_LABELS.keys())


# Define a color palette for a modern, tech-focused look
COLOR_PALETTE = {
    'background': '#F0F0F0', 
    'primary': '#4CAF50',    
    'secondary': '#2196F3',  
    'warning': '#FF9800',    
    'error': '#F44336',      
    'text_dark': '#333333',
    'text_light': 'white',
    'border_color': '#CCCCCC',
    'exit_bg': '#C62828',    # Dark Red for Exit
}

# --- UTILITY & PREPROCESSING ---

def apply_eeg_preprocessing(eeg_data, sf=SAMPLING_RATE):
    """Applies only Bandpass and Notch filters, with NO artifact rejection."""
    
    processed_data = np.copy(eeg_data)
    
    # 1. Bandpass Filter ( )
    nyq = 0.5 * sf
    low_cut = 0.5 / nyq
    high_cut = 45.0 / nyq
    b_bp, a_bp = butter(4, [low_cut, high_cut], btype='band')
    
    # 2. Notch Filter (50 Hz power line noise)
    notch_freq = 50.0 
    b_notch, a_notch = iirfilter(2, [notch_freq - 1, notch_freq + 1], rs=1, btype='bandstop', fs=sf)

    for i in range(eeg_data.shape[0]):
        for ch in range(eeg_data.shape[1]):
            data = processed_data[i, ch, :]
            # Apply Bandpass
            data = lfilter(b_bp, a_bp, data)
            # Apply Notch filter
            data = lfilter(b_notch, a_notch, data)
            processed_data[i, ch, :] = data
    
    all_indices = np.ones(eeg_data.shape[0], dtype=bool)
    rejected_count = 0
    return processed_data, all_indices, rejected_count


def load_deap_data(data_path, num_subjects):
    """Loads and pre-processes EEG data and labels for training, printing status to console."""
    X_stack = []
    Y_stack = []
    
    if not os.path.isdir(data_path):
        print(f"ERROR: Data path not found: {data_path}. Please check DATA_PATH variable.")
        return None, None

    print(f"\n--- Data Loading: Starting to load {num_subjects} subjects... ---")

    for i in range(1, num_subjects + 1):
        filename = f"s{i:02d}.dat"
        filepath = os.path.join(data_path, filename)
        
        try:
            with open(filepath, 'rb') as f:
                subject_data = pickle.load(f, encoding='latin1')
            
            raw_eeg_data = subject_data['data'][:, :NUM_EEG_CHANNELS, :]
            raw_labels = subject_data['labels'][:, :2] 

            clean_eeg_data, clean_indices, rejected_count = apply_eeg_preprocessing(raw_eeg_data, SAMPLING_RATE)
            clean_labels = raw_labels
            
            print(f"  > Subject s{i:02d}: Loaded {raw_eeg_data.shape[0]} trials. All trials used after filtering.")

            X_stack.append(clean_eeg_data)
            Y_stack.append(clean_labels)

        except FileNotFoundError:
            if i <= num_subjects:
                print(f"  WARNING: File not found at {filepath}. Skipping subject.")
        except Exception as e:
            print(f"  ERROR loading {filename}: {e}")

    if not X_stack:
        print(f"FATAL ERROR: No data files loaded. Check data path.")
        return None, None
        
    X_all = np.concatenate(X_stack, axis=0)
    Y_all = np.concatenate(Y_stack, axis=0)
    
    print(f"--- Data Loading Complete. Total trials used for training: {X_all.shape[0]} ---")
    
    return X_all, Y_all


def create_four_quadrant_labels(Y_ratings):
    """Converts continuous Valence and Arousal ratings (1-9) into a 4-class label."""
    valence = Y_ratings[:, 0]
    arousal = Y_ratings[:, 1]
    
    valence_class = (valence > 5.0).astype(int) 
    arousal_class = (arousal > 5.0).astype(int) 
    
    Y_classes = np.zeros(Y_ratings.shape[0], dtype=int)
    
    Y_classes[(arousal_class == 1) & (valence_class == 1)] = 0 # HAHV (Excited/Joy)
    Y_classes[(arousal_class == 0) & (valence_class == 1)] = 1 # LAHV (Calm/Relaxed)
    Y_classes[(arousal_class == 0) & (valence_class == 0)] = 2 # LALV (Sad/Depressed)
    Y_classes[(arousal_class == 1) & (valence_class == 0)] = 3 # HALV (Stressed/Anxious)
    
    return Y_classes


def calculate_differential_entropy(data, sf, band):
    """
    Calculates the Differential Entropy (DE) in a given frequency band.
    """
    band = np.asarray(band)
    low, high = band
    
    nperseg = sf * 2
    freqs, psd = welch(data, sf, nperseg=nperseg)

    idx_band = np.logical_and(freqs >= low, freqs <= high)
    
    bp = simpson(psd[idx_band], freqs[idx_band])
    
    if bp > 0:
        de = 0.5 * np.log(bp)
    else:
        de = 0.0 
    
    return de

def extract_features(X_data):
    """
    Extracts Differential Entropy (DE) features for all trials and channels.
    """
    num_trials = X_data.shape[0]
    X_features = np.zeros((num_trials, NUM_EEG_CHANNELS * len(BAND_DEFS)))
    
    for i in range(num_trials):
        feature_index = 0
        for ch in range(NUM_EEG_CHANNELS):
            channel_data = X_data[i, ch, :]
            
            for band_name, band_range in BAND_DEFS.items():
                de = calculate_differential_entropy(channel_data, SAMPLING_RATE, band_range)
                X_features[i, feature_index] = de
                feature_index += 1
        
    return X_features


def plot_validation_metrics(y_true, y_pred, cv_acc, single_acc):
    """Generates a Matplotlib figure showing Confusion Matrix and Classification Report."""
    
    # CRITICAL FIX: Check for None validation data
    if y_true is None or y_pred is None or len(y_true) == 0:
        messagebox.showinfo("Error", "Validation metrics cannot be plotted because the test split was too small or contained no samples during training.")
        return
    
    # FIX: Pass explicit labels to handle missing classes in the small test set
    cm = confusion_matrix(y_true, y_pred, labels=ALL_CLASS_INDICES)
    
    report = classification_report(y_true, y_pred, 
                                   target_names=EMOTION_NAMES, 
                                   labels=ALL_CLASS_INDICES, 
                                   output_dict=True, 
                                   zero_division=0) 
    
    report_df = pd.DataFrame(report).transpose()
    report_text = report_df.iloc[:NUM_CLASSES, :-1].apply(lambda x: pd.to_numeric(x, errors='coerce').round(2).astype(str))
    report_text = report_text.to_string()

    # Use a larger figure size for better clarity in the "full-screen" context
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9))

    # --- Plot 1: Confusion Matrix ---
    im = ax1.matshow(cm, cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax1)
    ax1.set_xticks(np.arange(NUM_CLASSES))
    ax1.set_yticks(np.arange(NUM_CLASSES))
    ax1.set_xticklabels(EMOTION_NAMES, rotation=45, ha="left", fontsize=10)
    ax1.set_yticklabels(EMOTION_NAMES, fontsize=10)
    ax1.set_ylabel('True Label', fontsize=12)
    ax1.set_xlabel('Predicted Label', fontsize=12)
    ax1.set_title('Confusion Matrix', fontsize=16)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12)

    # --- Plot 2: Classification Report ---
    ax2.text(0.01, 0.99, f"Metrics on {int(TEST_SIZE_PERCENT*100)}% Held-Out Test Set:", 
             fontsize=14, fontweight='bold', va='top')
    ax2.text(0.01, 0.90, report_text, 
             fontsize=11, family='monospace', va='top')
             
    ax2.text(0.01, 0.50, f"SUMMARY ACCURACY:", fontsize=14, fontweight='bold', va='top')
    
    single_display = f"{single_acc*100:.2f}%" if isinstance(single_acc, float) else str(single_acc)

    ax2.text(0.01, 0.40, 
             f"Single-Run Test Accuracy: {single_display}", 
             fontsize=12, va='top')

    ax2.axis('off')
    
    plt.suptitle("Detailed Model Validation Report", fontsize=20, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# --- MODEL TRAINING CORE ---

def train_and_save_model_core(data_path, num_subjects):
    """Trains the SVM model, estimates accuracy using a held-out test set, and saves it."""
    
    print("\n--- Training Core: Starting feature extraction and model training... ---")
    
    X_all, Y_ratings = load_deap_data(data_path, num_subjects)
    if X_all is None:
        print("Training FAILED due to data loading issues.")
        return None

    print("Extracting features (Differential Entropy - DE)...")
    X_features = extract_features(X_all)
    Y_classes = create_four_quadrant_labels(Y_ratings)
    
    # 1. Prepare Data Split 
    if X_features.shape[0] < 10:
        print("Warning: Too few samples for a 10% test split. Skipping single-run accuracy calculation.")
        X_train_full = X_features
        Y_train_full = Y_classes
        single_run_accuracy = "N/A (Too few samples)"
        X_test_validation = None
        Y_test_validation = None
        Y_pred_validation = None
        scaler = StandardScaler()
        scaler.fit(X_train_full) 
    else:
        # Held-out 10% for the single-run metrics (Confusion Matrix, Precision, Recall, etc.)
        X_train_full, X_test_validation, Y_train_full, Y_test_validation = train_test_split(
            X_features, Y_classes, test_size=TEST_SIZE_PERCENT, random_state=42, stratify=Y_classes
        )
        
        # 2. Fit Scaler ONLY on the training data
        print("Fitting StandardScaler on training data...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_full)
        X_test_scaled = scaler.transform(X_test_validation) 
        
        # NOTE: CV CALCULATION IS KEPT (hidden)
        model_cv = SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=42)
        print("Performing 5-Fold Cross-Validation (result hidden)...")
        cv_scores = cross_val_score(model_cv, X_train_scaled, Y_train_full, cv=5, scoring='accuracy') 
        
        # 3. Calculate Single-Run Test Accuracy & Metrics (using scaled data)
        print("Calculating single-run test accuracy and metrics...")
        model_single_train = SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=42)
        model_single_train.fit(X_train_scaled, Y_train_full)
        
        Y_pred_validation = model_single_train.predict(X_test_scaled)
        single_run_accuracy = accuracy_score(Y_test_validation, Y_pred_validation)
        
    # 4. Train the final model on ALL data (Scaled)
    print("Training final SVM model on ALL scaled data...")
    final_scaler = StandardScaler()
    X_final_scaled = final_scaler.fit_transform(X_features)
    final_model = SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=42, verbose=False)
    final_model.fit(X_final_scaled, Y_classes)
    
    # 5. Save Model
    model_metadata = {
        'model': final_model,
        'scaler': final_scaler, 
        'feature_type': 'Differential Entropy (DE)', 
        'single_run_accuracy': single_run_accuracy, 
        'total_training_samples': X_features.shape[0],
        'train_class_counts': np.unique(Y_classes, return_counts=True),
        'preprocessing_used': [
            f'Bandpass Filter: 4th order Butterworth (0.5 - 45 Hz)', 
            f'Notch Filter: 2nd order IIR Bandstop (50 Hz)', 
            f'Feature Normalization: StandardScaler (Mean=0, Variance=1)', 
            f'Artifact Rejection: NONE (Completely Disabled)'
        ],
        'validation_X': X_test_validation, 
        'validation_Y_true': Y_test_validation,
        'validation_Y_pred': Y_pred_validation if 'Y_pred_validation' in locals() else None,
        'cv_accuracy': np.mean(cv_scores) if 'cv_scores' in locals() else 'N/A', 
    }
    
    if os.path.exists(MODEL_FILENAME):
        os.remove(MODEL_FILENAME)
        
    joblib.dump(model_metadata, MODEL_FILENAME)
    
    # Final confirmation print
    single_display = f"{single_run_accuracy:.4f}" if isinstance(single_run_accuracy, float) else str(single_run_accuracy)

    print(
        f"\n--- Training SUCCESS ---"
        f"\nFeature Type: Differential Entropy (DE) + StandardScaler"
        f"\nModel saved to {MODEL_FILENAME}."
        f"\nMetrics:"
        f"\n  Single-Run Test Accuracy ({int(TEST_SIZE_PERCENT*100)}% Held-Out): {single_display}"
        f"\n------------------------"
    )
    
    time.sleep(0.5) 
    return final_model


# --- TKINTER GUI IMPLEMENTATION ---

class EmotionAnalyzerApp:
    def __init__(self, master):
        self.master = master
        master.title("🧠 EEG Emotion Analyzer (Neuro-Tech Demo)")
        
        # Set main window size to be large (e.g., 800x600, or maximized using platform-specific calls)
        master.geometry("800x650")
        master.config(bg=COLOR_PALETTE['background'])
        master.option_add('*all.padding', 5) 

        self.model = None
        self.model_metadata = {}

        self.setup_gui()

    def load_model(self):
        """Attempts to load the model and its metadata."""
        try:
            model_data = joblib.load(MODEL_FILENAME)
            self.model = model_data['model']
            self.scaler = model_data['scaler'] 
            self.model_metadata = model_data
            return self.model
        except Exception:
            self.scaler = None
            return None

    def setup_gui(self):
        """Sets up the main graphical user interface elements."""
        self.main_frame = tk.Frame(self.master, bg='white', padx=20, pady=20, bd=2, relief=tk.RIDGE)
        self.main_frame.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")
        
        self.master.grid_columnconfigure(0, weight=1)
        self.master.grid_rowconfigure(0, weight=1)

        tk.Label(self.main_frame, text="EEG EMOTION CLASSIFIER", 
                 font=('Helvetica', 18, 'bold'), fg=COLOR_PALETTE['text_dark'], bg='white').grid(
                     row=0, column=0, columnspan=2, pady=(0, 20))

        self.status_label = tk.Label(self.main_frame, text="Initializing...", 
                                     font=('Consolas', 12, 'bold'), fg='gray', 
                                     bg='white', bd=1, relief=tk.SUNKEN, padx=10, pady=5)
        self.status_label.grid(row=1, column=0, columnspan=2, pady=(0, 20), sticky="ew")
        
        self.current_filepath = os.path.join(DATA_PATH, f"s{1:02d}.dat")
        self.current_analysis_data = None 

        tk.Label(self.main_frame, text="[ 1. Select Data ]", 
                 font=('Arial', 11, 'italic'), fg=COLOR_PALETTE['text_dark'], bg='white').grid(
                     row=2, column=0, columnspan=2, pady=(10, 5))

        self.select_button = tk.Button(self.main_frame, text="📂 Select .dat Subject File", command=self.select_file, 
                                       bg=COLOR_PALETTE['secondary'], fg=COLOR_PALETTE['text_light'], 
                                       width=35, font=('Arial', 10, 'bold'))
        self.select_button.grid(row=3, column=0, columnspan=2, pady=5)
        
        self.filepath_display = tk.Label(self.main_frame, text=f"Default: {os.path.basename(self.current_filepath)}", 
                                         wraplength=300, bg='white', font=('Arial', 9))
        self.filepath_display.grid(row=4, column=0, columnspan=2, sticky="w", padx=(10, 0))
        
        analysis_state = tk.DISABLED 
        self.analyze_button = tk.Button(self.main_frame, text="▶️ 2. RUN ANALYSIS (Predict States)", command=self.run_analysis, 
                                        bg=COLOR_PALETTE['warning'], fg=COLOR_PALETTE['text_light'], 
                                        state=analysis_state, width=35, font=('Arial', 10, 'bold'))
        self.analyze_button.grid(row=5, column=0, columnspan=2, pady=(15, 30))
        
        tk.Label(self.main_frame, text="[ 3. View Reports ]", 
                 font=('Arial', 11, 'italic'), fg=COLOR_PALETTE['text_dark'], bg='white').grid(
                     row=6, column=0, columnspan=2, pady=(5, 5))

        self.medical_report_button = tk.Button(self.main_frame, text="📊 User Report (Mental Health Focus)", 
                                               command=self.show_medical_report, state=tk.DISABLED, 
                                               width=35, bg=COLOR_PALETTE['primary'], fg=COLOR_PALETTE['text_light'], relief=tk.FLAT, font=('Arial', 10))
        self.medical_report_button.grid(row=7, column=0, columnspan=2, pady=5)
        
        self.model_report_button = tk.Button(self.main_frame, text="⚙️ Model Report (Technical Metrics)", 
                                             command=self.show_model_report, width=35, 
                                             bg=COLOR_PALETTE['secondary'], fg=COLOR_PALETTE['text_light'], relief=tk.FLAT, font=('Arial', 10))
        self.model_report_button.grid(row=8, column=0, columnspan=2, pady=5)
        
        # Exit Button for Main Window
        tk.Button(self.main_frame, text="🛑 EXIT APPLICATION", 
                  command=self.master.destroy, 
                  bg=COLOR_PALETTE['exit_bg'], fg=COLOR_PALETTE['text_light'], 
                  width=25, font=('Arial', 10, 'bold')).grid(row=10, column=0, columnspan=2, pady=(30, 5))

        tk.Label(self.main_frame, text="Tip: For high accuracy (goal 80%), train with num_subjects=32 in the main script.", 
                 fg='gray', font=('Arial', 8, 'italic'), bg='white').grid(
                     row=11, column=0, columnspan=2, pady=(15, 0))


    def update_status(self, message, color):
        """Updates the status label."""
        fg_color = COLOR_PALETTE.get(color.lower(), color)
        
        if hasattr(self, 'status_label'):
            self.status_label.config(text=message, fg=fg_color)
            self.master.update_idletasks() 

    def update_button_states(self, model_loaded, file_selected=True, analysis_complete=False):
        """Dynamically updates the states of the analysis and report buttons."""
        if model_loaded and file_selected:
            self.analyze_button.config(state=tk.NORMAL)
        else:
            self.analyze_button.config(state=tk.DISABLED)
            
        if analysis_complete:
            self.medical_report_button.config(state=tk.NORMAL)
        else:
            self.medical_report_button.config(state=tk.DISABLED)
        
        self.model_report_button.config(state=tk.NORMAL if model_loaded else tk.DISABLED)


    def select_file(self):
        """Opens a dialog to select a single .dat file."""
        initialdir = DATA_PATH if os.path.isdir(DATA_PATH) else "/"
        filepath = filedialog.askopenfilename(
            initialdir=initialdir,
            title="Select a DEAP Subject Data File (e.g., s01.dat)",
            filetypes=(("DAT files", "*.dat"), ("All files", "*.*"))
        )
        if filepath:
            self.current_filepath = filepath
            self.filepath_display.config(text=f"File: {os.path.basename(filepath)}")
            self.update_button_states(self.model is not None, file_selected=True, analysis_complete=False)

    def run_analysis(self):
        """Loads data, runs prediction, and stores results."""
        if not self.model:
            messagebox.showerror("Error", "Model is not loaded. Please ensure training completed successfully.")
            return

        if not hasattr(self, 'scaler') or self.scaler is None:
            messagebox.showerror("Error", "Feature Scaler is not loaded. Cannot run prediction.")
            return

        self.update_status("Analyzing file...", 'secondary')
        self.master.update_idletasks()

        try:
            # 1. Load Data
            with open(self.current_filepath, 'rb') as f:
                subject_data = pickle.load(f, encoding='latin1')
            
            raw_eeg_data = subject_data['data'][:, :NUM_EEG_CHANNELS, :]
            raw_labels = subject_data['labels'][:, :2] 
            
            # 2. Preprocessing (Filtering)
            print("Analysis Step: Applying pre-processing filters (Bandpass & Notch)...")
            clean_eeg_data, clean_indices, rejected_count = apply_eeg_preprocessing(raw_eeg_data, SAMPLING_RATE)
            
            if clean_eeg_data.shape[0] == 0:
                 messagebox.showerror("Error", "FATAL: No trials remain (data may be corrupt). Analysis terminated.")
                 self.update_status("Analysis failed.", 'error')
                 return

            # 3. Feature Extraction (DE)
            self.update_status("Extracting features (DE)...", 'warning')
            X_features = extract_features(clean_eeg_data)
            
            # 4. Feature Scaling (CRITICAL STEP)
            X_scaled = self.scaler.transform(X_features)
            
            # 5. Prediction
            predictions = self.model.predict(X_scaled)
            actual_labels = create_four_quadrant_labels(raw_labels) 

            # 6. Store Results
            self.current_analysis_data = {
                'predictions': predictions,
                'actual_labels': actual_labels,
                'filename': os.path.basename(self.current_filepath),
                'rejected_trials': 0, 
                'analysis_status': "Filtered & Scaled Data Used",
            }
            
            self.update_status("Analysis Complete. View Reports below.", 'primary')
            self.update_button_states(True, True, analysis_complete=True)
            
            self.generate_report(predictions, actual_labels, show_plot=False) 
            
        except Exception as e:
            messagebox.showerror("Analysis Error", f"An unexpected error occurred during analysis: {e}")
            self.update_status("Analysis failed.", 'error')
            self.medical_report_button.config(state=tk.DISABLED)

    def show_medical_report(self):
        """Displays a simulated user-friendly report in a new window."""
        if not self.current_analysis_data:
            messagebox.showerror("Error", "Please run analysis first.")
            return

        data = self.current_analysis_data
        predictions = data['predictions']
        filename = data['filename']
        total_clean_trials = len(predictions)
        analysis_status = data['analysis_status']
        
        pred_counts = np.bincount(predictions, minlength=NUM_CLASSES)
        
        if total_clean_trials == 0:
            calm_relaxed_ratio = 0
            stressed_anxious_ratio = 0
        else:
            calm_relaxed_ratio = pred_counts[1] / total_clean_trials
            stressed_anxious_ratio = pred_counts[3] / total_clean_trials
        
        report_window = tk.Toplevel(self.master)
        report_window.title(f"User Mental Health Report: {filename}")
        report_window.geometry("800x600") # Large size for report screen
        
        tk.Label(report_window, text="EEG EMOTION REGULATION ANALYSIS", font=('Arial', 18, 'bold'), fg='#004D40').pack(pady=15)
        
        summary = (
            f"Analysis Status: **{analysis_status}**\n"
            f"Analyzed Subject File: {filename}\n"
            f"Total Trials Analyzed: {total_clean_trials}\n\n"
            f"**Primary Focus: Emotion Regulation**\n"
            f"Your brain activity during this session showed:\n\n"
            f"Therapeutic State (Calm/Relaxed): **{calm_relaxed_ratio:.1%}** of trials.\n"
            f"Risk State (Stressed/Anxious): **{stressed_anxious_ratio:.1%}** of trials.\n\n"
        )
        
        if stressed_anxious_ratio > calm_relaxed_ratio and stressed_anxious_ratio > 0.3:
            recommendation = "Recommendation: High stress/anxiety activity observed. Focus on increasing **Calm/Relaxed** states through biofeedback."
            color = 'red'
        else:
            recommendation = "Recommendation: Good balance observed. Continue practicing self-regulation techniques."
            color = 'green'
            
        tk.Label(report_window, text=summary, justify=tk.LEFT, font=('Arial', 12)).pack(padx=20, anchor='w')
        tk.Label(report_window, text=recommendation, justify=tk.LEFT, font=('Arial', 12, 'italic'), fg=color, wraplength=700).pack(padx=20, pady=20, anchor='w')

        # Control buttons container
        button_frame = tk.Frame(report_window, bg='white')
        button_frame.pack(pady=10)

        tk.Button(button_frame, text="Show Detailed Prediction Graph (Figure 1)", 
                  command=lambda: self.generate_report(predictions, data['actual_labels'], show_plot=True),
                  bg='#757575', fg='white', relief=tk.RAISED, font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=10)
                  
        tk.Button(button_frame, text="❌ Close Report", 
                  command=report_window.destroy, 
                  bg=COLOR_PALETTE['exit_bg'], fg=COLOR_PALETTE['text_light'], 
                  width=15, font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=10)


    def show_model_report(self):
        """Displays the model's technical metrics, showing only single-run accuracy."""
        metadata = self.model_metadata
        
        if not metadata:
            messagebox.showerror("Error", "Model metadata not loaded.")
            return

        report_window = tk.Toplevel(self.master)
        report_window.title("Model Performance Metrics (Technical Report)")
        report_window.geometry("800x600") # Large size for report screen
        
        tk.Label(report_window, text="SVM MODEL TECHNICAL REPORT", font=('Arial', 18, 'bold'), fg='#3F51B5').pack(pady=15)
        
        single_acc = metadata.get('single_run_accuracy', 'N/A')
        total_samples = metadata.get('total_training_samples', 'N/A')
        train_counts_arr = metadata['train_class_counts']
        preprocessing = metadata.get('preprocessing_used', ['N/A'])
        feature_type = metadata.get('feature_type', 'Band Power (Old)')
        
        # --- Format Accuracies ---
        single_acc_display = f"{single_acc*100:.2f}%" if isinstance(single_acc, float) else str(single_acc)

        # Format preprocessing details
        preprocessing_details = '\n'.join([f"- {step}" for step in preprocessing])

        # Format class counts (weights are simply 'balanced')
        class_details = ""
        if len(train_counts_arr) == 2:
            for cls, count in zip(train_counts_arr[0], train_counts_arr[1]):
                class_details += f"  - Class {cls} ({EMOTION_LABELS[cls]}): {count} samples\n"

        report_text = (
            f"Model Type: Support Vector Machine (SVM) - Kernel: Linear\n"
            f"Feature Type: **{feature_type}**\n"
            f"Total Training Samples: {total_samples} trials (used to train the final model)\n"
            f"\n**Model Test Accuracy ({int(TEST_SIZE_PERCENT*100)}% Held-Out):** **{single_acc_display}**\n"
            f"\n--- Data Preprocessing Pipeline (Applied During Training) ---\n"
            f"{preprocessing_details}\n"
            f"\n--- Training Class Distribution ---\n"
            f"{class_details}"
            f"Class Weighting Strategy: 'balanced' (automated weight calculation)"
        )
            
        tk.Label(report_window, text=report_text, justify=tk.LEFT, font=('Arial', 12), wraplength=750).pack(padx=20, anchor='w')

        # Control buttons container
        button_frame = tk.Frame(report_window, bg='white')
        button_frame.pack(pady=20)
        
        # Button to show Confusion Matrix and Classification Report (Removed lambda, used explicit function)
        y_true = metadata.get('validation_Y_true')
        y_pred = metadata.get('validation_Y_pred')
        
        if y_true is not None and y_pred is not None and len(y_true) > 0:
             tk.Button(button_frame, text="📊 Show Detailed Validation Metrics (CM, F1)", 
                       command=lambda: plot_validation_metrics(
                           y_true, 
                           y_pred, 
                           metadata.get('cv_accuracy', 'N/A'), 
                           metadata['single_run_accuracy']
                       ),
                       bg='#00796B', fg=COLOR_PALETTE['text_light'], relief=tk.RAISED, font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=10)
        else:
             tk.Label(button_frame, text=f"NOTE: Detailed Validation Metrics Not Available (Too few samples for test split).", 
                       fg='gray', font=('Arial', 9, 'italic'), bg='white').pack(side=tk.LEFT, padx=10)
        
        # ADDED: Close button
        tk.Button(button_frame, text="❌ Close Report", 
                  command=report_window.destroy, 
                  bg=COLOR_PALETTE['exit_bg'], fg=COLOR_PALETTE['text_light'], 
                  width=15, font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=10)


    def generate_report(self, predictions, actual_labels, show_plot=True):
        """Generates a detailed Matplotlib report and conditionally shows it."""
        
        if show_plot:
            pred_counts = np.bincount(predictions, minlength=NUM_CLASSES)
            labels = [EMOTION_LABELS.get(i, f'Class {i}') for i in range(NUM_CLASSES)]
            
            # Use larger figure size for better viewing
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9))
            
            # 1. Predicted Emotion Distribution (Bar Chart)
            ax1.bar(labels, pred_counts, color=['#FF6347', '#3CB371', '#4682B4', '#FFA500'])
            ax1.set_title("Predicted Emotion Distribution", fontsize=18)
            ax1.set_ylabel("Number of Trials", fontsize=14)
            ax1.tick_params(axis='x', rotation=45, labelsize=12)
            ax1.grid(axis='y', linestyle='--')
            
            # 2. Pie Chart
            dominant_label = EMOTION_LABELS[np.argmax(pred_counts)]
            correct_predictions = np.sum(predictions == actual_labels)
            total_trials = len(predictions)
            subject_accuracy = correct_predictions / total_trials
            
            ax2.pie(pred_counts, labels=labels, autopct='%1.1f%%', startangle=90, 
                      colors=['#FF6347', '#3CB371', '#4682B4', '#FFA500'],
                      wedgeprops={'edgecolor': 'black'})
            ax2.set_title("Predicted Proportion of Emotional States", fontsize=18)
            ax2.axis('equal') 

            plt.suptitle(f"EEG Emotion Analysis Report: {os.path.basename(self.current_filepath)}", fontsize=22, fontweight='bold')
            
            insight_text = (
                f"MODEL PREDICTION INSIGHTS:\n"
                f"Dominant Predicted State: {dominant_label}\n"
                f"Trial-by-Trial Accuracy (vs. Self-Report): {subject_accuracy*100:.2f}%\n"
            )
            
            fig.text(0.5, 0.01, insight_text, ha='center', wrap=True, fontsize=14, 
                      bbox=dict(facecolor='lightgray', alpha=0.5, boxstyle='round,pad=0.5'))

            plt.tight_layout(rect=[0, 0.1, 1, 0.95]) 
            plt.show()


if __name__ == '__main__':
    root = tk.Tk()
    
    app = EmotionAnalyzerApp(root)
    
    model_exists = os.path.exists(MODEL_FILENAME)
    
    if not model_exists:
        print("----------------------------------------------------------")
        print("NO MODEL FOUND: Starting one-time demo training (4 subjects).")
        print("Check console for progress. The GUI will become active when finished.")
        print("----------------------------------------------------------")
        
        trained_model = train_and_save_model_core(DATA_PATH, num_subjects=4)
        
        if trained_model:
            app.model = trained_model
            app.load_model()
        
    else:
        app.load_model()
    
    if app.model:
        app.update_status("Model Status: READY", 'primary') 
        app.update_button_states(model_loaded=True, file_selected=True, analysis_complete=False)
    else:
        app.update_status("Model Status: FAILED TO LOAD/TRAIN. Check data path in config.", 'error')
        app.update_button_states(model_loaded=False, file_selected=False, analysis_complete=False)
        
    root.mainloop()
