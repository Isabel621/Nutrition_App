from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load dataset
def load_dataset():
    file_path = os.path.join(os.path.dirname(__file__), 'Dataset3.csv')
    return pd.read_csv(file_path)

df = load_dataset()

# Preprocessing data
X = df.iloc[:, 1:-1]  # Fitur: Kadar Air hingga Fosfor
y = df.iloc[:, -1]     # Target: Kelayakan Pakan

# Label Encoding untuk target
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Normalisasi fitur
scaler = StandardScaler()
X_normalized = scaler.fit_transform(X)

# Handle imbalance dengan SMOTE
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_normalized, y_encoded)

# Train model SVM
svm_model = SVC(random_state=42, probability=True)
svm_model.fit(X_smote, y_smote)

# Fungsi untuk mencari pakan berdasarkan nama
def find_feed_by_name(feed_name):
    feed_name_lower = feed_name.lower()
    matches = df[df['NAMA '].str.lower().str.contains(feed_name_lower)]
    
    if len(matches) == 0:
        return None
    
    # Ambil yang paling cocok (pertama)
    feed_data = matches.iloc[0]
    return feed_data

@app.route('/')
def index():
    # Daftar semua nama pakan untuk dropdown
    all_feeds = df['NAMA '].tolist()
    return render_template('index.html', all_feeds=all_feeds)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil input dari form
        feed_name = request.form['feed_name']
        
        # Cari data pakan berdasarkan nama
        feed_data = find_feed_by_name(feed_name)
        
        if feed_data is None:
            return jsonify({
                'error': 'Pakan tidak ditemukan',
                'suggestion': 'Pastikan nama pakan sudah benar'
            })
        
        # Ambil fitur-fitur numerik
        features = feed_data[1:-1].values.reshape(1, -1)
        
        # Normalisasi fitur
        features_normalized = scaler.transform(features)
        
        # Prediksi
        prediction_encoded = svm_model.predict(features_normalized)
        prediction = le.inverse_transform(prediction_encoded)[0]
        
        # Probabilitas
        probabilities = svm_model.predict_proba(features_normalized)[0]
        
        # Format hasil
        result = {
            'feed_name': feed_data['NAMA '],
            'prediction': prediction,
            'confidence': float(np.max(probabilities)),
            'features': {
                'Kadar Air (%)': float(feed_data['Kadar Air (%)']),
                'Protein (%)': float(feed_data['Protein (%)']),
                'Lemak (%)': float(feed_data['Lemak (%)']),
                'Serat (%)': float(feed_data['Serat (%)']),
                'Abu (%)': float(feed_data['Abu (%)']),
                'Kalsium (%)': float(feed_data['Kalsium (%)']),
                'Fosfor (%)': float(feed_data['Fosfor (%)'])
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)