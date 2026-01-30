from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import numpy as np
import os

app = Flask(__name__)


def load_dataset():
    file_path = os.path.join(os.path.dirname(__file__), 'Dataset3.csv')
    df = pd.read_csv(file_path)
    print("\nDistribusi Kelas Awal:")
    print(df['Kelayakan Pakan (SNI)'].value_counts())
    return df

df = load_dataset()

X = df.iloc[:, 1:-1]  
y = df.iloc[:, -1]     

le = LabelEncoder()
y_encoded = le.fit_transform(y)

scaler = StandardScaler()
X_normalized = scaler.fit_transform(X)

smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X_normalized, y_encoded)
print("\nDistribusi Kelas Setelah SMOTE:")
print(pd.Series(y_smote).value_counts())

svm_model = SVC(random_state=42, probability=True, class_weight='balanced')
svm_model.fit(X_smote, y_smote)

y_pred = svm_model.predict(X_smote)
print("\nClassification Report:")
print(classification_report(y_smote, y_pred, target_names=le.classes_))

print("\nConfusion Matrix:")
print(confusion_matrix(y_smote, y_pred))

def find_feed_by_name(feed_name):
    feed_name_lower = feed_name.lower()
    matches = df[df['NAMA '].str.lower().str.contains(feed_name_lower)]
    
    if len(matches) == 0:
        return None
    
    return matches.iloc[0]

@app.route('/')
def index():
    all_feeds = df['NAMA '].tolist()
    return render_template('index.html', all_feeds=all_feeds)

@app.route('/search_feeds', methods=['GET'])
def search_feeds():
    query = request.args.get('q', '').lower()
    if query:
        results = df[df['NAMA '].str.lower().str.contains(query)]['NAMA '].tolist()
    else:
        results = []
    return jsonify(results)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        feed_name = request.form['feed_name']
        feed_data = find_feed_by_name(feed_name)
        
        if feed_data is None:
            return jsonify({
                'error': 'Pakan tidak ditemukan',
                'suggestion': 'Pastikan nama pakan sudah benar'
            })
        
        features = feed_data[1:-1].values.reshape(1, -1)
        features_normalized = scaler.transform(features)
        
        prediction_encoded = svm_model.predict(features_normalized)
        prediction = le.inverse_transform(prediction_encoded)[0]
        probabilities = svm_model.predict_proba(features_normalized)[0]
        
        result = {
            'feed_name': feed_data['NAMA '],
            'prediction': prediction,
            'confidence': {
                'Layak': float(probabilities[0]),
                'Tidak Layak': float(probabilities[1])
            },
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