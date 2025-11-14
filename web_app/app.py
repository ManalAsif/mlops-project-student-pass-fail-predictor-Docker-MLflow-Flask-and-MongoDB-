from flask import Flask, request, jsonify, render_template
from pymongo import MongoClient
import mlflow
import mlflow.sklearn
import os

app = Flask(__name__)

# MongoDB connection
mongo_client = MongoClient(os.getenv('MONGO_URI', 'mongodb://mongo:27017/'))
db = mongo_client['cheating_detection']
predictions_collection = db['predictions']

# MLflow setup
mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow_server:5000'))
model = mlflow.sklearn.load_model("models:/cheating_detector/latest")
model_name = "cheating_detector"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = data.get('features', [])
    
    prediction = model.predict([features])
    result = {
        'prediction': int(prediction[0]),
        'model_name': model_name,
        'features': features
    }
    
    predictions_collection.insert_one(result.copy())
    
    return jsonify(result), 200

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'model_name': model_name
    }), 200

@app.route('/history', methods=['GET'])
def history():
    predictions = list(predictions_collection.find({}, {'_id': 0}).limit(10))
    return jsonify({'predictions': predictions}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)