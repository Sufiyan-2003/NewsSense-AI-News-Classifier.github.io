from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, DistilBertModel
import json
import numpy as np
import os

app = Flask(__name__)

# -------------------- MODEL --------------------
class DistilBERTClassifier(nn.Module):
    def __init__(self, num_classes):
        super(DistilBERTClassifier, self).__init__()
        self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        hidden_state = outputs.last_hidden_state
        pooled_output = hidden_state[:, 0]
        output = self.dropout(pooled_output)
        return self.classifier(output)

# -------------------- NEWS CLASSIFIER --------------------
class NewsClassifier:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.load_model()
    
    def load_model(self):
        """Load the trained model and tokenizer"""
        try:
            # Load category mapping
            with open('model/categories.json', 'r') as f:
                self.categories = json.load(f)
            
            self.num_classes = len(self.categories)
            
            # ✅ Load tokenizer safely
            self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
            
            # Load model weights
            self.model = DistilBERTClassifier(self.num_classes)
            self.model.load_state_dict(torch.load('model/distilbert_reuters.pth', map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            
            print("✅ Model and tokenizer loaded successfully!")
        
        except Exception as e:
            print(f"⚠️ Error loading model: {e}")
            self.setup_demo_mode()
    
    def setup_demo_mode(self):
        """Setup demo mode with sample categories and fallback tokenizer"""
        self.categories = {
            str(i): cat for i, cat in enumerate([
                "corporate-earnings", "mergers-acquisitions", "technology-innovation",
                "financial-markets", "economic-indicators", "product-launches"
            ])
        }
        self.num_classes = len(self.categories)
        
        # ✅ Initialize tokenizer even in demo mode
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.model = DistilBERTClassifier(self.num_classes).to(self.device)
        self.model.eval()
        
        print("🚀 Running in demo mode with sample categories")
    
    def predict(self, text):
        """Predict category for input text"""
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=256,
                return_tensors='pt'
            )
            
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            
            # Run model inference
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probabilities = torch.softmax(outputs, dim=1)
                prediction = torch.argmax(outputs, dim=1).item()
                confidence = torch.max(probabilities).item()
            
            category = self.categories.get(str(prediction), "unknown")
            
            # Top 3 predictions
            top_probs, top_indices = torch.topk(probabilities, 3)
            top_categories = [
                {
                    'category': self.categories.get(str(idx.item()), "unknown"),
                    'confidence': f"{prob.item():.3f}"
                }
                for prob, idx in zip(top_probs[0], top_indices[0])
            ]
            
            return {
                'predicted_category': category,
                'confidence': f"{confidence:.3f}",
                'top_predictions': top_categories,
                'status': 'success'
            }
        
        except Exception as e:
            return {
                'predicted_category': 'error',
                'confidence': '0.000',
                'top_predictions': [],
                'status': 'error',
                'message': str(e)
            }

# -------------------- FLASK ROUTES --------------------
classifier = NewsClassifier()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({'status': 'error', 'message': 'Please enter some text'})
        if len(text) < 10:
            return jsonify({'status': 'error', 'message': 'Text too short. Please enter at least 10 characters.'})
        
        result = classifier.predict(text)
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Prediction error: {str(e)}'})

@app.route('/categories')
def get_categories():
    return jsonify({
        'categories': list(classifier.categories.values()),
        'total_categories': len(classifier.categories)
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
