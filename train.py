import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertModel, AdamW
import numpy as np
import json
import os
from sklearn.metrics import accuracy_score

# --------------------- DATASET ---------------------
class ReutersDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# --------------------- MODEL ---------------------
class DistilBERTClassifier(nn.Module):
    def __init__(self, num_classes):
        super(DistilBERTClassifier, self).__init__()
        self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        hidden_state = outputs.last_hidden_state
        pooled_output = hidden_state[:, 0]  # CLS token
        output = self.dropout(pooled_output)
        return self.classifier(output)

# --------------------- SAMPLE DATA ---------------------
def create_sample_data():
    categories = [
        "corporate-earnings", "mergers-acquisitions", "management-changes",
        "product-launches", "legal-cases", "economic-indicators", "financial-markets",
        "technology-innovation", "energy-markets", "government-policy", "international-trade",
        "labor-employment", "real-estate", "healthcare", "retail-consumer", "transportation",
        "agriculture", "defense", "entertainment", "telecom", "cryptocurrency", "startups",
        "venture-capital", "sustainability", "education", "cybersecurity", "climate-change",
        "artificial-intelligence", "e-commerce", "social-media", "automotive-industry",
        "sports-business", "travel-tourism", "space-technology", "insurance", "food-industry",
        "pharmaceuticals", "biotechnology", "mining-metals", "fashion-luxury",
        "banking", "finance", "media-communications", "public-relations", "aviation",
        "infrastructure", "logistics"
    ]
    
    templates = [
        "{} reports record Q{} earnings of ${} million.",
        "{} merges with {} in ${} billion deal.",
        "{} announces new {} product launch.",
        "{} faces legal action over {} claims.",
        "{} unveils AI-driven {} innovation.",
        "{} secures funding from {} for ${} million.",
        "{} introduces new sustainability initiative in {} sector.",
        "{} expands operations into {} market.",
        "{} partners with {} for next-gen {} solution.",
        "{} receives government approval for {} project."
    ]
    
    companies = ["Apple", "Microsoft", "Google", "Amazon", "Tesla", "Meta", "Netflix", 
                "Intel", "IBM", "Oracle", "Cisco", "Qualcomm", "Samsung", "Sony", "Zoom",
                "SpaceX", "PayPal", "NVIDIA", "Adobe", "Airbnb", "Uber", "Lyft",
                "JPMorgan", "Goldman Sachs", "Pfizer", "Coca-Cola", "Nike", "Toyota", "Shell"]
    
    train_texts, train_labels, test_texts, test_labels = [], [], [], []
    total_samples = 8000  # Increased for more data
    split = int(total_samples * 0.8)
    
    for i in range(total_samples):
        category_idx = i % len(categories)
        company1 = np.random.choice(companies)
        company2 = np.random.choice(companies)
        template = np.random.choice(templates)
        text = template.format(company1, np.random.randint(1, 5), np.random.randint(10, 1000), company2)
        
        if i < split:
            train_texts.append(text)
            train_labels.append(category_idx)
        else:
            test_texts.append(text)
            test_labels.append(category_idx)
    
    os.makedirs('model', exist_ok=True)
    with open('model/categories.json', 'w') as f:
        json.dump({i: cat for i, cat in enumerate(categories)}, f)
    
    print(f"Created dataset with {len(train_texts)} train and {len(test_texts)} test samples.")
    return (train_texts, train_labels), (test_texts, test_labels), categories

# --------------------- TRAINING ---------------------
def train_model():
    (train_texts, train_labels), (test_texts, test_labels), categories = create_sample_data()
    num_classes = len(categories)
    
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBERTClassifier(num_classes=num_classes)
    
    train_dataset = ReutersDataset(train_texts, train_labels, tokenizer)
    test_dataset = ReutersDataset(test_texts, test_labels, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    optimizer = AdamW(model.parameters(), lr=3e-5)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    total_batches = len(train_loader)
    
    print("\nTraining started...\n")
    epochs = 2  # Updated from 1 to 2
    for epoch in range(epochs):
        total_loss = 0
        for i, batch in enumerate(train_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress = (i + 1) / total_batches * 100
            print(f"\rEpoch [{epoch+1}/{epochs}] - {progress:.1f}% complete", end="")
        
        print(f"\nEpoch {epoch+1} completed. Avg Loss: {total_loss/total_batches:.4f}")
    
    # --------------------- EVALUATION ---------------------
    model.eval()
    predictions, true_labels = [], []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs, dim=1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(true_labels, predictions)
    print(f"\nTest Accuracy: {accuracy*100:.2f}%")
    
    # Save model
    torch.save(model.state_dict(), 'model/distilbert_demo.pth')
    print("✅ Model training completed and saved successfully!")

if __name__ == "__main__":
    train_model()
