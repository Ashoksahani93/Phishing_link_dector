
import pandas as pd
import numpy as np
import re
import urllib.parse
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder


from urllib.parse import urlparse
import tldextract
import ipaddress

class PhishingURLDetector:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        
    def extract_url_features(self, url):
        """
        Extract features from URL for ML model
        Based on research papers about phishing detection
        """
        features = {}
        
        parsed_url = urlparse(url)
    
        features['url_length'] = len(url)
        features['host_length'] = len(parsed_url.netloc)
        features['path_length'] = len(parsed_url.path)
    
        features['num_dots'] = url.count('.')
        features['num_hyphens'] = url.count('-')
        features['num_at'] = url.count('@')
        features['num_question'] = url.count('?')
        features['num_percent'] = url.count('%')
        features['num_ampersand'] = url.count('&')
        features['num_hash'] = url.count('#')
        features['num_equal'] = url.count('=')
        features['num_underscore'] = url.count('_')
        features['num_tilde'] = url.count('~')
        
        features['num_digits'] = sum(c.isdigit() for c in url)
        features['num_digits_host'] = sum(c.isdigit() for c in parsed_url.netloc)
        
        features['uses_https'] = 1 if parsed_url.scheme == 'https' else 0
        features['uses_http'] = 1 if parsed_url.scheme == 'http' else 0
        
        features['has_ip'] = 1 if self._has_ip_address(url) else 0
        features['num_subdomains'] = parsed_url.netloc.count('.')
        features['num_directories'] = parsed_url.path.count('/') if parsed_url.path else 0
        
        extracted = tldextract.extract(url)
        features['tld_length'] = len(extracted.suffix)
        features['is_common_tld'] = 1 if extracted.suffix in ['com', 'org', 'net', 'edu', 'gov'] else 0
        
        suspicious_words = ['login', 'signin', 'banking', 'account', 'verify', 'secure', 
                           'webscr', 'password', 'confirm', 'click', 'update', 'paypal',
                           'ebay', 'amazon', 'google', 'apple', 'microsoft', 'facebook']
        features['suspicious_words_count'] = sum(1 for word in suspicious_words if word in url.lower())
       
        features['entropy'] = self._calculate_entropy(url)
        short_url_services = ['bit.ly', 'goo.gl', 'tinyurl', 'ow.ly', 'is.gd', 'buff.ly',
                             'adf.ly', 'shorte.st', 'bc.vc', 'adfly', 'shorten']
        features['is_short_url'] = 1 if any(service in url for service in short_url_services) else 0
        
        features['has_double_slash'] = 1 if '//' in parsed_url.path else 0
        
        return features
    
    def _has_ip_address(self, url):
        """Check if URL contains IP address"""
        hostname = urlparse(url).netloc
        if ':' in hostname:
            hostname = hostname.split(':')[0]
        try:
            ipaddress.ip_address(hostname)
            return True
        except:
            return False
    
    def _calculate_entropy(self, string):
        """Calculate Shannon entropy of a string"""
        prob = [float(string.count(c)) / len(string) for c in set(string)]
        entropy = -sum([p * np.log2(p) for p in prob if p > 0])
        return entropy
    
    def prepare_dataset(self, data_path=None):
        """
        Prepare dataset for training
        If no dataset provided, use sample data
        """
        if data_path and os.path.exists(data_path):
            df = pd.read_csv(data_path)
        else:
            print("Using sample dataset for demonstration...")
            df = self._create_sample_dataset()
        features_list = []
        labels = []
        
        for idx, row in df.iterrows():
            url = row['url']
            label = row['label'] 
            features = self.extract_url_features(url)
            features_list.append(features)
            labels.append(label)
        features_df = pd.DataFrame(features_list)
        self.feature_names = features_df.columns.tolist()
        
        return features_df, np.array(labels)
    
    def _create_sample_dataset(self):
        """Create a sample dataset for demonstration"""
        data = {
            'url': [
                'https://www.google.com/search?q=python',
                'https://github.com/user/repository',
                'https://stackoverflow.com/questions/123',
                'https://www.amazon.com/product/123',
                'https://www.microsoft.com/en-us/',
                'https://www.apple.com/macbook',
                'https://www.paypal.com/signin',
                'https://www.netflix.com/login',
                'https://www.instagram.com/user',
                'https://www.linkedin.com/in/profile',
                'http://secure-login-facebook.com/verify',
                'https://apple-icloud-verify.com/update',
                'http://192.168.1.100/paypal/login',
                'https://google-account-confirm.com/password',
                'http://amaz0n-sale.com/checkout?id=123',
                'https://m1crosoft-update.com/security',
                'http://netfl1x-premium.com/login.php',
                'https://bankofamerica-securelogin.com/',
                'http://bit.ly/amazon-sale-redirect',
                'https://account-verification-g00gle.com/'
            ],
            'label': [0,0,0,0,0,0,0,0,0,0,  
                     1,1,1,1,1,1,1,1,1,1]   
        }
        
        return pd.DataFrame(data)
    
    def train_model(self, X, y):
        """
        Train Random Forest classifier
        """
        print("Training model...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['Legitimate', 'Phishing']))
        return accuracy
    
    def predict_url(self, url):
        """
        Predict if a single URL is phishing
        """
        if self.model is None:
            raise ValueError("Model not trained. Train or load model first.")
        features = self.extract_url_features(url)
        features_df = pd.DataFrame([features])
        for feature in self.feature_names:
            if feature not in features_df.columns:
                features_df[feature] = 0
        
        features_df = features_df[self.feature_names]
    
        prediction = self.model.predict(features_df)[0]
        probability = self.model.predict_proba(features_df)[0]
        
        result = {
            'url': url,
            'prediction': 'Phishing' if prediction == 1 else 'Legitimate',
            'phishing_probability': float(probability[1]),
            'legitimate_probability': float(probability[0]),
            'features': features
        }
        
        return result
    
    def save_model(self, filename='phishing_detector_model.pkl'):
        """Save trained model"""
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filename)
        print(f"Model saved as {filename}")
    
    def load_model(self, filename='phishing_detector_model.pkl'):
        """Load trained model"""
        model_data = joblib.load(filename)
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        print(f"Model loaded from {filename}")


class PhishingDetectorGUI:
    """GUI for phishing URL detector"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Phishing URL Detector - Educational Tool")
        self.root.geometry("800x600")
        
        self.detector = PhishingURLDetector()
        self.setup_ui()
        
    def setup_ui(self):
        self.root.configure(bg='#f0f0f0')
        header_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        tk.Label(header_frame, text="🔒 Phishing URL Detector", 
                font=('Arial', 18, 'bold'), bg='#2c3e50', fg='white'
                ).pack(pady=20)
        
        tk.Label(header_frame, text="Machine Learning Based Detection - Educational Purpose", 
                font=('Arial', 10), bg='#2c3e50', fg='#ecf0f1'
                ).pack()
        main_frame = tk.Frame(self.root, bg='#f0f0f0', padx=20, pady=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        input_frame = tk.LabelFrame(main_frame, text="Enter URL to Analyze", 
                                   font=('Arial', 12, 'bold'), bg='#f0f0f0')
        input_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.url_var = tk.StringVar()
        url_entry = tk.Entry(input_frame, textvariable=self.url_var, 
                            font=('Arial', 11), width=60)
        url_entry.pack(pady=10, padx=10, fill=tk.X)
        button_frame = tk.Frame(main_frame, bg='#f0f0f0')
        button_frame.pack(pady=10)
        
        tk.Button(button_frame, text="🔍 Analyze URL", 
                 command=self.analyze_url, bg='#3498db', fg='white',
                 font=('Arial', 10, 'bold'), padx=20, pady=8
                 ).pack(side=tk.LEFT, padx=5)
        
        tk.Button(button_frame, text="📊 Train Model", 
                 command=self.train_model, bg='#2ecc71', fg='white',
                 font=('Arial', 10), padx=20, pady=8
                 ).pack(side=tk.LEFT, padx=5)
        
        tk.Button(button_frame, text="📁 Load Model", 
                 command=self.load_model, bg='#9b59b6', fg='white',
                 font=('Arial', 10), padx=20, pady=8
                 ).pack(side=tk.LEFT, padx=5)
        
        tk.Button(button_frame, text="💾 Save Model", 
                 command=self.save_model, bg='#e67e22', fg='white',
                 font=('Arial', 10), padx=20, pady=8
                 ).pack(side=tk.LEFT, padx=5)
        results_frame = tk.LabelFrame(main_frame, text="Analysis Results", 
                                     font=('Arial', 12, 'bold'), bg='#f0f0f0')
        results_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        scrollbar = tk.Scrollbar(results_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.results_text = tk.Text(results_frame, height=15, width=80,
                                   font=('Consolas', 10), yscrollcommand=scrollbar.set)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        scrollbar.config(command=self.results_text.yview)
        self.status_var = tk.StringVar()
        self.status_var.set("Ready - Enter a URL to analyze")
        status_bar = tk.Label(self.root, textvariable=self.status_var, 
                             relief=tk.SUNKEN, anchor=tk.W, bg='#34495e', fg='white')
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        try:
            if os.path.exists('phishing_detector_model.pkl'):
                self.detector.load_model()
                self.status_var.set("Ready - Model loaded successfully")
        except:
            pass
    
    def analyze_url(self):
        """Analyze a single URL"""
        url = self.url_var.get().strip()
        
        if not url:
            messagebox.showerror("Error", "Please enter a URL")
            return
        if not url.startswith(('http://', 'https://')):
            url = 'http://' + url
        
        self.status_var.set(f"Analyzing: {url[:50]}...")
        self.root.update()
        
        try:
            result = self.detector.predict_url(url)
            self.results_text.delete(1.0, tk.END)
            if result['prediction'] == 'Phishing':
                color = 'red'
                emoji = '⚠️'
            else:
                color = 'green'
                emoji = '✅'
            
            self.results_text.insert(1.0, f"{emoji} ANALYSIS RESULT: {result['prediction']}\n")
            self.results_text.insert(2.0, "="*60 + "\n\n")
            self.results_text.insert(3.0, f"📋 URL: {result['url']}\n\n")
            self.results_text.insert(4.0, f"🔢 Phishing Probability: {result['phishing_probability']:.2%}\n")
            self.results_text.insert(5.0, f"✅ Legitimate Probability: {result['legitimate_probability']:.2%}\n\n")
            self.results_text.insert(6.0, "🔍 KEY FEATURES EXTRACTED:\n")
            self.results_text.insert(7.0, "-"*40 + "\n")
            
            features = result['features']
            suspicious_features = []
            if features.get('has_ip', 0):
                suspicious_features.append("Contains IP address")
            if features.get('is_short_url', 0):
                suspicious_features.append("Uses URL shortening service")
            if features.get('num_at', 0) > 0:
                suspicious_features.append("Contains @ symbol")
            if features.get('suspicious_words_count', 0) > 2:
                suspicious_features.append("Multiple suspicious keywords")
            if features.get('num_subdomains', 0) > 3:
                suspicious_features.append("Too many subdomains")
            if features.get('uses_http', 0) and not features.get('uses_https', 0):
                suspicious_features.append("Uses HTTP (not HTTPS)")
            
            if suspicious_features:
                self.results_text.insert(8.0, "⚠️ SUSPICIOUS INDICATORS FOUND:\n")
                for feature in suspicious_features:
                    self.results_text.insert(tk.END, f"   • {feature}\n")
            else:
                self.results_text.insert(8.0, "✅ No obvious suspicious indicators found\n")
            
            self.status_var.set(f"Analysis complete: {result['prediction']}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to analyze URL: {str(e)}")
            self.status_var.set("Error analyzing URL")
    
    def train_model(self):
        """Train the model with sample data"""
        self.status_var.set("Training model with sample data...")
        self.root.update()
        
        try:
            X, y = self.detector.prepare_dataset()
            accuracy = self.detector.train_model(X, y)
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(1.0, f"✅ MODEL TRAINING COMPLETE\n")
            self.results_text.insert(2.0, "="*60 + "\n\n")
            self.results_text.insert(3.0, f"📊 Accuracy: {accuracy:.2%}\n")
            self.results_text.insert(4.0, f"📈 Features extracted: {len(self.detector.feature_names)}\n")
            self.results_text.insert(5.0, f"🤖 Model: Random Forest Classifier\n\n")
            if self.detector.model:
                importance = self.detector.model.feature_importances_
                indices = np.argsort(importance)[-10:]  
                
                self.results_text.insert(6.0, "🔝 TOP 10 IMPORTANT FEATURES:\n")
                self.results_text.insert(7.0, "-"*40 + "\n")
                
                for i in indices[::-1]:
                    feat_name = self.detector.feature_names[i]
                    feat_imp = importance[i]
                    self.results_text.insert(tk.END, f"• {feat_name}: {feat_imp:.4f}\n")
            
            self.status_var.set("Model training completed successfully")
            
        except Exception as e:
            messagebox.showerror("Error", f"Training failed: {str(e)}")
            self.status_var.set("Training failed")
    
    def load_model(self):
        """Load pre-trained model"""
        try:
            self.detector.load_model()
            self.status_var.set("Model loaded successfully")
            messagebox.showinfo("Success", "Model loaded successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
    
    def save_model(self):
        """Save trained model"""
        if self.detector.model is None:
            messagebox.showwarning("Warning", "No model to save. Train a model first.")
            return
        
        try:
            self.detector.save_model()
            self.status_var.set("Model saved successfully")
            messagebox.showinfo("Success", "Model saved successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save model: {str(e)}")


def main():
    """Main function"""
    import tkinter as tk
    from tkinter import messagebox
    import os
    
    print("\n" + "="*60)
    print("PHISHING URL DETECTOR - EDUCATIONAL TOOL")
    print("Machine Learning Based Detection System")
    print("="*60)
    print("\n⚠️  DISCLAIMER:")
    print("This tool is for EDUCATIONAL PURPOSES ONLY")
    print("Do not use for actual security decisions")
    print("Always verify URLs through official channels")
    print("="*60)
    root = tk.Tk()
    app = PhishingDetectorGUI(root)
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{800}x{600}+{x}+{y}')
    
    root.mainloop()
if __name__ == "__main__":
    required_packages = ['pandas', 'numpy', 'scikit-learn', 'joblib', 'tldextract']
    
    print("Checking dependencies...")
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            print(f"Missing: {package}")
            print(f"Install with: pip install {package}")
    try:
        import tkinter as tk
        from tkinter import messagebox
    except ImportError:
        print("Tkinter not available. Using console version...")
        detector = PhishingURLDetector()
        X, y = detector.prepare_dataset()
        detector.train_model(X, y)
        test_urls = [
            'https://www.google.com',
            'http://secure-login-facebook.com/verify',
            'https://github.com',
            'http://bit.ly/suspicious-link'
        ]
        
        print("\n" + "="*60)
        print("TESTING SAMPLE URLs")
        print("="*60)
        
        for url in test_urls:
            result = detector.predict_url(url)
            print(f"\nURL: {url}")
            print(f"Prediction: {result['prediction']}")
            print(f"Phishing Probability: {result['phishing_probability']:.2%}")
        
        print("\n" + "="*60)
        print("EDUCATIONAL PURPOSE ONLY")
        print("This is a demonstration of ML for phishing detection")
        print("="*60)
    
    else:
        main()