"""Main spam filter interface"""
from .models import NaiveBayesClassifier, SVMClassifier, BertClassifier
from .preprocessing import EmailCleaner
from .features import FeatureExtractor


class SpamFilter:
    """Main interface for spam filtering"""
    
    def __init__(self, model='bert', device='cpu'):
        """
        Initialize spam filter
        
        Args:
            model: Model type ('naive_bayes', 'svm', or 'bert')
            device: Device to use ('cpu' or 'cuda')
        """
        self.model_type = model
        self.cleaner = EmailCleaner()
        self.feature_extractor = FeatureExtractor()
        
        if model == 'naive_bayes':
            self.model = NaiveBayesClassifier()
        elif model == 'svm':
            self.model = SVMClassifier()
        elif model == 'bert':
            self.model = BertClassifier(device=device)
        else:
            raise ValueError(f"Unknown model: {model}")
    
    def preprocess(self, text):
        """
        Preprocess email text
        
        Args:
            text: Raw email text
            
        Returns:
            Cleaned text
        """
        return self.cleaner.clean(text)
    
    def train(self, X, y):
        """
        Train the model
        
        Args:
            X: Training texts
            y: Training labels
        """
        X_cleaned = self.cleaner.clean_batch(X)
        self.model.train(X_cleaned, y)
    
    def predict(self, text):
        """
        Predict if text is spam
        
        Args:
            text: Email text
            
        Returns:
            1 if spam, 0 if ham
        """
        cleaned = self.preprocess(text)
        prediction = self.model.predict([cleaned])
        return prediction[0]
    
    def predict_proba(self, text):
        """
        Get probability estimates
        
        Args:
            text: Email text
            
        Returns:
            [P(ham), P(spam)]
        """
        cleaned = self.preprocess(text)
        proba = self.model.predict_proba([cleaned])
        return proba[0]
    
    def get_features(self, text):
        """
        Extract features from text
        
        Args:
            text: Email text
            
        Returns:
            Dictionary of features
        """
        return self.feature_extractor.extract_features(text)
