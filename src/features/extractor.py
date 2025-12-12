"""Feature extraction for emails"""
import re


class FeatureExtractor:
    """Extract features from email text"""
    
    @staticmethod
    def count_urls(text):
        """Count number of URLs in text"""
        urls = re.findall(r'http\S+|www\S+|https\S+', text)
        return len(urls)
    
    @staticmethod
    def count_email_addresses(text):
        """Count number of email addresses in text"""
        emails = re.findall(r'\S+@\S+', text)
        return len(emails)
    
    @staticmethod
    def has_suspicious_keywords(text):
        """Check for suspicious keywords common in spam"""
        suspicious_keywords = [
            'click here', 'urgent', 'verify', 'confirm', 'act now',
            'limited time', 'free', 'winner', 'congratulations',
            'claim', 'update', 'suspended'
        ]
        text_lower = text.lower()
        return sum(1 for kw in suspicious_keywords if kw in text_lower)
    
    @staticmethod
    def count_uppercase_ratio(text):
        """Calculate ratio of uppercase letters"""
        if len(text) == 0:
            return 0
        uppercase_count = sum(1 for c in text if c.isupper())
        return uppercase_count / len(text)
    
    @staticmethod
    def count_special_characters(text):
        """Count special characters"""
        special_chars = re.findall(r'[!@#$%^&*()_+=\-\[\]{};:\'",.<>?/\\|`~]', text)
        return len(special_chars)
    
    @staticmethod
    def count_digits(text):
        """Count digits in text"""
        return sum(1 for c in text if c.isdigit())
    
    @staticmethod
    def extract_features(text):
        """
        Extract all features from text
        
        Args:
            text: Email text
            
        Returns:
            Dictionary of features
        """
        return {
            'url_count': FeatureExtractor.count_urls(text),
            'email_count': FeatureExtractor.count_email_addresses(text),
            'suspicious_keywords': FeatureExtractor.has_suspicious_keywords(text),
            'uppercase_ratio': FeatureExtractor.count_uppercase_ratio(text),
            'special_char_count': FeatureExtractor.count_special_characters(text),
            'digit_count': FeatureExtractor.count_digits(text),
        }
