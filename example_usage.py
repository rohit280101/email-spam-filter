#!/usr/bin/env python3
"""
Example script demonstrating how to use the Email Spam Filter
"""

import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from src.spam_filter import SpamFilter


def main():
    """Main example function"""
    
    print("=" * 60)
    print("Email Spam Filter - Example Usage")
    print("=" * 60)
    
    # Initialize the filter with different models
    print("\n1. Initializing SpamFilter with BERT model...")
    filter_bert = SpamFilter(model='bert', device='cpu')
    print("   ✓ BERT model initialized")
    
    print("\n2. Initializing SpamFilter with Naive Bayes model...")
    filter_nb = SpamFilter(model='naive_bayes')
    print("   ✓ Naive Bayes model initialized")
    
    print("\n3. Initializing SpamFilter with SVM model...")
    filter_svm = SpamFilter(model='svm')
    print("   ✓ SVM model initialized")
    
    # Example emails
    spam_email = """
    URGENT! You have won $1,000,000! Click here to claim your prize now!
    This is a limited time offer. Act fast before it expires.
    """
    
    ham_email = """
    Hi John,
    
    Thanks for the meeting yesterday. I've attached the project proposal
    as discussed. Please review and let me know your feedback.
    
    Best regards,
    Sarah
    """
    
    # Preprocess example
    print("\n4. Preprocessing email text...")
    cleaned_spam = filter_bert.preprocess(spam_email)
    cleaned_ham = filter_bert.preprocess(ham_email)
    print("   ✓ Email preprocessing complete")
    
    # Get features example
    print("\n5. Extracting features from email...")
    features_spam = filter_bert.get_features(spam_email)
    features_ham = filter_bert.get_features(ham_email)
    print(f"   ✓ Features extracted for spam email: {len(features_spam)} features")
    print(f"   ✓ Features extracted for ham email: {len(features_ham)} features")
    
    # Training data example (synthetic)
    print("\n6. Training with sample data...")
    X_train = [
        "Win free money now!",
        "Limited time offer, click here",
        "Hello, how are you?",
        "Thanks for your email",
        "Get rich quick schemes",
        "Meeting scheduled for tomorrow"
    ]
    y_train = [1, 1, 0, 0, 1, 0]  # 1 = spam, 0 = ham
    
    filter_bert.train(X_train, y_train)
    print("   ✓ Model training complete")
    
    # Prediction example
    print("\n7. Making predictions...")
    pred_spam = filter_bert.predict(spam_email)
    pred_ham = filter_bert.predict(ham_email)
    
    print(f"   Spam email prediction: {'SPAM' if pred_spam else 'HAM'}")
    print(f"   Ham email prediction: {'SPAM' if pred_ham else 'HAM'}")
    
    # Probability predictions
    print("\n8. Getting prediction probabilities...")
    prob_spam = filter_bert.predict_proba(spam_email)
    prob_ham = filter_bert.predict_proba(ham_email)
    
    print(f"   Spam email - Ham: {prob_spam[0]:.2%}, Spam: {prob_spam[1]:.2%}")
    print(f"   Ham email - Ham: {prob_ham[0]:.2%}, Spam: {prob_ham[1]:.2%}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
