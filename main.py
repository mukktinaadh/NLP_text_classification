import json
from collections import Counter
import re

class SimpleTextClassifier:
    def __init__(self):
        self.positive_words = {
            'amazing', 'wonderful', 'excellent', 'great', 'fantastic', 'love', 
            'perfect', 'outstanding', 'brilliant', 'superb', 'good', 'best',
            'awesome', 'beautiful', 'wonderful', 'delighted', 'happy'
        }
        self.negative_words = {
            'terrible', 'awful', 'bad', 'poor', 'horrible', 'hate', 'worst',
            'disappointing', 'useless', 'defective', 'fail', 'broken', 'sad',
            'unhappy', 'disappointed', 'waste'
        }
        
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.split()
    
    def classify_text(self, text):
        """Classify text as positive or negative"""
        words = self.preprocess_text(text)
        
        positive_count = sum(1 for w in words if w in self.positive_words)
        negative_count = sum(1 for w in words if w in self.negative_words)
        
        if positive_count > negative_count:
            return 1, positive_count, negative_count
        else:
            return 0, positive_count, negative_count
    
    def generate_test_data(self):
        """Generate test data"""
        test_samples = [
            ("This product is amazing and wonderful", 1),
            ("I love this great item", 1),
            ("Excellent quality and fantastic service", 1),
            ("Outstanding experience highly recommend", 1),
            ("Perfect product exactly what I needed", 1),
            ("This product is terrible and awful", 0),
            ("I hate this bad item", 0),
            ("Poor quality and horrible service", 0),
            ("Disappointing experience do not recommend", 0),
            ("Defective product waste of money", 0),
        ]
        return test_samples
    
    def evaluate(self, test_data):
        """Evaluate model on test data"""
        correct = 0
        results = []
        
        print("\n" + "="*70)
        print("TEXT CLASSIFICATION RESULTS")
        print("="*70)
        print(f"{'Text':<50} {'Actual':<8} {'Predicted':<8} {'Status':<10}")
        print("-"*70)
        
        for text, actual_label in test_data:
            predicted_label, pos_count, neg_count = self.classify_text(text)
            is_correct = predicted_label == actual_label
            
            if is_correct:
                correct += 1
            
            status = "✓ CORRECT" if is_correct else "✗ WRONG"
            label_name_actual = "Positive" if actual_label == 1 else "Negative"
            label_name_pred = "Positive" if predicted_label == 1 else "Negative"
            
            # Truncate text for display
            display_text = text[:47] + "..." if len(text) > 50 else text
            
            print(f"{display_text:<50} {label_name_actual:<8} {label_name_pred:<8} {status:<10}")
            
            results.append({
                'text': text,
                'actual': label_name_actual,
                'predicted': label_name_pred,
                'correct': is_correct,
                'positive_score': pos_count,
                'negative_score': neg_count
            })
        
        accuracy = (correct / len(test_data)) * 100
        
        print("-"*70)
        print(f"\nAccuracy: {correct}/{len(test_data)} = {accuracy:.2f}%")
        print("="*70 + "\n")
        
        return results, accuracy

    def run_pipeline(self):
        """Execute classification pipeline"""
        print("\n" + "="*70)
        print("SIMPLE TEXT CLASSIFICATION PIPELINE")
        print("="*70)
        
        # Generate test data
        print("\n📝 Loading test data...")
        test_data = self.generate_test_data()
        print(f"✓ Loaded {len(test_data)} test samples")
        
        # Evaluate
        print("\n🤖 Classifying texts...")
        results, accuracy = self.evaluate(test_data)
        
        # Save results
        output_file = 'classification_results.json'
        with open(output_file, 'w') as f:
            json.dump({
                'accuracy': accuracy,
                'total_samples': len(test_data),
                'results': results
            }, f, indent=2)
        
        print(f"✓ Results saved to '{output_file}'")
        
        # Summary statistics
        print("\n" + "="*70)
        print("SUMMARY STATISTICS")
        print("="*70)
        print(f"Total Samples Classified: {len(test_data)}")
        print(f"Correct Predictions: {sum(1 for r in results if r['correct'])}")
        print(f"Incorrect Predictions: {sum(1 for r in results if not r['correct'])}")
        print(f"Overall Accuracy: {accuracy:.2f}%")
        
        positive_count = sum(1 for _, label in test_data if label == 1)
        negative_count = sum(1 for _, label in test_data if label == 0)
        print(f"Positive Samples: {positive_count}")
        print(f"Negative Samples: {negative_count}")
        print("="*70 + "\n")
        
        print("✓ Pipeline Complete!")

if __name__ == "__main__":
    classifier = SimpleTextClassifier()
    classifier.run_pipeline()
