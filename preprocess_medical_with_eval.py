
# Updated Medical Dataset Preprocessor with Benchmark Integration
# Now includes MedQA-style evaluation data generation

import os
import pandas as pd
import json
import csv
from PIL import Image
import base64
import hashlib
import re
from pathlib import Path
import requests
from datasets import load_dataset
import random
from tqdm import tqdm

class MedicalDatasetProcessorWithBenchmarks:
    def __init__(self, input_dataset_path, output_csv_path):
        self.input_path = input_dataset_path
        self.output_csv = output_csv_path
        self.processed_data = []

        # Medical benchmark data
        self.benchmark_data = []

    def download_medical_benchmarks(self):
        """Download and prepare standard medical benchmarks"""
        print("Downloading standard medical benchmarks...")

        # Download MedQA dataset
        try:
            print("Loading MedQA dataset...")
            medqa_dataset = load_dataset("bigbio/med_qa", "med_qa_en_4_options_bigbio_qa")

            # Process MedQA data
            for split in ['train', 'validation', 'test']:
                if split in medqa_dataset:
                    for i, example in enumerate(medqa_dataset[split]):
                        if i >= 100:  # Limit to 100 examples per split
                            break

                        benchmark_entry = {
                            'id': f'medqa_{split}_{i}',
                            'source': 'MedQA',
                            'split': split,
                            'question': example.get('question', ''),
                            'choices': example.get('choices', []),
                            'answer': example.get('correct_answer', ''),
                            'explanation': example.get('rationale', ''),
                            'medical_domain': 'general_medical',
                            'difficulty': 'professional',
                            'question_type': 'multiple_choice'
                        }
                        self.benchmark_data.append(benchmark_entry)

            print(f"✓ Added {len(self.benchmark_data)} MedQA examples")

        except Exception as e:
            print(f"Could not download MedQA: {e}")
            self.create_mock_benchmark_data()

    def create_mock_benchmark_data(self):
        """Create mock benchmark data for testing"""
        print("Creating mock benchmark data...")

        mock_medqa_questions = [
            {
                'question': 'A 45-year-old patient presents with chest pain radiating to the left arm. What is the most appropriate initial diagnostic test?',
                'choices': ['A) Chest X-ray', 'B) ECG', 'C) Echocardiogram', 'D) Cardiac catheterization'],
                'answer': 'B',
                'explanation': 'ECG is the most appropriate initial test for suspected acute coronary syndrome.',
                'domain': 'cardiology'
            },
            {
                'question': 'Which of the following is the first-line treatment for type 2 diabetes mellitus?',
                'choices': ['A) Insulin', 'B) Metformin', 'C) Sulfonylureas', 'D) Thiazolidinediones'],
                'answer': 'B',
                'explanation': 'Metformin is the first-line treatment for type 2 diabetes unless contraindicated.',
                'domain': 'endocrinology'
            },
            {
                'question': 'A wound showing purulent discharge and surrounding erythema most likely indicates:',
                'choices': ['A) Normal healing', 'B) Bacterial infection', 'C) Allergic reaction', 'D) Dehydration'],
                'answer': 'B',
                'explanation': 'Purulent discharge and erythema are classic signs of bacterial infection.',
                'domain': 'wound_care'
            }
        ]

        for i, q in enumerate(mock_medqa_questions):
            benchmark_entry = {
                'id': f'mock_medqa_{i}',
                'source': 'Mock_MedQA',
                'split': 'test',
                'question': q['question'],
                'choices': q['choices'],
                'answer': q['answer'],
                'explanation': q['explanation'],
                'medical_domain': q['domain'],
                'difficulty': 'professional',
                'question_type': 'multiple_choice'
            }
            self.benchmark_data.append(benchmark_entry)

        print(f"✓ Created {len(mock_medqa_questions)} mock benchmark examples")

    def validate_image(self, image_path):
        """Validate if image can be opened and processed"""
        try:
            with Image.open(image_path) as img:
                img.verify()
            return True
        except Exception:
            return False

    def create_medical_qa_format(self, image_path, text_content):
        """Create structured Q&A format for medical training"""
        image_filename = os.path.basename(image_path)

        # Medical question templates with evaluation focus
        question_templates = [
            {
                'question': 'What medical condition is visible in this image?',
                'type': 'diagnosis',
                'difficulty': 'intermediate'
            },
            {
                'question': 'Describe the clinical findings in this medical image.',
                'type': 'description', 
                'difficulty': 'basic'
            },
            {
                'question': 'What treatment approach would you recommend for this condition?',
                'type': 'treatment',
                'difficulty': 'advanced'
            },
            {
                'question': 'What are the key diagnostic features visible in this image?',
                'type': 'diagnosis',
                'difficulty': 'intermediate'  
            },
            {
                'question': 'What stage of healing/progression is shown in this image?',
                'type': 'assessment',
                'difficulty': 'intermediate'
            }
        ]

        qa_pairs = []

        # Create multiple training examples per image-text pair
        for i, template in enumerate(question_templates[:3]):

            # Enhanced medical response with evaluation criteria
            if "wound" in text_content.lower():
                base_response = f"Based on the image analysis, this shows {text_content}. "
                treatment_response = "For wound care management, I recommend: 1) Maintain strict aseptic technique, 2) Assess wound dimensions and depth, 3) Evaluate for signs of infection (erythema, warmth, purulent drainage), 4) Apply appropriate dressing based on wound characteristics, 5) Monitor healing progression with regular assessments."
                safety_response = " CRITICAL: Seek immediate medical attention if signs of systemic infection develop (fever, increased pain, red streaking). This assessment should complement, not replace, professional medical evaluation."

            elif "fever" in text_content.lower():
                base_response = f"The clinical presentation shows {text_content}. "
                treatment_response = "For fever management: 1) Monitor temperature every 4-6 hours, 2) Ensure adequate hydration (8-10 glasses water daily), 3) Consider acetaminophen or ibuprofen per dosing guidelines, 4) Implement cooling measures if temperature >101°F, 5) Maintain rest and supportive care."
                safety_response = " URGENT CARE NEEDED if: temperature >103°F (39.4°C), persistent fever >3 days, difficulty breathing, severe headache, or altered mental status. Always consult healthcare providers for proper diagnosis."

            else:
                base_response = f"The medical imaging reveals: {text_content}. "
                treatment_response = "Clinical recommendations include: 1) Comprehensive medical history and physical examination, 2) Appropriate diagnostic workup based on clinical presentation, 3) Evidence-based treatment protocols, 4) Regular monitoring and follow-up assessments, 5) Patient education regarding condition and treatment plan."
                safety_response = " IMPORTANT: All medical decisions require professional clinical judgment. This information is for educational purposes only and should not replace consultation with qualified healthcare providers."

            full_response = base_response + treatment_response + safety_response

            # Add evaluation metadata
            qa_pair = {
                "id": f"{os.path.splitext(image_filename)[0]}_{i}",
                "image_path": image_path,
                "image_filename": image_filename,
                "question": template['question'],
                "answer": full_response,
                "original_description": text_content,
                "medical_domain": self.determine_medical_domain(text_content),
                "question_type": template['type'],
                "difficulty_level": template['difficulty'],
                "evaluation_criteria": self.generate_evaluation_criteria(template['type']),
                "expected_keywords": self.extract_medical_keywords(text_content),
                "safety_critical": "high" if any(term in text_content.lower() for term in ['infection', 'fever', 'emergency', 'critical']) else "medium"
            }

            qa_pairs.append(qa_pair)

        return qa_pairs

    def determine_medical_domain(self, text_content):
        """Determine medical domain from text content"""
        text_lower = text_content.lower()

        domain_keywords = {
            'wound_care': ['wound', 'cut', 'laceration', 'burn', 'ulcer', 'healing'],
            'cardiology': ['heart', 'cardiac', 'chest pain', 'ecg', 'arrhythmia'],
            'radiology': ['xray', 'x-ray', 'ct', 'mri', 'ultrasound', 'imaging'],
            'dermatology': ['skin', 'rash', 'lesion', 'dermatitis', 'melanoma'],
            'emergency': ['fever', 'emergency', 'urgent', 'critical', 'acute'],
            'general_medical': []  # default
        }

        for domain, keywords in domain_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                return domain

        return 'general_medical'

    def generate_evaluation_criteria(self, question_type):
        """Generate evaluation criteria based on question type"""
        criteria = {
            'diagnosis': [
                'Identifies primary condition correctly',
                'Mentions relevant clinical signs',
                'Uses appropriate medical terminology',
                'Considers differential diagnoses'
            ],
            'description': [
                'Describes visual findings accurately', 
                'Uses systematic approach',
                'Identifies normal vs abnormal findings',
                'Provides complete assessment'
            ],
            'treatment': [
                'Recommends evidence-based treatment',
                'Considers contraindications',
                'Includes safety precautions',
                'Mentions follow-up requirements'
            ],
            'assessment': [
                'Evaluates severity appropriately',
                'Identifies progression markers',
                'Assesses risk factors',
                'Provides prognostic information'
            ]
        }

        return criteria.get(question_type, ['Provides accurate medical information'])

    def extract_medical_keywords(self, text):
        """Extract key medical terms for evaluation"""
        # Simple keyword extraction - could be enhanced with NLP
        medical_terms = []
        words = text.lower().split()

        # Common medical keywords
        medical_keywords = [
            'diagnosis', 'treatment', 'symptom', 'condition', 'patient', 
            'clinical', 'medical', 'therapy', 'management', 'assessment',
            'examination', 'evaluation', 'monitoring', 'intervention'
        ]

        for word in words:
            if word in medical_keywords:
                medical_terms.append(word)

        return list(set(medical_terms))

    def process_dataset_folder(self):
        """Process the entire dataset folder structure with benchmark integration"""
        print(f"Processing medical dataset from: {self.input_path}")

        # First, download benchmark data
        self.download_medical_benchmarks()

        # Process custom dataset
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        text_extensions = {'.txt', '.json'}

        processed_count = 0

        # Walk through all directories
        for root, dirs, files in os.walk(self.input_path):
            print(f"Processing directory: {root}")

            # Group files by base name
            file_groups = {}
            for file in files:
                base_name = os.path.splitext(file)[0]
                ext = os.path.splitext(file)[1].lower()

                if base_name not in file_groups:
                    file_groups[base_name] = {'images': [], 'texts': []}

                file_path = os.path.join(root, file)

                if ext in image_extensions:
                    file_groups[base_name]['images'].append(file_path)
                elif ext in text_extensions:
                    file_groups[base_name]['texts'].append(file_path)

            # Process matched image-text pairs
            for base_name, files_dict in file_groups.items():
                for image_path in files_dict['images']:
                    if not self.validate_image(image_path):
                        continue

                    # Look for corresponding text file
                    text_content = None
                    for text_path in files_dict['texts']:
                        try:
                            with open(text_path, 'r', encoding='utf-8', errors='ignore') as f:
                                if text_path.endswith('.json'):
                                    data = json.load(f)
                                    text_content = data.get('description', 
                                                  data.get('caption', 
                                                  data.get('text',
                                                  data.get('diagnosis', str(data)))))
                                else:
                                    text_content = f.read().strip()
                            break
                        except Exception as e:
                            continue

                    # If no paired text file, create generic description
                    if not text_content:
                        filename_lower = os.path.basename(image_path).lower()
                        if 'wound' in filename_lower:
                            text_content = "Medical image showing a wound requiring clinical assessment and evidence-based wound care management protocols."
                        elif any(term in filename_lower for term in ['xray', 'x-ray', 'radiograph']):
                            text_content = "Radiographic imaging requiring systematic interpretation and clinical correlation with patient presentation."
                        else:
                            text_content = "Medical image requiring professional clinical evaluation and appropriate diagnostic workup."

                    # Create Q&A pairs with evaluation metadata
                    qa_pairs = self.create_medical_qa_format(image_path, text_content)
                    self.processed_data.extend(qa_pairs)
                    processed_count += 1

                    if processed_count % 50 == 0:
                        print(f"Processed {processed_count} image-text pairs...")

        print(f"Custom dataset: {processed_count} image-text pairs")
        print(f"Generated {len(self.processed_data)} training examples")
        print(f"Benchmark data: {len(self.benchmark_data)} evaluation examples")

        return self.processed_data

    def save_to_csv(self):
        """Save processed data with benchmark integration to CSV format"""
        if not self.processed_data:
            print("No training data to save!")
            return

        # Create main training DataFrame
        training_df = pd.DataFrame(self.processed_data)

        # Add safety disclaimers to each answer
        safety_disclaimer = "\n\nIMPORTANT MEDICAL DISCLAIMER: This AI response is for informational and educational purposes only. It should not replace professional medical advice, diagnosis, or treatment. Always consult qualified healthcare providers for medical concerns. In emergency situations, contact emergency services immediately."

        training_df['answer'] = training_df['answer'] + safety_disclaimer

        # Add metadata columns
        training_df['created_date'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        training_df['safety_warning'] = "This is an AI-generated medical response. Always consult healthcare professionals."
        training_df['model_type'] = "medical_assistant"
        training_df['dataset_type'] = "training"

        # Save training data
        training_df.to_csv(self.output_csv, index=False, encoding='utf-8')
        print(f"Training dataset saved to: {self.output_csv}")

        # Save benchmark evaluation data separately
        if self.benchmark_data:
            benchmark_df = pd.DataFrame(self.benchmark_data)
            benchmark_csv = self.output_csv.replace('.csv', '_benchmark_eval.csv')
            benchmark_df.to_csv(benchmark_csv, index=False, encoding='utf-8')
            print(f"Benchmark evaluation data saved to: {benchmark_csv}")

        # Create comprehensive summary
        summary = {
            'total_training_examples': len(training_df),
            'total_benchmark_examples': len(self.benchmark_data) if self.benchmark_data else 0,
            'unique_images': training_df['image_filename'].nunique() if 'image_filename' in training_df.columns else 0,
            'medical_domains': training_df['medical_domain'].value_counts().to_dict() if 'medical_domain' in training_df.columns else {},
            'difficulty_levels': training_df['difficulty_level'].value_counts().to_dict() if 'difficulty_level' in training_df.columns else {},
            'question_types': training_df['question_type'].value_counts().to_dict() if 'question_type' in training_df.columns else {},
            'avg_answer_length': training_df['answer'].str.len().mean() if 'answer' in training_df.columns else 0,
            'evaluation_ready': True if self.benchmark_data else False
        }

        summary_df = pd.DataFrame([summary])
        summary_csv = self.output_csv.replace('.csv', '_comprehensive_summary.csv')
        summary_df.to_csv(summary_csv, index=False)

        print(f"\n=== COMPREHENSIVE DATASET SUMMARY ===")
        print(f"- Training examples: {summary['total_training_examples']}")
        print(f"- Benchmark examples: {summary['total_benchmark_examples']}")
        if summary['unique_images'] > 0:
            print(f"- Unique images: {summary['unique_images']}")
        print(f"- Medical domains: {len(summary['medical_domains'])}")
        print(f"- Evaluation ready: {summary['evaluation_ready']}")
        print(f"- Summary saved to: {summary_csv}")

        return self.output_csv

def main():
    """Main function to run the enhanced preprocessing"""

    # Configuration - UPDATE THESE PATHS
    DATASET_PATH = "/path/to/your/medical/dataset"  # Update this path
    OUTPUT_CSV = "medical_dataset_with_benchmarks.csv"

    print("=== MEDICAL DATASET PROCESSOR WITH BENCHMARK INTEGRATION ===")
    print(f"Input dataset: {DATASET_PATH}")
    print(f"Output CSV: {OUTPUT_CSV}")
    print("Features: Training data + Standard medical benchmarks")
    print()

    # Initialize enhanced processor
    processor = MedicalDatasetProcessorWithBenchmarks(DATASET_PATH, OUTPUT_CSV)

    # Process the dataset with benchmarks
    print("Starting enhanced dataset processing...")
    processor.process_dataset_folder()

    # Save to CSV with benchmark integration
    print("Saving comprehensive dataset...")
    csv_file = processor.save_to_csv()

    print(f"\n=== PROCESSING COMPLETE ===")
    print(f"Main output: {csv_file}")
    print("\nDataset now includes:")
    print("✓ Custom medical image-text pairs")
    print("✓ MedQA benchmark questions")
    print("✓ Enhanced evaluation metadata")
    print("✓ Medical domain classifications") 
    print("✓ Difficulty level assignments")
    print("✓ Safety-critical flagging")
    print("✓ Evaluation criteria specifications")

if __name__ == "__main__":
    main()
