"""
Management command: python manage.py train_all_models
Trains all four models with default settings and saves them to disk.
"""
from django.core.management.base import BaseCommand
from training.ml_utils import train_model, save_model_meta, MODELS_CONFIG
from training.models import TrainingRun


class Command(BaseCommand):
    help = 'Train all four semi-supervised models'

    def add_arguments(self, parser):
        parser.add_argument('--labeled-ratio', type=float, default=0.3)
        parser.add_argument('--sample-size', type=int, default=8000)

    def handle(self, *args, **options):
        ratio = options['labeled_ratio']
        size = options['sample_size']
        self.stdout.write(f"Training all models (labeled_ratio={ratio}, sample_size={size})…\n")

        for key in MODELS_CONFIG:
            self.stdout.write(f"\n  → {MODELS_CONFIG[key]['name']}…")
            try:
                result = train_model(key, labeled_ratio=ratio, sample_size=size)
                save_model_meta(result)
                TrainingRun.objects.update_or_create(
                    model_key=key,
                    defaults={
                        'model_name': result['model_name'],
                        'accuracy': result['accuracy'],
                        'precision': result['precision'],
                        'recall': result['recall'],
                        'f1_score': result['f1_score'],
                        'labeled_ratio': ratio,
                        'train_samples': result['train_samples'],
                        'test_samples': result['test_samples'],
                    }
                )
                self.stdout.write(
                    self.style.SUCCESS(
                        f"     ✓ Accuracy: {result['accuracy']}%  F1: {result['f1_score']}%"
                    )
                )
            except Exception as e:
                self.stdout.write(self.style.ERROR(f"     ✗ Failed: {e}"))

        self.stdout.write(self.style.SUCCESS("\nAll models trained successfully!"))
