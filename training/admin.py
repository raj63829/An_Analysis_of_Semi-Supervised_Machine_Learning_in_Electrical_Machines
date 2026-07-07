from django.contrib import admin
from .models import TrainingRun

@admin.register(TrainingRun)
class TrainingRunAdmin(admin.ModelAdmin):
    list_display = ['model_name', 'accuracy', 'f1_score', 'labeled_ratio', 'trained_at']
    list_filter = ['model_key']
    ordering = ['-trained_at']
