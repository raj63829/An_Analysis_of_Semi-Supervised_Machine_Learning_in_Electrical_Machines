from django.contrib import admin
from .models import PredictionLog, Prediction, Maintenance


@admin.register(PredictionLog)
class PredictionLogAdmin(admin.ModelAdmin):
    list_display = ['user', 'predicted_fault', 'confidence', 'model_key', 'created_at']
    list_filter = ['model_key', 'predicted_fault']
    ordering = ['-created_at']


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ['machine_id', 'prediction', 'confidence', 'date']
    ordering = ['-date']


@admin.register(Maintenance)
class MaintenanceAdmin(admin.ModelAdmin):
    list_display = ['machine_id', 'status', 'date']
    ordering = ['-date']
