from django.db import models
from django.contrib.auth.models import User


class PredictionLog(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    model_key = models.CharField(max_length=50)
    input_data = models.JSONField()
    predicted_fault = models.CharField(max_length=100)
    confidence = models.FloatField(null=True, blank=True)
    maintenance_alert = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.predicted_fault} @ {self.created_at:%Y-%m-%d %H:%M}"


class Prediction(models.Model):
    machine_id = models.CharField(max_length=50)
    prediction = models.CharField(max_length=100)
    confidence = models.FloatField(null=True, blank=True)
    date = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Machine {self.machine_id}: {self.prediction}"


class Maintenance(models.Model):
    machine_id = models.CharField(max_length=50)
    status = models.CharField(max_length=100)
    recommendation = models.TextField()
    date = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Machine {self.machine_id}: {self.status}"

