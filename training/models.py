from django.db import models


class TrainingRun(models.Model):
    model_key = models.CharField(max_length=50)
    model_name = models.CharField(max_length=100)
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    labeled_ratio = models.FloatField(default=0.3)
    train_samples = models.IntegerField(default=0)
    test_samples = models.IntegerField(default=0)
    trained_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-trained_at']

    def __str__(self):
        return f"{self.model_name} — {self.accuracy}% @ {self.trained_at:%Y-%m-%d %H:%M}"
