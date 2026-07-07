import json
from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from training.ml_utils import get_dataset_stats, MODELS_CONFIG
from training.models import TrainingRun
from prediction.models import PredictionLog, Prediction

@login_required
def home(request):
    stats = get_dataset_stats()
    runs = list(TrainingRun.objects.all())
    total_preds = PredictionLog.objects.count()
    user_preds = PredictionLog.objects.filter(user=request.user).count()
    recent_preds = PredictionLog.objects.filter(user=request.user)[:5]

    # Best model
    best_run = max(runs, key=lambda r: r.accuracy) if runs else None

    # Calculate dynamic machine stats from predictions
    total_machines = Prediction.objects.values('machine_id').distinct().count()
    healthy_machines = Prediction.objects.filter(prediction='Healthy').values('machine_id').distinct().count()
    faulty_machines = Prediction.objects.exclude(prediction='Healthy').values('machine_id').distinct().count()
    best_accuracy = best_run.accuracy if best_run else None

    # Charts
    fault_labels = list(stats.get('fault_dist', {}).keys())
    fault_values = list(stats.get('fault_dist', {}).values())
    motor_labels = list(stats.get('motor_dist', {}).keys())
    motor_values = list(stats.get('motor_dist', {}).values())

    temp_trend = stats.get('temp_trend', [])
    vib_trend = stats.get('vib_trend', [])

    chart_data = {
        'fault_labels': fault_labels,
        'fault_values': fault_values,
        'motor_labels': motor_labels,
        'motor_values': motor_values,
        'temp_trend': temp_trend,
        'vib_trend': vib_trend,
        'temp_labels': [f'Seg {i+1}' for i in range(len(temp_trend))],
    }

    context = {
        'stats': stats,
        'runs': runs,
        'best_run': best_run,
        'total_preds': total_preds,
        'user_preds': user_preds,
        'recent_preds': recent_preds,
        'chart_data': json.dumps(chart_data),
        'models_trained': len(runs),
        'models_available': len(MODELS_CONFIG),
        # Dashboard machine stat cards
        'total_machines': total_machines,
        'healthy_machines': healthy_machines,
        'faulty_machines': faulty_machines,
        'best_accuracy': best_accuracy,
    }
    return render(request, 'dashboard/home.html', context)
