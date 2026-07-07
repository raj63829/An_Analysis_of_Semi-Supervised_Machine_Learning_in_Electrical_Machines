import json
import os
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.conf import settings
from .ml_utils import (
    train_model, save_model_meta,
    MODELS_CONFIG, FEATURE_COLS
)
from .models import TrainingRun


@login_required
def training_home(request):
    models_meta = []
    store = settings.MODELS_STORE
    for key, cfg in MODELS_CONFIG.items():
        path = os.path.join(store, f'{key}.pkl')
        meta_path = os.path.join(store, f'{key}_meta.json')
        trained = os.path.exists(path)
        meta = None
        if trained and os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
        models_meta.append({
            'key': key,
            'name': cfg['name'],
            'color': cfg['color'],
            'trained': trained,
            'meta': meta,
        })

    context = {'models_meta': models_meta, 'models_config': MODELS_CONFIG}
    return render(request, 'training/home.html', context)


@login_required
def train_model_view(request):
    if request.method != 'POST':
        return redirect('training:home')

    model_key = request.POST.get('model_key')
    labeled_ratio = float(request.POST.get('labeled_ratio', 0.2))
    sample_size = int(request.POST.get('sample_size', 8000))

    if model_key not in MODELS_CONFIG:
        return JsonResponse({'error': 'Invalid model key'}, status=400)

    try:
        result = train_model(model_key, labeled_ratio=labeled_ratio, sample_size=sample_size)
        save_model_meta(result)

        # Save to DB
        TrainingRun.objects.update_or_create(
            model_key=model_key,
            defaults={
                'model_name': result['model_name'],
                'accuracy': result['accuracy'],
                'precision': result['precision'],
                'recall': result['recall'],
                'f1_score': result['f1_score'],
                'labeled_ratio': labeled_ratio,
                'train_samples': result['train_samples'],
                'test_samples': result['test_samples'],
            }
        )
        request.session[f'result_{model_key}'] = {
            k: v for k, v in result.items()
            if k not in ('confusion_matrix_img', 'distribution_img')
        }
        request.session[f'cm_{model_key}'] = result['confusion_matrix_img']
        request.session[f'dist_{model_key}'] = result['distribution_img']

        return redirect('training:results', model_key=model_key)
    except Exception as e:
        return render(request, 'training/error.html', {'error': str(e)})


@login_required
def model_results(request, model_key):
    result = request.session.get(f'result_{model_key}')
    cm_img = request.session.get(f'cm_{model_key}')
    dist_img = request.session.get(f'dist_{model_key}')

    if not result:
        # Load from meta file
        meta_path = os.path.join(settings.MODELS_STORE, f'{model_key}_meta.json')
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                result = json.load(f)
        else:
            return redirect('training:home')

    context = {
        'result': result,
        'cm_img': cm_img,
        'dist_img': dist_img,
        'model_key': model_key,
        'cfg': MODELS_CONFIG.get(model_key, {}),
    }
    return render(request, 'training/results.html', context)


@login_required
def compare_models(request):
    runs = list(TrainingRun.objects.all())
    if not runs:
        return render(request, 'training/compare.html', {'no_data': True})

    labels = [r.model_name.replace(' (Semi-Supervised)', '') for r in runs]
    colors = [MODELS_CONFIG.get(r.model_key, {}).get('color', '#888') for r in runs]

    chart_data = {
        'labels': labels,
        'colors': colors,
        'accuracy': [r.accuracy for r in runs],
        'precision': [r.precision for r in runs],
        'recall': [r.recall for r in runs],
        'f1_score': [r.f1_score for r in runs],
    }

    context = {'runs': runs, 'chart_data': json.dumps(chart_data)}
    return render(request, 'training/compare.html', context)
