import os
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.conf import settings
from training.ml_utils import predict_fault, MODELS_CONFIG, FEATURE_COLS
from .models import PredictionLog, Prediction, Maintenance


MAINTENANCE_RULES = [
    {'field': 'temperature_c', 'threshold': 75, 'op': 'gt',
     'msg': '🌡️ High Temperature — Immediate cooling inspection required.'},
    {'field': 'bearing_temp_c', 'threshold': 80, 'op': 'gt',
     'msg': '🔥 Bearing overheating — Lubrication or replacement needed.'},
    {'field': 'vibration_x', 'threshold': 0.5, 'op': 'gt',
     'msg': '📳 Excessive vibration — Bearing/alignment inspection required.'},
    {'field': 'vibration_y', 'threshold': 0.5, 'op': 'gt',
     'msg': '📳 Lateral vibration — Rotor balance check needed.'},
    {'field': 'current_a', 'threshold': 30, 'op': 'gt',
     'msg': '⚡ High current draw — Possible stator or rotor issue.'},
    {'field': 'humidity_pct', 'threshold': 85, 'op': 'gt',
     'msg': '💧 High humidity — Risk of insulation failure.'},
    {'field': 'load_pct', 'threshold': 90, 'op': 'gt',
     'msg': '⚠️ Overload detected — Reduce load or inspect drive.'},
    {'field': 'operating_hours', 'threshold': 8000, 'op': 'gt',
     'msg': '🔧 Scheduled maintenance overdue based on operating hours.'},
]

FAULT_COLORS = {
    'Healthy': 'success',
    'Bearing_Fault': 'danger',
    'Rotor_Fault': 'danger',
    'Stator_Fault': 'danger',
    'Misalignment': 'warning',
    'Imbalance': 'warning',
    'Overheating': 'warning',
    'Lubrication_Issue': 'info',
    'Voltage_Anomaly': 'warning',
    'Sensor_Failure': 'secondary',
}

INPUT_FIELDS = [
    {'name': 'voltage_v', 'label': 'Voltage (V)', 'min': 380, 'max': 460, 'step': 0.1, 'default': 415},
    {'name': 'current_a', 'label': 'Current (A)', 'min': 0, 'max': 50, 'step': 0.1, 'default': 15},
    {'name': 'power_kw', 'label': 'Power (kW)', 'min': 0, 'max': 30, 'step': 0.1, 'default': 7},
    {'name': 'temperature_c', 'label': 'Temperature (°C)', 'min': 20, 'max': 120, 'step': 0.1, 'default': 55},
    {'name': 'vibration_x', 'label': 'Vibration X (g)', 'min': 0, 'max': 2, 'step': 0.001, 'default': 0.2},
    {'name': 'vibration_y', 'label': 'Vibration Y (g)', 'min': 0, 'max': 2, 'step': 0.001, 'default': 0.2},
    {'name': 'vibration_z', 'label': 'Vibration Z (g)', 'min': 0, 'max': 2, 'step': 0.001, 'default': 0.15},
    {'name': 'speed_rpm', 'label': 'Speed (RPM)', 'min': 500, 'max': 3000, 'step': 1, 'default': 1450},
    {'name': 'torque_nm', 'label': 'Torque (Nm)', 'min': 0, 'max': 200, 'step': 0.1, 'default': 60},
    {'name': 'bearing_temp_c', 'label': 'Bearing Temp (°C)', 'min': 20, 'max': 120, 'step': 0.1, 'default': 45},
    {'name': 'ambient_temp_c', 'label': 'Ambient Temp (°C)', 'min': 10, 'max': 50, 'step': 0.1, 'default': 25},
    {'name': 'humidity_pct', 'label': 'Humidity (%)', 'min': 0, 'max': 100, 'step': 0.1, 'default': 50},
    {'name': 'noise_db', 'label': 'Noise (dB)', 'min': 40, 'max': 100, 'step': 0.1, 'default': 65},
    {'name': 'operating_hours', 'label': 'Operating Hours', 'min': 0, 'max': 20000, 'step': 1, 'default': 5000},
    {'name': 'load_pct', 'label': 'Load (%)', 'min': 0, 'max': 100, 'step': 0.1, 'default': 50},
]

MOTOR_TYPES = ['DC Motor', 'PMSM', 'Induction']


@login_required
def prediction_home(request):
    available_models = []
    for key, cfg in MODELS_CONFIG.items():
        model_path = os.path.join(settings.MODELS_STORE, f'{key}.pkl')
        if os.path.exists(model_path):
            available_models.append({'key': key, 'name': cfg['name'], 'color': cfg['color']})

    recent_preds = PredictionLog.objects.filter(user=request.user)[:10]

    context = {
        'available_models': available_models,
        'input_fields': INPUT_FIELDS,
        'motor_types': MOTOR_TYPES,
        'recent_preds': recent_preds,
        'fault_colors': FAULT_COLORS,
    }
    return render(request, 'prediction/home.html', context)


@login_required
def run_prediction(request):
    if request.method != 'POST':
        return redirect('prediction:home')

    model_key = request.POST.get('model_key', 'random_forest')
    motor_type = request.POST.get('motor_type', 'DC Motor')
    motor_enc = {'DC Motor': 0, 'Induction': 1, 'PMSM': 2}.get(motor_type, 0)

    input_data = {'motor_type_enc': motor_enc}
    for field in INPUT_FIELDS:
        try:
            input_data[field['name']] = float(request.POST.get(field['name'], field['default']))
        except (ValueError, TypeError):
            input_data[field['name']] = field['default']

    result = predict_fault(model_key, input_data)
    if not result:
        return render(request, 'prediction/home.html', {
            'error': 'Model not trained yet. Please train the model first.',
            'available_models': [],
            'input_fields': INPUT_FIELDS,
            'motor_types': MOTOR_TYPES,
        })

    # Maintenance rules
    alerts = []
    for rule in MAINTENANCE_RULES:
        val = input_data.get(rule['field'], 0)
        if rule['op'] == 'gt' and val > rule['threshold']:
            alerts.append(rule['msg'])

    fault = result['fault']
    if fault != 'Healthy' and not alerts:
        alerts.append(f'⚠️ Fault detected: {fault.replace("_", " ")} — Schedule inspection.')

    alert_text = '\n'.join(alerts)
    color = FAULT_COLORS.get(fault, 'secondary')

    # Save log
    PredictionLog.objects.create(
        user=request.user,
        model_key=model_key,
        input_data=input_data,
        predicted_fault=fault,
        confidence=result.get('confidence'),
        maintenance_alert=alert_text,
    )

    # Save to Prediction Table
    machine_id = f"M-{motor_type.replace(' ', '')}-{Prediction.objects.count() + 1:03d}"
    Prediction.objects.create(
        machine_id=machine_id,
        prediction=fault,
        confidence=result.get('confidence'),
    )

    # Save to Maintenance Table
    maint_status = "Healthy" if fault == "Healthy" else "Maintenance Required"
    maint_recomm = alert_text if alert_text else "No action required. Machine is operating normally."
    Maintenance.objects.create(
        machine_id=machine_id,
        status=maint_status,
        recommendation=maint_recomm,
    )

    context = {
        'result': result,
        'fault': fault,
        'fault_color': color,
        'alerts': alerts,
        'input_data': input_data,
        'motor_type': motor_type,
        'model_name': MODELS_CONFIG.get(model_key, {}).get('name', model_key),
        'input_fields': INPUT_FIELDS,
        'motor_types': MOTOR_TYPES,
        'available_models': [
            {'key': k, 'name': v['name'], 'color': v['color']}
            for k, v in MODELS_CONFIG.items()
            if os.path.exists(os.path.join(settings.MODELS_STORE, f'{k}.pkl'))
        ],
        'fault_colors': FAULT_COLORS,
        'recent_preds': PredictionLog.objects.filter(user=request.user)[:10],
    }
    return render(request, 'prediction/home.html', context)


@login_required
def history(request):
    logs = PredictionLog.objects.filter(user=request.user)
    return render(request, 'prediction/history.html', {
        'logs': logs, 'fault_colors': FAULT_COLORS
    })
