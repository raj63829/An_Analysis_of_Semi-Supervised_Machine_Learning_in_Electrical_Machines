import os
import pandas as pd
import numpy as np
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.conf import settings
from sklearn.preprocessing import LabelEncoder, StandardScaler

@login_required
def preprocessing_home(request):
    path = settings.DATASET_PATH
    if not os.path.exists(path):
        messages.warning(request, 'No dataset file found. Please upload a dataset first.')
        return redirect('dataset:upload')

    try:
        df = pd.read_csv(path)
        
        # 1. Missing values check
        missing_counts = df.isnull().sum().to_dict()
        total_missing = sum(missing_counts.values())
        
        # 2. Columns to preprocess/encode
        categoricals = ['motor_type', 'fault_code', 'health_status']
        encoding_info = {}
        
        # Dry-run encoding for preview
        for col in categoricals:
            if col in df.columns:
                le = LabelEncoder()
                encoded_vals = le.fit_transform(df[col].fillna('Unknown'))
                encoding_info[col] = {
                    'original_unique': df[col].dropna().unique().tolist(),
                    'encoded_unique': list(range(len(le.classes_))),
                    'mapping': dict(zip(le.classes_, range(len(le.classes_))))
                }

        # 3. Scaling check (StandardScaler)
        scale_cols = ['voltage_v', 'current_a', 'temperature_c', 'speed_rpm', 'torque_nm']
        scaling_info = {}
        for col in scale_cols:
            if col in df.columns:
                col_data = df[col].dropna()
                mean = float(col_data.mean())
                std = float(col_data.std())
                scaling_info[col] = {
                    'mean': round(mean, 2),
                    'std': round(std, 2),
                    'min': round(float(col_data.min()), 2),
                    'max': round(float(col_data.max()), 2),
                }

        # If user clicks "Run Preprocessing"
        run_process = request.GET.get('run', 'false') == 'true'
        if run_process:
            # Perform preprocessing in memory / save log / save status in session
            df_cleaned = df.copy()
            
            # Fillna
            df_cleaned.fillna(0, inplace=True)
            
            # Encode
            for col in categoricals:
                if col in df_cleaned.columns:
                    le = LabelEncoder()
                    df_cleaned[f'{col}_enc'] = le.fit_transform(df_cleaned[col].astype(str))
            
            # Scale
            scaler = StandardScaler()
            scaled_features = scaler.fit_transform(df_cleaned[scale_cols])
            for idx, col in enumerate(scale_cols):
                df_cleaned[f'{col}_scaled'] = scaled_features[:, idx]
                
            request.session['preprocessing_done'] = True
            messages.success(request, "Data Preprocessing executed successfully! Missing values filled, labels encoded, and features scaled.")
            
    except Exception as e:
        messages.error(request, f"Error preprocessing dataset: {str(e)}")
        return redirect('dataset:preview')

    return render(request, 'preprocessing/index.html', {
        'total_missing': total_missing,
        'missing_counts': missing_counts,
        'encoding_info': encoding_info,
        'scaling_info': scaling_info,
        'preprocessing_done': request.session.get('preprocessing_done', False),
    })
