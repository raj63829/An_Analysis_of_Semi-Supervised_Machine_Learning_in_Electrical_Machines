import os
import pandas as pd
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.conf import settings
from .models import Dataset

@login_required
def upload_dataset(request):
    if request.method == 'POST' and request.FILES.get('csv_file'):
        csv_file = request.FILES['csv_file']
        if not csv_file.name.endswith('.csv'):
            messages.error(request, 'Please upload a valid CSV file.')
            return redirect('dataset:upload')
        
        # Ensure media directory exists
        dest_dir = os.path.join(settings.MEDIA_ROOT, 'datasets')
        os.makedirs(dest_dir, exist_ok=True)
        
        # Save as the designated dataset name
        target_path = os.path.join(dest_dir, 'Electrical_Machine_SSML_Dataset_50000.csv')
        
        with open(target_path, 'wb+') as destination:
            for chunk in csv_file.chunks():
                destination.write(chunk)
                
        # Register in database
        Dataset.objects.create(filename=csv_file.name)
        messages.success(request, f'Dataset "{csv_file.name}" uploaded successfully.')
        return redirect('dataset:preview')

    datasets = Dataset.objects.all().order_by('-uploaded_at')
    dataset_exists = os.path.exists(settings.DATASET_PATH)
    
    return render(request, 'dataset/upload.html', {
        'datasets': datasets,
        'dataset_exists': dataset_exists
    })

@login_required
def preview_dataset(request):
    path = settings.DATASET_PATH
    if not os.path.exists(path):
        messages.warning(request, 'No dataset file found. Please upload one first.')
        return redirect('dataset:upload')
    
    try:
        df = pd.read_csv(path, nrows=50) # Load first 50 rows for stats and preview
        row_count = 50000 # Since it's a 50k dataset, let's show actual total rows or let's read the full shape
        
        # Calculate actual length
        full_df = pd.read_csv(path)
        row_count = len(full_df)
        col_count = len(full_df.columns)
        columns = full_df.columns.tolist()
        
        # Convert first 15 rows to HTML/dict for preview
        preview_data = df.head(15).to_dict(orient='records')
        
        # Stats summary structured as: {stat: {col: val}}
        desc = df.describe().round(2)
        stats_summary = {}
        for stat in ['mean', 'std', 'min', 'max']:
            if stat in desc.index:
                stats_summary[stat] = desc.loc[stat].to_dict()
    except Exception as e:
        messages.error(request, f'Error reading CSV file: {str(e)}')
        return redirect('dataset:upload')
        
    return render(request, 'dataset/preview.html', {
        'row_count': row_count,
        'col_count': col_count,
        'columns': columns,
        'preview_data': preview_data,
        'stats_summary': stats_summary
    })
