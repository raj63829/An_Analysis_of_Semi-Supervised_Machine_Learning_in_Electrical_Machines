from django.urls import path
from . import views

app_name = 'dataset'

urlpatterns = [
    path('upload/', views.upload_dataset, name='upload'),
    path('preview/', views.preview_dataset, name='preview'),
]
