from django.urls import path
from . import views

app_name = 'training'

urlpatterns = [
    path('', views.training_home, name='home'),
    path('train/', views.train_model_view, name='train'),
    path('results/<str:model_key>/', views.model_results, name='results'),
    path('compare/', views.compare_models, name='compare'),
]
