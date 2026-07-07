from django.urls import path
from . import views

app_name = 'prediction'

urlpatterns = [
    path('', views.prediction_home, name='home'),
    path('run/', views.run_prediction, name='run'),
    path('history/', views.history, name='history'),
]
