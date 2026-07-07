from django.urls import path
from . import views

app_name = 'preprocessing'

urlpatterns = [
    path('', views.preprocessing_home, name='home'),
]
