from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.shortcuts import redirect

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', lambda req: redirect('dashboard:home')),
    path('accounts/', include('accounts.urls')),
    path('dashboard/', include('dashboard.urls')),
    path('training/', include('training.urls')),
    path('prediction/', include('prediction.urls')),
    path('dataset/', include('dataset.urls')),
    path('preprocessing/', include('preprocessing.urls')),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
