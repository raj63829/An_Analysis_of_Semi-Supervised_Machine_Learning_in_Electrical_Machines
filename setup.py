#!/usr/bin/env python
"""
setup.py — One-time setup for ElectroSense ML Django Project
Run: python setup.py
"""
import os
import sys
import subprocess


def run(cmd):
    print(f"\n>> {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"⚠️  Command failed (exit {result.returncode})")
    return result.returncode == 0


def main():
    print("=" * 60)
    print("  ElectroSense ML — Project Setup")
    print("=" * 60)

    # 1. Install requirements
    print("\n[1/5] Installing Python dependencies…")
    run(f"{sys.executable} -m pip install -r requirements.txt")

    # 2. Create models_store dir
    print("\n[2/5] Creating directories…")
    os.makedirs("models_store", exist_ok=True)
    os.makedirs("media/datasets", exist_ok=True)
    os.makedirs("staticfiles", exist_ok=True)

    # 3. Run migrations
    print("\n[3/5] Running database migrations…")
    run(f"{sys.executable} manage.py migrate")

    # 4. Collect static
    print("\n[4/5] Collecting static files…")
    run(f"{sys.executable} manage.py collectstatic --noinput")

    # 5. Create superuser
    print("\n[5/5] Creating default admin user…")
    run(f'{sys.executable} manage.py shell -c "'
        f'from django.contrib.auth.models import User; '
        f'User.objects.filter(username=\\"admin\\").exists() or '
        f'User.objects.create_superuser(\\"admin\\", \\"admin@example.com\\", \\"admin123\\")'
        f'"')

    print("\n" + "=" * 60)
    print("  ✅  Setup complete!")
    print("=" * 60)
    print("\n  Start the server:")
    print("    python manage.py runserver")
    print("\n  Open in browser:")
    print("    http://127.0.0.1:8000/")
    print("\n  Admin credentials:")
    print("    Username: admin")
    print("    Password: admin123")
    print("\n  Or register a new account at /accounts/register/")
    print("=" * 60)


if __name__ == "__main__":
    main()
