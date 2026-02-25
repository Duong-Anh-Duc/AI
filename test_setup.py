#!/usr/bin/env python3
"""
Script kiểm tra dự án Driver Drowsiness Detection
"""
import sys
import os

print('=' * 70)
print('🚗 KIỂM TRA DỰ ÁN DRIVER DROWSINESS DETECTION')
print('=' * 70)

# Test imports
print('\n📦 KIỂM TRA DEPENDENCIES:')
try:
    import cv2
    print('  ✅ OpenCV:', cv2.__version__)
except Exception as e:
    print('  ❌ OpenCV:', e)

try:
    import dlib
    print('  ✅ Dlib: Installed')
except Exception as e:
    print('  ❌ Dlib:', e)

try:
    import numpy as np
    print('  ✅ NumPy:', np.__version__)
except Exception as e:
    print('  ❌ NumPy:', e)

try:
    import scipy
    print('  ✅ SciPy:', scipy.__version__)
except Exception as e:
    print('  ❌ SciPy:', e)

try:
    import pygame
    print(f'  ✅ Pygame: {pygame.__version__} (for audio)')
except Exception as e:
    print('  ❌ Pygame:', e)

try:
    import streamlit
    print(f'  ✅ Streamlit: {streamlit.__version__}')
except Exception as e:
    print('  ❌ Streamlit:', e)

# Test models
print('\n📂 KIỂM TRA MODELS:')
models = [
    'models/haarcascade_frontalface_default.xml',
    'models/shape_predictor_68_face_landmarks.dat',
    'alarm.wav',
    'streamlit_app/alarm.mp3'
]
for model in models:
    if os.path.exists(model):
        size = os.path.getsize(model) / 1024 / 1024
        print(f'  ✅ {model} ({size:.1f}MB)')
    else:
        print(f'  ❌ {model} - THIẾU!')

# Test dlib predictor
print('\n🧪 TEST DLIB PREDICTOR:')
try:
    import dlib
    predictor = dlib.shape_predictor('models/shape_predictor_68_face_landmarks.dat')
    print('  ✅ Dlib predictor loaded successfully!')
except Exception as e:
    print(f'  ❌ Error loading predictor: {e}')

print('\n' + '=' * 70)
print('🎉 KIỂM TRA HOÀN TẤT!')
print('=' * 70)
print('\n📌 LỆNH CHẠY ỨNG DỤNG:')
print('   python main.py                              # GUI Application (Tkinter)')
print('   python blinkDetect.py                       # Direct Detection')
print('   streamlit run streamlit_app/streamlit_app.py  # Web App (PWA)')
print('\n💡 Xem hướng dẫn chi tiết:')
print('   - MODELS_GUIDE.md     : Hướng dẫn về models')
print('   - README.md           : Tổng quan dự án')
print('   - DEPLOYMENT.md       : Hướng dẫn deployment')
print('=' * 70)
