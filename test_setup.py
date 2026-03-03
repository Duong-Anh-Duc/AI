#!/usr/bin/env python3
"""
Script kiểm tra dự án Giám sát tập trung học sinh
"""
import sys
import os

print('=' * 70)
print('KIỂM TRA DỰ ÁN GIÁM SÁT TẬP TRUNG HỌC SINH')
print('=' * 70)

# Test imports
print('\nKIỂM TRA DEPENDENCIES:')
try:
    import cv2
    print('  OK OpenCV:', cv2.__version__)
except Exception as e:
    print('  FAILED OpenCV:', e)

try:
    import dlib
    print('  OK Dlib: Installed')
except Exception as e:
    print('  FAILED Dlib:', e)

try:
    import numpy as np
    print('  OK NumPy:', np.__version__)
except Exception as e:
    print('  FAILED NumPy:', e)

try:
    import scipy
    print('  OK SciPy:', scipy.__version__)
except Exception as e:
    print('  FAILED SciPy:', e)

try:
    import pygame
    print(f'  OK Pygame: {pygame.__version__} (for audio)')
except Exception as e:
    print('  FAILED Pygame:', e)

try:
    import streamlit
    print(f'  OK Streamlit: {streamlit.__version__}')
except Exception as e:
    print('  FAILED Streamlit:', e)

# Test models
print('\nKIỂM TRA MODELS:')
models = [
    'models/haarcascade_frontalface_default.xml',
    'models/shape_predictor_68_face_landmarks.dat',
    'alarm.wav',
    'streamlit_app/alarm.mp3'
]
for model in models:
    if os.path.exists(model):
        size = os.path.getsize(model) / 1024 / 1024
        print(f'  OK {model} ({size:.1f}MB)')
    else:
        print(f'  MISSING {model} - THIEU!')

# Test dlib predictor
print('\nTEST DLIB PREDICTOR:')
try:
    import dlib
    predictor = dlib.shape_predictor('models/shape_predictor_68_face_landmarks.dat')
    print('  OK Dlib predictor loaded successfully!')
except Exception as e:
    print(f'  ERROR Error loading predictor: {e}')

print('\n' + '=' * 70)
print('KIỂM TRA HOÀN TẤT!')
print('=' * 70)
print('\nLỆNH CHẠY ỨNG DỤNG:')
print('   python main.py                              # Ứng dụng GUI (Tkinter)')
print('   python blinkDetect.py                       # Phát hiện trực tiếp')
print('   streamlit run streamlit_app/streamlit_app.py  # Ứng dụng Web (PWA)')
print('\nXem hướng dẫn chi tiết:')
print('   - MODELS_GUIDE.md     : Hướng dẫn về models')
print('   - README.md           : Tổng quan dự án')
print('   - DEPLOYMENT.md       : Hướng dẫn deployment')
print('=' * 70)
