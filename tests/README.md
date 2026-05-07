### To test the API, run the following commands:

# Defective image — should be is_anomaly: true
python test_api.py --image data/mvtec/leather/test/color/000.png --category leather

# Good image — should be is_anomaly: false
python test_api.py --image data/mvtec/leather/test/good/000.png --category leather