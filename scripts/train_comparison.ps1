$ErrorActionPreference = "Stop"

Write-Host "=========================================="
Write-Host "STEP 1: Training ResNet-18 (Safe Mode)"
Write-Host "=========================================="
python scripts/train_model.py --model_name resnet18 --epochs 5 --batch_size 32 --device cpu --num_workers 0 --max_samples 5000

Write-Host "=========================================="
Write-Host "STEP 2: Training VGG-19 (Safe Mode)"
Write-Host "=========================================="
python scripts/train_model.py --model_name vgg19 --epochs 5 --batch_size 32 --device cpu --num_workers 0 --max_samples 5000

Write-Host "=========================================="
Write-Host "STEP 3: Training Custom CNN (Safe Mode)"
Write-Host "=========================================="
python scripts/train_model.py --model_name custom_cnn --epochs 5 --batch_size 32 --device cpu --num_workers 0 --max_samples 5000

Write-Host "=========================================="
Write-Host "All models trained! Generating Comparison Report..."
Write-Host "=========================================="
.\scripts\after_training.ps1
