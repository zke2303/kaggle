import sys
import os
from pathlib import Path

# Crucial: Force importing the local ultralytics package to use the WIoU changes
sys.path.insert(0, os.getcwd())

try:
    import albumentations as A
except ImportError as e:
    print(f"错误: 缺少必要的依赖库: {e}")
    print("请安装: pip install pandas matplotlib numpy pyyaml albumentations")
    sys.exit(1)

from ultralytics import YOLO
from utils.plotting import plot_evaluation_metrics, plot_annotation_pair_plot


# get_augmentations
# 数据增强
def get_augmentations():
    
    """
    增强来自 Albumentations 库，主要用于图像增强（Image Augmentation）。
    RandomBrightnessContrast: 调整图像亮度、对比度
    RandomGamma: 调整图像伽马值
    HueSaturationValue: 调整图像色调、饱和度、亮度
    GaussNoise: 添加高斯噪声
    RandomShadow: 添加随机阴影
    """
    return [
        A.RandomBrightnessContrast(p=0.5),
        A.RandomGamma(p=0.5),
        A.HueSaturationValue(p=0.5),
        A.GaussNoise(p=0.2), # Random Noise
        # Random Shadow (if supported by installed version, otherwise skip or replace)
        A.RandomShadow(p=0.2), 
    ] if hasattr(A, 'GaussNoise') else []


def get_unique_run_name(project_dir, base_name):
    """
    Get a unique run name by appending a counter if the directory already exists.
    e.g., name, name2, name3, ...
    """
    project_path = Path(project_dir)
    # If project dir doesn't exist, the first run is safe
    if not project_path.exists():
        return base_name
        
    name = base_name
    counter = 2
    # Check if the directory exists
    while (project_path / name).exists():
        name = f"{base_name}{counter}"
        counter += 1
    return name

def train(resume=False, project_name="wiou_fall_detcetion", base_name="wiou_training_run",
          data_config_path='data/le2i_fall_dataset.yaml', epochs=100, imgsz=640, batch=16,
          model_path='yolov8s.pt'):
    """
    Main training function
    
    Args:
        resume (bool): Whether to attempt to resume from the latest checkpoint.
        project_name (str): Project name for saving results.
        base_name (str): Base name for training runs.
        data_config_path (str): Path to the data config YAML file.
        epochs (int): Number of training epochs.
        imgsz (int): Image size for training.
        batch (int): Batch size.
        model_path (str): Path to pretrained model.
    """
    # Check if project directory exists
    project_dir = Path(project_name).resolve()
    
    # ----------------- RESUME LOGIC -----------------
    resume_path = None
    run_name = None
    
    # Find latest run to potentially resume
    if resume and project_dir.exists():
         # Filter directories that match the base_name pattern
         runs = sorted([d for d in project_dir.iterdir() if d.is_dir() and d.name.startswith(base_name)], key=lambda x: x.stat().st_mtime)
         if runs:
             latest_run = runs[-1]
             # Check for last.pt in weights directory
             last_pt = latest_run / 'weights' / 'last.pt'
             if last_pt.exists():
                 print(f"Found interrupted training at {latest_run}. Resuming...")
                 resume_path = str(last_pt)
                 run_name = latest_run.name
    
    # Initialize model
    if resume_path:
        model = YOLO(resume_path)
        print(f"Resuming from checkpoint: {resume_path}")
    else:
        # Start new training
        run_name = get_unique_run_name(project_dir, base_name)
        print(f"Starting new training run: {run_name}")
        model = YOLO(model_path) # Load pretrained model

    # ----------------- CALLBACK -----------------
    def on_train_epoch_end(trainer):
        """
        Callback to save checkpoint with custom name every epoch.
        Deletes the previous epoch's checkpoint to save storage space.
        """
        import shutil
        current_epoch = trainer.epoch + 1
        save_dir = Path(trainer.save_dir) / 'weights'
        last_ckpt = save_dir / 'last.pt'
        
        # Ensure the source file exists
        if last_ckpt.exists():
            # Delete previous epoch's checkpoint to save storage
            if current_epoch > 1:
                prev_name = f"{run_name}_epoch{current_epoch - 1}.pt"
                prev_path = save_dir / prev_name
                if prev_path.exists():
                    try:
                        prev_path.unlink()
                        print(f"Deleted previous checkpoint: {prev_path}")
                    except Exception as e:
                        print(f"Error deleting previous checkpoint: {e}")
            
            # Naming convention: DatasetName_epochX.pt
            new_name = f"{run_name}_epoch{current_epoch}.pt"
            dest_path = save_dir / new_name
            
            try:
                shutil.copy(last_ckpt, dest_path)
                print(f"Saved custom checkpoint: {dest_path}")
            except Exception as e:
                print(f"Error saving custom checkpoint: {e}")

    # Register the callback
    model.add_callback("on_train_epoch_end", on_train_epoch_end)

    # Get custom augmentations
    custom_augmentations = get_augmentations()
    
    print("Starting training...")
    print(f"  Project: {project_name}")
    print(f"  Data: {data_config_path}")
    print(f"  Epochs: {epochs}")
    print(f"  Image size: {imgsz}")
    print(f"  Batch size: {batch}")
    
    # Train arguments
    train_args = dict(
        data=data_config_path, 
        epochs=epochs, 
        imgsz=imgsz, 
        name=run_name,
        project=str(project_dir),
        batch=batch,
        augmentations=custom_augmentations,
        save=True, # Save checkpoints
        exist_ok=True if resume_path else False, # Write to existing directory if resuming
    )
    
    if resume_path:
        train_args['resume'] = True
    
    # Start training
    results = model.train(**train_args)
    
    print("Training finished.")
    
    # Post-training Analysis
    save_dir = Path(project_dir) / run_name
    results_csv = save_dir / 'results.csv'
    
    # Plot results if available
    if results_csv.exists():
        print(f"Found training results: {results_csv}")
        plot_evaluation_metrics(results_csv)
    
    # Plot feature distribution for dataset
    data_yaml = Path(data_config_path)
    if data_yaml.exists():
        plot_save_path = save_dir / 'annotation_pair_plot.png'
        print(f"Plotting feature pair plot to {plot_save_path}...")
        plot_annotation_pair_plot(str(data_yaml), save_path=plot_save_path)



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='使用 WIoU 损失函数训练 YOLOv8 跌倒检测模型')
    
    # 恢复训练选项
    parser.add_argument('--resume', action='store_true', 
                        help='从最新的检查点恢复训练')
    
    # 训练参数
    parser.add_argument('--project', type=str, default='runs/wiou_fall_detcetion',
                        help='项目名称,用于保存训练结果 (默认: runs/wiou_fall_detcetion)')
    parser.add_argument('--name', type=str, default='wiou_training_run',
                        help='训练运行的基础名称 (默认: wiou_training_run)')
    parser.add_argument('--data', type=str, default='datasets/fall_dataset/data.yml',
                        help='数据集配置文件路径 (默认: datasets/fall_dataset/data.yml)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数 (默认: 100)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='训练图像尺寸 (默认: 640)')
    parser.add_argument('--batch', type=int, default=16,
                        help='批次大小 (默认: 16)')
    parser.add_argument('--model', type=str, default='yolov8s.pt',
                        help='预训练模型路径 (默认: yolov8s.pt)')
    
    args = parser.parse_args()
    
    train(
        resume=args.resume,
        project_name=args.project,
        base_name=args.name,
        data_config_path=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        model_path=args.model
    )

