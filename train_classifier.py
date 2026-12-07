#!/usr/bin/env python3
"""
Material Classifier Training Script
Trains a CNN model to classify fire types (Class A, B, C, D, K)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import argparse
from pathlib import Path
import time
from tqdm import tqdm

class FireClassifierTrainer:
    """Trainer for fire classification model"""
    
    def __init__(self, data_dir, epochs=30, batch_size=16, learning_rate=0.001):
        self.data_dir = Path(data_dir)
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\n🖥️  Using device: {self.device}")
        if self.device.type == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
        
        # Define classes
        self.classes = ['class_a', 'class_b', 'class_c', 'class_d', 'class_k']
        self.num_classes = len(self.classes)
        
    def prepare_data(self):
        """Prepare data loaders"""
        print("\n📊 Preparing datasets...")
        
        # Data transforms
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Load datasets
        train_dir = self.data_dir / 'train'
        val_dir = self.data_dir / 'val'
        
        if not train_dir.exists():
            raise FileNotFoundError(f"Training directory not found: {train_dir}")
        if not val_dir.exists():
            raise FileNotFoundError(f"Validation directory not found: {val_dir}")
        
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
        val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
        
        print(f"   Training samples: {len(train_dataset)}")
        print(f"   Validation samples: {len(val_dataset)}")
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            num_workers=4 if self.device.type == 'cuda' else 0
        )
        
        self.val_loader = DataLoader(
            val_dataset, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=4 if self.device.type == 'cuda' else 0
        )
        
        return len(train_dataset), len(val_dataset)
    
    def build_model(self):
        """Build the classification model"""
        print("\n🏗️  Building model...")
        
        # Use pre-trained ResNet18
        self.model = models.resnet18(pretrained=True)
        
        # Modify final layer for our classes
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, self.num_classes)
        
        self.model = self.model.to(self.device)
        
        print(f"   Model: ResNet18")
        print(f"   Classes: {self.num_classes}")
        
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.epochs}')
        
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss/(pbar.n+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_loss = running_loss / len(self.val_loader)
        val_acc = 100. * correct / total
        
        return val_loss, val_acc
    
    def train(self):
        """Main training loop"""
        print("\n" + "="*70)
        print("🚀 STARTING TRAINING")
        print("="*70)
        
        # Setup training
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=3, factor=0.5
        )
        
        # Create results directory
        results_dir = Path('material_classifier/results/train/weights')
        results_dir.mkdir(parents=True, exist_ok=True)
        
        best_acc = 0.0
        start_time = time.time()
        
        # Training loop
        for epoch in range(self.epochs):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Print results
            print(f"\nEpoch {epoch+1}/{self.epochs}:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), results_dir / 'best.pt')
                print(f"  ✅ New best model saved! (Acc: {val_acc:.2f}%)")
            
            # Save last model
            torch.save(self.model.state_dict(), results_dir / 'last.pt')
        
        # Training complete
        total_time = time.time() - start_time
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE!")
        print("="*70)
        print(f"⏱️  Total time: {total_time/60:.1f} minutes")
        print(f"🎯 Best validation accuracy: {best_acc:.2f}%")
        print(f"💾 Model saved to: {results_dir / 'best.pt'}")
        print("\n📋 NEXT STEP:")
        print("""
Test the complete system:

    python integrated_fire_analysis.py \\
        --fire-model yolov8n.pt \\
        --material-model material_classifier/results/train/weights/best.pt \\
        --video cctv.mp4
""")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Train fire classification model')
    parser.add_argument('--data', type=str, required=True, 
                        help='Path to dataset directory (should contain train/ and val/)')
    parser.add_argument('--epochs', type=int, default=30, 
                        help='Number of training epochs (default: 30)')
    parser.add_argument('--batch', type=int, default=16, 
                        help='Batch size (default: 16)')
    parser.add_argument('--lr', type=float, default=0.001, 
                        help='Learning rate (default: 0.001)')
    
    args = parser.parse_args()
    
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║              🔥 FIRE CLASSIFIER TRAINING 🔥                          ║
║                                                                      ║
║          Training CNN to classify fire types (A, B, C, D, K)        ║
╚══════════════════════════════════════════════════════════════════════╝
""")
    
    # Create trainer
    trainer = FireClassifierTrainer(
        data_dir=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        learning_rate=args.lr
    )
    
    # Prepare data
    trainer.prepare_data()
    
    # Build model
    trainer.build_model()
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()
