"""
Integrated ML Model Trainer - Production Version
Trains multiple models on asteroid impact data with robust error handling
FIXED: Neural networks now save in .keras format (modern standard)
"""

import pandas as pd
import numpy as np
import pickle
import json
import sys
import os
from datetime import datetime
from pathlib import Path
import warnings

# Suppress only specific warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Plotting
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

# TensorFlow
import tensorflow as tf
from tensorflow import keras

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')


class IntegratedMLTrainer:
    def __init__(self, project_root=None):
        """
        Initialize the ML trainer
        
        Parameters:
        -----------
        project_root : Path or str, optional
            Project root directory. If None, assumes script is in project_root/src/ml_models/
        """
        # Determine project root
        if project_root is None:
            # Assume script is in project_root/src/ml_models/
            self.project_root = Path(__file__).parent.parent.parent
        else:
            self.project_root = Path(project_root)
        
        # Define paths
        self.data_dir = self.project_root / 'data'
        self.models_dir = self.project_root / 'models'
        self.plots_dir = self.project_root / 'plots'
        
        # Create necessary directories
        self.models_dir.mkdir(exist_ok=True)
        self.plots_dir.mkdir(exist_ok=True)
        
        # Model storage
        self.models = {}
        self.scalers = {}
        self.feature_columns = None
        self.target_columns = ['damage_radius_km', 'earthquake_magnitude', 'crater_diameter_km']
        self.training_history = {}
        
        print("="*70)
        print("INTEGRATED ML TRAINER - PRODUCTION VERSION")
        print("="*70)
        print(f"Project Root: {self.project_root}")
        print(f"Data Directory: {self.data_dir}")
        print(f"Models Directory: {self.models_dir}")
        print(f"Plots Directory: {self.plots_dir}")
        print("="*70)
    
    def load_integrated_data(self):
        """Load and validate the integrated dataset"""
        dataset_path = self.data_dir / 'processed' / 'integrated_ml_dataset.csv'
        
        print(f"\nLoading dataset from: {dataset_path}")
        
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}\n"
                "Please run: python src/ml_models/data_integration_pipeline.py"
            )
        
        try:
            df = pd.read_csv(dataset_path)
            print(f"✓ Loaded {len(df)} samples with {len(df.columns)} columns")
            
            # Validate target columns exist
            missing_targets = [col for col in self.target_columns if col not in df.columns]
            if missing_targets:
                raise ValueError(f"Missing target columns: {missing_targets}")
            
            # Remove metadata columns
            metadata_cols = ['asteroid_id', 'asteroid_name', 'observation_date']
            cols_to_drop = [col for col in metadata_cols if col in df.columns]
            if cols_to_drop:
                df = df.drop(columns=cols_to_drop)
                print(f"  Removed metadata columns: {cols_to_drop}")
            
            # Clean data
            df = self._clean_data(df)
            
            return df
            
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            raise
    
    def _clean_data(self, df):
        """Clean data: handle missing values and infinities"""
        print("\nCleaning data...")
        
        initial_missing = df.isnull().sum().sum()
        print(f"  Missing values: {initial_missing}")
        
        # Get numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Replace infinities with NaN
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        
        # Fill missing values with median (only once)
        if df[numeric_cols].isnull().any().any():
            medians = df[numeric_cols].median()
            df[numeric_cols] = df[numeric_cols].fillna(medians)
        
        final_missing = df.isnull().sum().sum()
        print(f"  Missing values after cleaning: {final_missing}")
        
        if final_missing > 0:
            print(f"  ⚠️  Warning: {final_missing} missing values remain")
            # Drop rows with remaining missing values
            df = df.dropna()
            print(f"  Dropped rows, new size: {len(df)}")
        
        print("✓ Data cleaned successfully")
        
        return df
    
    def prepare_features_targets(self, df):
        """Separate and validate features and targets"""
        print("\n" + "="*70)
        print("PREPARING FEATURES AND TARGETS")
        print("="*70)
        
        # Validate all target columns exist
        for target in self.target_columns:
            if target not in df.columns:
                raise ValueError(f"Target column '{target}' not found in dataset")
        
        # Feature columns = all columns except targets
        self.feature_columns = [col for col in df.columns 
                               if col not in self.target_columns]
        
        if len(self.feature_columns) == 0:
            raise ValueError("No feature columns found!")
        
        X = df[self.feature_columns].copy()
        y = df[self.target_columns].copy()
        
        # Validate no missing values
        if X.isnull().any().any():
            raise ValueError("Features contain missing values after cleaning!")
        if y.isnull().any().any():
            raise ValueError("Targets contain missing values after cleaning!")
        
        print(f"\n✓ Features: {X.shape}")
        print(f"✓ Targets: {y.shape}")
        print(f"\nFeature columns ({len(self.feature_columns)}):")
        for i, col in enumerate(self.feature_columns[:10], 1):
            print(f"  {i:2d}. {col}")
        if len(self.feature_columns) > 10:
            print(f"  ... and {len(self.feature_columns) - 10} more")
        
        print(f"\nTarget columns:")
        for i, col in enumerate(self.target_columns, 1):
            print(f"  {i}. {col}")
        
        return X, y
    
    def train_all_models(self, X, y):
        """Train multiple ML models with proper error handling"""
        print("\n" + "="*70)
        print("TRAINING ML MODELS")
        print("="*70)
        
        # Split data
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=True
            )
        except Exception as e:
            raise RuntimeError(f"Error splitting data: {e}")
        
        print(f"\nData split:")
        print(f"  Training: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
        print(f"  Testing: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
        
        # Scale features
        print("\nScaling features...")
        try:
            scaler = RobustScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers['features'] = scaler
            print("✓ Features scaled using RobustScaler")
        except Exception as e:
            raise RuntimeError(f"Error scaling features: {e}")
        
        # Train models for each target
        for target in self.target_columns:
            print(f"\n{'='*70}")
            print(f"TRAINING MODELS FOR: {target}")
            print(f"{'='*70}")
            
            try:
                self._train_target_models(
                    target, 
                    X_train_scaled, X_test_scaled,
                    y_train[target], y_test[target]
                )
            except Exception as e:
                print(f"❌ Error training models for {target}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if len(self.models) == 0:
            raise RuntimeError("No models were trained successfully!")
        
        return self.models
    
    def _train_target_models(self, target, X_train, X_test, y_train, y_test):
        """Train all model types for a specific target"""
        scores = {}
        predictions = {}
        
        # 1. Ridge Regression (Baseline)
        print("\n1. Ridge Regression (Baseline)...")
        try:
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_train, y_train)
            ridge_pred = ridge.predict(X_test)
            ridge_score = r2_score(y_test, ridge_pred)
            ridge_mae = mean_absolute_error(y_test, ridge_pred)
            
            print(f"   R² Score: {ridge_score:.4f}")
            print(f"   MAE: {ridge_mae:.4f}")
            
            self.models[f'{target}_ridge'] = ridge
            scores['ridge'] = ridge_score
            predictions['Ridge'] = ridge_pred
            
        except Exception as e:
            print(f"   ✗ Failed: {e}")
        
        # 2. Random Forest
        print("\n2. Random Forest...")
        try:
            rf = RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                verbose=0
            )
            rf.fit(X_train, y_train)
            rf_pred = rf.predict(X_test)
            rf_score = r2_score(y_test, rf_pred)
            rf_mae = mean_absolute_error(y_test, rf_pred)
            
            print(f"   R² Score: {rf_score:.4f}")
            print(f"   MAE: {rf_mae:.4f}")
            
            self.models[f'{target}_rf'] = rf
            scores['rf'] = rf_score
            predictions['RF'] = rf_pred
            
            # Feature importance (only for tree-based models)
            self._print_feature_importance(rf, target)
            
        except Exception as e:
            print(f"   ✗ Failed: {e}")
        
        # 3. Gradient Boosting
        print("\n3. Gradient Boosting...")
        try:
            gb = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42,
                verbose=0
            )
            gb.fit(X_train, y_train)
            gb_pred = gb.predict(X_test)
            gb_score = r2_score(y_test, gb_pred)
            gb_mae = mean_absolute_error(y_test, gb_pred)
            
            print(f"   R² Score: {gb_score:.4f}")
            print(f"   MAE: {gb_mae:.4f}")
            
            self.models[f'{target}_gb'] = gb
            scores['gb'] = gb_score
            predictions['GB'] = gb_pred
            
        except Exception as e:
            print(f"   ✗ Failed: {e}")
        
        # 4. Neural Network
        print("\n4. Neural Network...")
        try:
            nn = self.build_neural_network(X_train.shape[1])
            
            early_stop = keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=0
            )
            
            history = nn.fit(
                X_train, y_train,
                validation_split=0.2,
                epochs=100,
                batch_size=32,
                callbacks=[early_stop],
                verbose=0
            )
            
            nn_pred = nn.predict(X_test, verbose=0)
            
            # Ensure correct shape
            if nn_pred.ndim > 1:
                nn_pred = nn_pred.flatten()
            
            nn_score = r2_score(y_test, nn_pred)
            nn_mae = mean_absolute_error(y_test, nn_pred)
            
            print(f"   R² Score: {nn_score:.4f}")
            print(f"   MAE: {nn_mae:.4f}")
            print(f"   Epochs: {len(history.history['loss'])}")
            
            self.models[f'{target}_nn'] = nn
            scores['nn'] = nn_score
            predictions['NN'] = nn_pred
            
        except Exception as e:
            print(f"   ✗ Failed: {e}")
        
        # Determine best model
        if scores:
            best_model = max(scores, key=scores.get)
            best_score = scores[best_model]
            
            print(f"\n{'='*70}")
            print(f"✓ BEST MODEL: {best_model.upper()} (R²={best_score:.4f})")
            print(f"{'='*70}")
            
            # Store history
            self.training_history[target] = {
                'scores': scores,
                'best_model': best_model,
                'best_score': best_score
            }
            
            # Create comparison plot
            if predictions:
                self._plot_comparison(y_test, predictions, target)
        else:
            print(f"\n⚠️  No models trained successfully for {target}")
    
    def build_neural_network(self, input_dim):
        """Build neural network architecture"""
        model = keras.Sequential([
            keras.layers.Dense(128, activation='relu', input_shape=(input_dim,)),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dropout(0.1),
            keras.layers.Dense(16, activation='relu'),
            keras.layers.Dense(1)  # Single output
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def _print_feature_importance(self, model, target):
        """Print feature importance for tree-based models"""
        if not hasattr(model, 'feature_importances_'):
            return
        
        try:
            importance = list(zip(self.feature_columns, model.feature_importances_))
            importance.sort(key=lambda x: x[1], reverse=True)
            
            print(f"\n   Top 5 Features:")
            for feat, imp in importance[:5]:
                print(f"     • {feat:30s} {imp:.4f}")
            
            # Store in history
            if target in self.training_history:
                self.training_history[target]['top_features'] = [
                    (f, float(i)) for f, i in importance[:10]
                ]
        except Exception as e:
            print(f"   Could not compute feature importance: {e}")
    
    def _plot_comparison(self, y_true, predictions, target):
        """Create model comparison plot"""
        try:
            n_models = len(predictions)
            n_cols = 2
            n_rows = (n_models + 1) // 2
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 5*n_rows))
            if n_rows == 1:
                axes = axes.reshape(1, -1)
            
            fig.suptitle(f'Model Comparison: {target}', fontsize=14, fontweight='bold')
            
            for idx, (name, y_pred) in enumerate(predictions.items()):
                row = idx // n_cols
                col = idx % n_cols
                ax = axes[row, col]
                
                # Scatter plot
                ax.scatter(y_true, y_pred, alpha=0.5, s=20, edgecolors='k', linewidths=0.5)
                
                # Perfect prediction line
                min_val = min(y_true.min(), y_pred.min())
                max_val = max(y_true.max(), y_pred.max())
                ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect')
                
                # Metrics
                r2 = r2_score(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                rmse = np.sqrt(mean_squared_error(y_true, y_pred))
                
                ax.set_xlabel('Actual', fontsize=10)
                ax.set_ylabel('Predicted', fontsize=10)
                ax.set_title(f'{name}\nR²={r2:.3f}, MAE={mae:.3f}, RMSE={rmse:.3f}', fontsize=10)
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            # Hide unused subplots
            for idx in range(n_models, n_rows * n_cols):
                row = idx // n_cols
                col = idx % n_cols
                axes[row, col].set_visible(False)
            
            plt.tight_layout()
            
            # Save to plots directory
            plot_path = self.plots_dir / f'model_comparison_{target}.png'
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"   ✓ Plot saved: {plot_path}")
            
        except Exception as e:
            print(f"   ⚠️  Could not create plot: {e}")
    
    def save_models(self):
        """Save all trained models and metadata"""
        print("\n" + "="*70)
        print("SAVING MODELS")
        print("="*70)
        
        saved_count = 0
        failed_count = 0
        
        # Save each model
        for name, model in self.models.items():
            try:
                if 'nn' in name:
                    # ✅ FIXED: Save in new .keras format instead of .h5
                    filepath = self.models_dir / f'{name}.keras'
                    model.save(filepath)
                else:
                    filepath = self.models_dir / f'{name}.pkl'
                    with open(filepath, 'wb') as f:
                        pickle.dump(model, f)
                
                print(f"✓ {name:40s}")
                saved_count += 1
                
            except Exception as e:
                print(f"✗ {name:40s} - Error: {e}")
                failed_count += 1
        
        # Save scalers
        try:
            scalers_path = self.models_dir / 'scalers.pkl'
            with open(scalers_path, 'wb') as f:
                pickle.dump(self.scalers, f)
            print(f"✓ {'scalers.pkl':40s}")
            saved_count += 1
        except Exception as e:
            print(f"✗ scalers.pkl - Error: {e}")
            failed_count += 1
        
        # Save feature columns
        try:
            features_path = self.models_dir / 'feature_columns.json'
            with open(features_path, 'w') as f:
                json.dump(self.feature_columns, f, indent=2)
            print(f"✓ {'feature_columns.json':40s}")
            saved_count += 1
        except Exception as e:
            print(f"✗ feature_columns.json - Error: {e}")
            failed_count += 1
        
        # Save training history
        try:
            history_path = self.models_dir / 'training_history.json'
            with open(history_path, 'w') as f:
                json.dump(self.training_history, f, indent=2)
            print(f"✓ {'training_history.json':40s}")
            saved_count += 1
        except Exception as e:
            print(f"✗ training_history.json - Error: {e}")
            failed_count += 1
        
        print(f"\n✓ Saved: {saved_count} files")
        if failed_count > 0:
            print(f"✗ Failed: {failed_count} files")
        print(f"✓ Location: {self.models_dir}")
    
    def generate_report(self):
        """Generate comprehensive training report"""
        report_lines = [
            "="*70,
            "           ML MODEL TRAINING REPORT",
            "="*70,
            "",
            f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Project Root: {self.project_root}",
            f"Dataset: {self.data_dir / 'processed' / 'integrated_ml_dataset.csv'}",
            "",
            "="*70,
            "MODEL PERFORMANCE SUMMARY",
            "="*70,
        ]
        
        for target, hist in self.training_history.items():
            report_lines.append(f"\n{target}:")
            report_lines.append("-"*70)
            
            for model, score in hist['scores'].items():
                marker = "*" if model == hist['best_model'] else " "  # Changed from ★ to *
                report_lines.append(f"{marker} {model:15s} R² = {score:.4f}")
            
            if 'top_features' in hist:
                report_lines.append("\nTop 3 Features:")
                for feat, imp in hist['top_features'][:3]:
                    report_lines.append(f"  - {feat:30s} {imp:.4f}")  # Changed from • to -
            report_lines.append("")
        
        report_lines.extend([
            "="*70,
            "FILES CREATED",
            "="*70,
            f"\nModels: {self.models_dir}",
            f"Plots: {self.plots_dir}",
            "",
            "="*70,
            "NEXT STEPS",
            "="*70,
            "1. Test predictions:",
            "   python src/ml_models/unified_predictor.py",
            "",
            "2. Start API server:",
            "   python src/api/trajectory_api.py",
            "",
            "3. Open frontend:",
            "   start frontend/simulation.html",
            "",
            "="*70,
        ])
        
        report_text = "\n".join(report_lines)
        
        # Save report
        report_path = self.project_root / 'training_report.txt'
        try:
            with open(report_path, 'w', encoding='utf-8') as f:  # Added encoding
                f.write(report_text)
            print(report_text)
            print(f"\n✓ Report saved: {report_path}")
        except Exception as e:
            print(report_text)
            print(f"\n⚠️  Could not save report: {e}")


# Main execution
def main():
    """Main training function"""
    try:
        # Initialize trainer
        trainer = IntegratedMLTrainer()
        
        # Load data
        df = trainer.load_integrated_data()
        
        # Prepare features and targets
        X, y = trainer.prepare_features_targets(df)
        
        # Train models
        models = trainer.train_all_models(X, y)
        
        # Save everything
        trainer.save_models()
        
        # Generate report
        trainer.generate_report()
        
        print("\n" + "="*70)
        print("✓ TRAINING COMPLETE!")
        print("="*70)
        print(f"\nModels trained: {len(models)}")
        print(f"Models directory: {trainer.models_dir}")
        print(f"Plots directory: {trainer.plots_dir}")
        print("\nYou can now:")
        print("  1. Test predictions: python src/ml_models/unified_predictor.py")
        print("  2. Start API: python src/api/trajectory_api.py")
        
        return 0
        
    except Exception as e:
        print("\n" + "="*70)
        print("❌ TRAINING FAILED")
        print("="*70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())