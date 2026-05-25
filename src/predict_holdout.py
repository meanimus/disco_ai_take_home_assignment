# predict_holdout.py
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
import pandas as pd
import pickle
from preprocessing import load_and_preprocess
from utils import load_config

def predict_holdout(events_path, brand_path, user_path, output_path="predictions_holdout.csv"):
    print("🔮 Generating predictions on holdout...")
    
    cfg = load_config()
    paths = cfg['paths']

    df = load_and_preprocess(events_path, brand_path, user_path, is_train=False,
                             te_encoders_path=paths['te_encoders'])

    # Load models
    with open(paths['model_ctr'], 'rb') as f:
        model_ctr, calibrator_ctr = pickle.load(f)
    with open(paths['model_cvr'], 'rb') as f:
        model_cvr, calibrator_cvr = pickle.load(f)

    # Feature columns
    num_features = cfg['features']['num_features']
    cat_features = cfg['features']['cat_features']
    te_features = [col for col in df.columns if col.endswith('_te_ctr') and not col.startswith('user_')]
    feature_cols = [col for col in num_features + te_features + cat_features if col in df.columns]
    
    # CTR Prediction
    df['pred_click'] = calibrator_ctr.transform(model_ctr.predict(df[feature_cols]))
    
    # CVR Prediction
    df['pred_convert'] = calibrator_cvr.transform(model_cvr.predict(df[feature_cols + ['pred_click']]))
    
    # Save
    submission = df[['pred_click', 'pred_convert']].copy()
    submission.to_csv(output_path, index=False)
    print(f"✅ Predictions saved to {output_path}")
    print(f"Shape: {submission.shape}")


if __name__ == "__main__":
    cfg = load_config()
    paths = cfg['paths']
    predict_holdout(
        paths['events_holdout'],
        paths['brand_metadata'],
        paths['user_metadata'],
        paths['predictions_output']
    )