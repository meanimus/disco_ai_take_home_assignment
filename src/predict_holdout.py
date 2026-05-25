# predict_holdout.py
import pandas as pd
import pickle
from preprocessing import load_and_preprocess

def predict_holdout(events_path, brand_path, user_path, output_path="predictions_holdout.csv"):
    print("🔮 Generating predictions on holdout...")
    
    df = load_and_preprocess(events_path, brand_path, user_path, is_train=False)
    
    # Load models
    with open('model_ctr.pkl', 'rb') as f:
        model_ctr, calibrator_ctr = pickle.load(f)
    with open('model_cvr.pkl', 'rb') as f:
        model_cvr, calibrator_cvr = pickle.load(f)
    
    # Feature columns (must match training)
    num_features = ['hour', 'dayofweek', 'is_weekend', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                    'cat_match', 'cat_mismatch', 'same_brand', 'subcat_overlap',
                    'desc_len_adv', 'desc_len_pub', 'desc_cosine_sim', 'desc_sim_high',
                    'LTV', 'AOV', 'NUM_PURCHASES', 'has_user_meta', 'log_LTV', 'log_AOV',
                    'LTV_per_purchase', 'purchase_intensity', 'num_taxonomy_tags',
                    'brand_pop', 'pub_pop', 'log_brand_pop', 'log_pub_pop',
                    'thankyou', 'thankyou_catmatch', 'thankyou_fullscreen', 'thankyou_same_brand',
                    'user_brand_te_ctr', 'log_user_brand_freq', 'user_brand_past_clicks', 'user_brand_past_impressions',
                    'user_pub_te_ctr', 'log_user_pub_freq', 'user_pub_past_clicks', 'user_pub_past_impressions',
                    'user_cat_ctr', 'user_cat_count', 'user_brand_vs_cat', 'user_pub_vs_cat',
                    'brand_pop_relative_to_user', 'pub_pop_relative_to_user']
    
    te_features = [col for col in df.columns if col.endswith('_te_ctr')]
    cat_features = ['PAGE_TYPE', 'WIDGET_TYPE', 'OS_CLASS', 'BRAND_DISPLAY_PLACEMENT',
                    'PRIMARY_CATEGORY', 'PRIMARY_CATEGORY_pub', 'shipping_method',
                    'widget_page', 'placement_widget', 'brand_pub_pair', 'cat_pair',
                    'LTV_bin', 'AOV_bin', 'NUM_PURCHASES_bin']
    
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
    predict_holdout(
        "/home/workdir/attachments/events_holdout.csv",   # Update this path when holdout is available
        "/home/workdir/attachments/brand_metadata.csv",
        "/home/workdir/attachments/user_metadata.csv"
    )