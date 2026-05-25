# train.py
import pandas as pd
import pickle
import lightgbm as lgb
import optuna
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss
from sklearn.calibration import IsotonicRegression
from preprocessing import load_and_preprocess

def train_model(X_train, y_train, X_val, y_val, cat_features, model_name="CTR", n_trials=30):
    print(f"\n=== Training {model_name} ===")
    
    def objective(trial):
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15),
            'num_leaves': trial.suggest_int('num_leaves', 31, 255),
            'max_depth': trial.suggest_int('max_depth', 4, 12),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 20, 150),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 0.95),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 0.95),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
            'verbose': -1,
            'seed': 42,
            'lambda_l1': trial.suggest_float('lambda_l1', 0, 10),
            'lambda_l2': trial.suggest_float('lambda_l2', 0, 10)
        }
        pos_weight = max(1.0, (len(y_train) - y_train.sum()) / y_train.sum())
        params['scale_pos_weight'] = pos_weight
        
        train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_features, free_raw_data=False)
        val_data = lgb.Dataset(X_val, label=y_val, categorical_feature=cat_features, reference=train_data, free_raw_data=False)
        
        model = lgb.train(params, train_data, num_boost_round=1200,
                          valid_sets=[val_data], callbacks=[lgb.early_stopping(80, verbose=False)])
        pred = model.predict(X_val)
        return roc_auc_score(y_val, pred)
    
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    
    # Final Model
    best_params = study.best_params
    best_params.update({'objective': 'binary', 'metric': 'auc', 'boosting_type': 'gbdt',
                       'verbose': -1, 'seed': 42})
    best_params['scale_pos_weight'] = max(1.0, (len(y_train) - y_train.sum()) / y_train.sum())
    
    train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_features)
    val_data = lgb.Dataset(X_val, label=y_val, categorical_feature=cat_features, reference=train_data)
    
    final_model = lgb.train(best_params, train_data, num_boost_round=2000,
                            valid_sets=[val_data], callbacks=[lgb.early_stopping(100)])
    
    # Calibration
    raw_pred = final_model.predict(X_val)
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(raw_pred, y_val)
    
    print(f"\n=== {model_name} Final Metrics ===")
    calibrated_pred = calibrator.transform(raw_pred)
    print("ROC-AUC :", round(roc_auc_score(y_val, calibrated_pred), 4))
    print("PR-AUC  :", round(average_precision_score(y_val, calibrated_pred), 4))
    print("LogLoss :", round(log_loss(y_val, calibrated_pred), 4))
    print("Brier   :", round(brier_score_loss(y_val, calibrated_pred), 4))
    
    return final_model, calibrator


if __name__ == "__main__":
    df = load_and_preprocess(
        "/home/workdir/attachments/events_train.csv",
        "/home/workdir/attachments/brand_metadata.csv",
        "/home/workdir/attachments/user_metadata.csv",
        is_train=True
    )
    
    # Feature Columns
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
    
    # Time split
    df = df.sort_values('SESSION_START_AT_UTC').reset_index(drop=True)
    split_idx = int(len(df) * 0.82)
    
    X_train = df.iloc[:split_idx][feature_cols]
    y_train = df.iloc[:split_idx]['CLICKED']
    X_val = df.iloc[split_idx:][feature_cols]
    y_val = df.iloc[split_idx:]['CLICKED']
    
    # Train CTR
    model_ctr, calibrator_ctr = train_model(X_train, y_train, X_val, y_val, cat_features, "CTR", n_trials=30)
    
    # Add pred_ctr for CVR
    df['pred_ctr'] = calibrator_ctr.transform(model_ctr.predict(df[feature_cols]))
    feature_cols_cvr = feature_cols + ['pred_ctr']
    
    # Train CVR
    df_clicked = df[df['CLICKED'] == 1].copy().sort_values('SESSION_START_AT_UTC').reset_index(drop=True)
    split_idx_cvr = int(len(df_clicked) * 0.82)
    X_train_cvr = df_clicked.iloc[:split_idx_cvr][feature_cols_cvr]
    y_train_cvr = df_clicked.iloc[:split_idx_cvr]['CONVERTED']
    X_val_cvr = df_clicked.iloc[split_idx_cvr:][feature_cols_cvr]
    y_val_cvr = df_clicked.iloc[split_idx_cvr:]['CONVERTED']
    
    model_cvr, calibrator_cvr = train_model(X_train_cvr, y_train_cvr, X_val_cvr, y_val_cvr, cat_features, "CVR", n_trials=25)
    
    # Save
    with open('model_ctr.pkl', 'wb') as f:
        pickle.dump((model_ctr, calibrator_ctr), f)
    with open('model_cvr.pkl', 'wb') as f:
        pickle.dump((model_cvr, calibrator_cvr), f)
    
    print("\n🎉 Training completed successfully!")