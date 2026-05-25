# preprocessing.py
import os
import pickle
import pandas as pd
import numpy as np
import json
from sentence_transformers import SentenceTransformer
from category_encoders import TargetEncoder

def load_and_preprocess(events_path, brand_path, user_path, is_train=True, te_encoders_path=None):
    """
    Unified preprocessing function for train and inference.
    Strictly time-aware to prevent leakage.
    """
    print("🚀 Starting preprocessing...")
    
    events = pd.read_csv(events_path)
    brand_meta = pd.read_csv(brand_path)
    user_meta = pd.read_csv(user_path)
    
    # Merges
    df = events.merge(brand_meta, left_on='BRAND_ID', right_on='BRAND_ID', how='left', suffixes=('', '_adv'))
    df = df.merge(brand_meta, left_on='PUBLISHER_UUID', right_on='PUBLISHER_UUID', how='left', suffixes=('', '_pub'))
    df = df.merge(user_meta, on='IDENTITY_UUID', how='left')

    # Label hygiene: CONVERTED is only meaningful when CLICKED == 1.
    # A handful of training rows have CONVERTED=1 with CLICKED=0; zero them out.
    if 'CLICKED' in df.columns and 'CONVERTED' in df.columns:
        df['CONVERTED'] = df['CONVERTED'].fillna(0).astype(int) * df['CLICKED'].fillna(0).astype(int)

    # Time Features
    df['SESSION_START_AT_UTC'] = pd.to_datetime(df['SESSION_START_AT_UTC'], format='ISO8601')
    df['hour'] = df['SESSION_START_AT_UTC'].dt.hour
    df['dayofweek'] = df['SESSION_START_AT_UTC'].dt.dayofweek
    df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
    
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    
    # User Features
    user_cols = ['LTV', 'AOV', 'NUM_PURCHASES', 'BOUGHT_SUBSCRIPTION', 'DISCOUNT_SHOPPER', 'REFUNDED']
    for col in user_cols:
        df[col] = df[col].fillna(0)
    
    df['has_user_meta'] = (df['LTV'] > 0).astype(int)
    df['log_LTV'] = np.log1p(df['LTV'])
    df['log_AOV'] = np.log1p(df['AOV'])
    df['LTV_per_purchase'] = df['LTV'] / (df['NUM_PURCHASES'] + 1)
    df['purchase_intensity'] = df['NUM_PURCHASES'] * df['log_AOV']
    
    for col in ['LTV', 'AOV', 'NUM_PURCHASES']:
        df[f'{col}_bin'] = pd.qcut(df[col], q=5, duplicates='drop', labels=False).fillna(-1).astype('category')
    
    # Text Features
    df['desc_len_adv'] = df['DESCRIPTION'].fillna('').str.len()
    df['desc_len_pub'] = df.get('DESCRIPTION_pub', pd.Series([''] * len(df))).fillna('').str.len()
    
    # Text Embeddings
    print("🔤 Computing description embeddings...")
    try:
        embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        adv_desc = df['DESCRIPTION'].fillna('No description').astype(str).tolist()
        pub_desc = df.get('DESCRIPTION_pub', pd.Series([''] * len(df))).fillna('No description').astype(str).tolist()
        adv_emb = embed_model.encode(adv_desc, batch_size=512, show_progress_bar=True, normalize_embeddings=True)
        pub_emb = embed_model.encode(pub_desc, batch_size=512, show_progress_bar=True, normalize_embeddings=True)
        df['desc_cosine_sim'] = np.sum(adv_emb * pub_emb, axis=1)
        df['desc_sim_high'] = (df['desc_cosine_sim'] > 0.55).astype(int)
    except Exception as e:
        print(f"⚠️ Embeddings skipped: {e}")
        df['desc_cosine_sim'] = 0.0
        df['desc_sim_high'] = 0
    
    # Custom Metadata
    def extract_meta(x):
        if pd.isna(x):
            return pd.Series(['UNKNOWN', 0])
        try:
            d = json.loads(x)
            return pd.Series([d.get('shipping_method', 'UNKNOWN'), len(d.get('taxonomy_tags', []))])
        except:
            return pd.Series(['UNKNOWN', 0])
    meta_df = df['CUSTOM_METADATA'].apply(extract_meta)
    df[['shipping_method', 'num_taxonomy_tags']] = meta_df
    
    # Brand / Publisher Features
    df['PRIMARY_CATEGORY'] = df['PRIMARY_CATEGORY'].fillna('UNKNOWN')
    df['PRIMARY_CATEGORY_pub'] = df['PRIMARY_CATEGORY_pub'].fillna('UNKNOWN')
    df['cat_match'] = (df['PRIMARY_CATEGORY'] == df['PRIMARY_CATEGORY_pub']).astype(int)
    df['cat_mismatch'] = (df['PRIMARY_CATEGORY'] != df['PRIMARY_CATEGORY_pub']).astype(int)
    df['same_brand'] = (df['BRAND_ID'].astype(str) == df['PUBLISHER_UUID'].astype(str)).astype(int)
    
    def jaccard_subcat(row):
        try:
            adv = set(eval(row['SUBCATEGORIES']) if pd.notna(row['SUBCATEGORIES']) else [])
            pub = set(eval(row.get('SUBCATEGORIES_pub', '[]')) if pd.notna(row.get('SUBCATEGORIES_pub')) else [])
            return len(adv & pub) / len(adv | pub) if (adv | pub) else 0.0
        except:
            return 0.0
    df['subcat_overlap'] = df.apply(jaccard_subcat, axis=1)
    
    # Popularity
    brand_freq = df['BRAND_ID'].value_counts()
    pub_freq = df['PUBLISHER_UUID'].value_counts()
    df['brand_pop'] = df['BRAND_ID'].map(brand_freq).fillna(0)
    df['pub_pop'] = df['PUBLISHER_UUID'].map(pub_freq).fillna(0)
    df['log_brand_pop'] = np.log1p(df['brand_pop'])
    df['log_pub_pop'] = np.log1p(df['pub_pop'])
    
    # Contextual Interactions
    df['thankyou'] = (df['PAGE_TYPE'] == 'THANK_YOU').astype(int)
    df['thankyou_catmatch'] = df['thankyou'] * df['cat_match']
    df['thankyou_fullscreen'] = df['thankyou'] * (df['BRAND_DISPLAY_PLACEMENT'] == 'FULLSCREEN').astype(int)
    df['thankyou_same_brand'] = df['thankyou'] * df['same_brand']
    
    df['brand_pub_pair'] = df['BRAND_ID'].astype(str) + "_" + df['PUBLISHER_UUID'].astype(str)
    df['cat_pair'] = df['PRIMARY_CATEGORY'].astype(str) + "_" + df['PRIMARY_CATEGORY_pub'].astype(str)
    
    # ====================== STRICTLY TIME-AWARE USER FEATURES ======================
    print("👥 Creating Time-Aware User Features...")
    df = df.sort_values('SESSION_START_AT_UTC').reset_index(drop=True)
    
    global_ctr = df['CLICKED'].mean() if is_train else 0.0266
    
    # User-Brand
    df['user_brand_pair'] = df['IDENTITY_UUID'].astype(str) + "_" + df['BRAND_ID'].astype(str)
    gb = df.groupby('user_brand_pair')
    df['user_brand_past_clicks'] = gb['CLICKED'].transform(lambda x: x.cumsum().shift(1).fillna(0))
    df['user_brand_past_impressions'] = gb['CLICKED'].transform(lambda x: x.expanding().count().shift(1).fillna(0))
    df['user_brand_te_ctr'] = df['user_brand_past_clicks'] / (df['user_brand_past_impressions'] + 1e-8)
    df['user_brand_te_ctr'] = df['user_brand_te_ctr'].fillna(global_ctr)
    df['log_user_brand_freq'] = np.log1p(df['user_brand_past_impressions'])
    
    # User-Publisher
    df['user_pub_pair'] = df['IDENTITY_UUID'].astype(str) + "_" + df['PUBLISHER_UUID'].astype(str)
    gb_pub = df.groupby('user_pub_pair')
    df['user_pub_past_clicks'] = gb_pub['CLICKED'].transform(lambda x: x.cumsum().shift(1).fillna(0))
    df['user_pub_past_impressions'] = gb_pub['CLICKED'].transform(lambda x: x.expanding().count().shift(1).fillna(0))
    df['user_pub_te_ctr'] = df['user_pub_past_clicks'] / (df['user_pub_past_impressions'] + 1e-8)
    df['user_pub_te_ctr'] = df['user_pub_te_ctr'].fillna(global_ctr)
    df['log_user_pub_freq'] = np.log1p(df['user_pub_past_impressions'])
    
    # User-Category
    df['user_cat_pair'] = df['IDENTITY_UUID'].astype(str) + "_" + df['PRIMARY_CATEGORY'].astype(str)
    gb_cat = df.groupby('user_cat_pair')
    df['user_cat_past_clicks'] = gb_cat['CLICKED'].transform(lambda x: x.cumsum().shift(1).fillna(0))
    df['user_cat_past_count'] = gb_cat['CLICKED'].transform(lambda x: x.expanding().count().shift(1).fillna(0))
    df['user_cat_ctr'] = df['user_cat_past_clicks'] / (df['user_cat_past_count'] + 1e-8)
    df['user_cat_ctr'] = df['user_cat_ctr'].fillna(global_ctr)
    df['user_cat_count'] = df['user_cat_past_count']
    
    df['user_brand_vs_cat'] = df['user_brand_te_ctr'] - df['user_cat_ctr']
    df['user_pub_vs_cat'] = df['user_pub_te_ctr'] - df['user_cat_ctr']
    
    df['brand_pop_relative_to_user'] = df['log_brand_pop'] / (df['log_user_brand_freq'] + 1)
    df['pub_pop_relative_to_user'] = df['log_pub_pop'] / (df['log_user_pub_freq'] + 1)
    
    # Target Encoding
    te_cols = ['BRAND_ID', 'PUBLISHER_UUID', 'brand_pub_pair', 'BRAND_NAME']
    if is_train:
        print("🎯 Time-aware Target Encoding...")
        te_encoders = {}
        for col in te_cols:
            df[f'{col}_te_ctr'] = global_ctr
            te = TargetEncoder(cols=[col], smoothing=20, min_samples_leaf=10)
            for i in range(len(df)//20, len(df), len(df)//40):
                te.fit(df.iloc[:i][[col]], df.iloc[:i]['CLICKED'])
                df.iloc[i:, df.columns.get_loc(f'{col}_te_ctr')] = te.transform(df.iloc[i:][[col]])[col].values
            te.fit(df[[col]], df['CLICKED'])
            te_encoders[col] = te
        if te_encoders_path:
            with open(te_encoders_path, 'wb') as f:
                pickle.dump(te_encoders, f)
    else:
        if te_encoders_path and os.path.exists(te_encoders_path):
            with open(te_encoders_path, 'rb') as f:
                te_encoders = pickle.load(f)
            for col in te_cols:
                df[f'{col}_te_ctr'] = te_encoders[col].transform(df[[col]])[col].values
        else:
            for col in te_cols:
                df[f'{col}_te_ctr'] = global_ctr
    
    # Categorical Features
    cat_cols = ['PAGE_TYPE', 'WIDGET_TYPE', 'OS_CLASS', 'BRAND_DISPLAY_PLACEMENT',
                'PRIMARY_CATEGORY', 'PRIMARY_CATEGORY_pub', 'shipping_method',
                'brand_pub_pair', 'cat_pair', 'LTV_bin', 'AOV_bin', 'NUM_PURCHASES_bin']
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].fillna('UNKNOWN').astype('category')
    
    df['widget_page'] = (df['WIDGET_TYPE'].astype(str) + "_" + df['PAGE_TYPE'].astype(str)).astype('category')
    df['placement_widget'] = (df['BRAND_DISPLAY_PLACEMENT'].fillna('UNKNOWN').astype(str) + 
                             "_" + df['WIDGET_TYPE'].astype(str)).astype('category')
    
    print(f"✅ Preprocessing complete. Shape: {df.shape}")
    return df