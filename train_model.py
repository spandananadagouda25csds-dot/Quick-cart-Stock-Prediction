import pandas as pd, numpy as np, os, joblib, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, classification_report
p='/mnt/data/quickcart_work/data'
stores=pd.read_csv(f'{p}/dim_stores.csv')
skus=pd.read_csv(f'{p}/dim_skus.csv')
suppliers=pd.read_csv(f'{p}/dim_suppliers.csv',na_values=['N/A','missing','--','NA','null'])
events=pd.read_csv(f'{p}/dim_events.csv')
inventory=pd.read_csv(f'{p}/fact_inventory_daily.csv')
inventory['date']=pd.to_datetime(inventory['date']); events['date']=pd.to_datetime(events['date'])
stores['city_display']=stores['city_display'].str.strip().str.title()
suppliers['reliability_score']=suppliers['reliability_score'].fillna(suppliers['reliability_score'].median())
final_df=inventory.copy()
final_df=final_df.merge(stores,on='store_id',how='left',validate='many_to_one')
final_df=final_df.merge(skus.drop(columns=['supplier_id']),on='sku_id',how='left',validate='many_to_one')
final_df=final_df.merge(suppliers,on='supplier_id',how='left',validate='many_to_one')
final_df=final_df.merge(events,on='date',how='left',validate='many_to_one')
ml_df=final_df.copy()
ml_df['reorder_gap']=ml_df['reorder_point']-ml_df['closing_stock']
ml_df['days_of_cover_ratio']=ml_df['days_of_cover']/ml_df['lead_time_days_expected'].replace(0,np.nan)
ml_df['day_of_month']=ml_df['date'].dt.day
festival_start=pd.Timestamp('2026-10-22')
ml_df['days_since_festival_start']=(ml_df['date']-festival_start).dt.days
ml_df=ml_df.sort_values(['store_id','sku_id','date']).copy()
reorder_numeric=ml_df['reorder_placed'].astype(str).str.lower().map({'true':1,'1':1,'yes':1,'false':0,'0':0,'no':0}).fillna(0)
ml_df['is_recent_reorder']=reorder_numeric.groupby([ml_df['store_id'],ml_df['sku_id']]).transform(lambda x:x.shift(1).rolling(window=7,min_periods=1).max()).fillna(0).astype(int)
columns_to_drop=['stockout_risk','date','city_display','event_name','supplier_name','sku_name','categories_supplied','lead_time_days_actual','reorder_placed']
X=ml_df.drop(columns=columns_to_drop,errors='ignore'); y=ml_df['stockout_risk']
numerical_features=X.select_dtypes(include=['int64','float64']).columns.tolist()
categorical_features=X.select_dtypes(include=['object','category','bool']).columns.tolist()
train_mask=ml_df['date']<='2026-10-23'; test_mask=ml_df['date']>='2026-10-24'
X_train=X.loc[train_mask].copy(); X_test=X.loc[test_mask].copy(); y_train=y.loc[train_mask].copy(); y_test=y.loc[test_mask].copy()
preprocessor=ColumnTransformer(transformers=[('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),numerical_features),('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),categorical_features)])
model=Pipeline([('preprocessor',preprocessor),('classifier',LogisticRegression(class_weight='balanced',max_iter=2000,random_state=42))])
model.fit(X_train,y_train)
pred=model.predict(X_test)
print('sklearn',sklearn.__version__,'shape',X.shape,'features',len(X.columns))
print('accuracy',accuracy_score(y_test,pred),'imminent recall',recall_score(y_test,pred,labels=['Imminent'],average='macro'))
print(classification_report(y_test,pred,labels=['Safe','At-Risk','Imminent'],zero_division=0))
joblib.dump(model,'/mnt/data/quickcart_work/quickcart_stockout_model.pkl')
joblib.dump(X.columns.tolist(),'/mnt/data/quickcart_work/model_features.pkl')
final_df.to_csv('/mnt/data/quickcart_work/data/quickcart_merged_dataset.csv',index=False)
print('saved model')
