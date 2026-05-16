import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import correlation
from seaborn import categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report,mean_absolute_error, mean_squared_error, r2_score)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor)

from script8 import file_path

#Load Dataset
file_path='C:/Users/ranka/PyCharmMiscProject/swiggy_vs_zomato_3000.csv'
df=pd.read_csv(file_path)

#Display Rows
print("\n First 5 Rows")
print(df.head())

#Layout Basic Information

print("\nDataset Shape")
print(df.shape)

#Columns
print("\nFirst 5 Columns")
print(df.columns)

#Dataset Information
print("\nDataset Information")
print(df.info())

#Statistical Summary
print("\nStatistical Information")
print(df.describe())


#Check the missing values
print("\nMissing Values")
print(df.isnull().sum())

#Fill the missing values in columns
numerical_cols=df.select_dtypes(include=np.number).columns
for col in numerical_cols:
    df[col].fillna(df[col].median(), inplace=True)

#Fill missing categorical values with mode
categorical_cols=df.select_dtypes(include='object').columns
for col in categorical_cols:
    df[col].fillna(df[col].mode(), inplace=True)


#Label Encoding
label_encoder = {}
for col in categorical_cols:
    le=LabelEncoder()
    df[col]=le.fit_transform(df[col].astype(str))
    label_encoder[col]=le

print("\nLabel Encoding Successful")

#Correlation Heatmap
plt.figure(figsize=(18,12))
correlation=df.corr()
sns.heatmap(correlation, cmap="coolwarm", linewidths=.5)
plt.title("Correlation Heatmap")
plt.show()


#Top 10 restaurants

if 'average_rating_both_platforms' in df.columns:
    top_restaurants = df.sort_values(
        by='average_rating_both_platforms',
        ascending=False
    ).head(10)

    plt.figure(figsize=(12, 6))
    plt.bar(range(len(top_restaurants)),
            top_restaurants['average_rating_both_platforms'])

    plt.title('⭐ Top 10 Restaurants by Average Rating')
    plt.xlabel('Restaurant Index')
    plt.ylabel('Average Rating')
    plt.show()

#Price Category

if 'price_category' in df.columns:
    plt.figure(figsize=(8,5))
    sns.countplot(x=df['price_category'])
    plt.title('Price Category')
    plt.show()


#Delivery Analysis

if 'swiggy_avg_delivery_time_minutes' in df.columns:
    plt.figure(figsize=(10,6))
    sns.histplot(
        df['swiggy_avg_delivery_time_minutes'],
        bins=30,
        kde=True,

    )
    plt.title('Swiggy Average Delivery Time Minutes')
    plt.xlabel('Minutes')
    plt.show()

#Zomato

if 'zomato_avg_delivery_time_minutes' in df.columns:
    plt.figure(figsize=(10,5))
    sns.histplot(
        df['zomato_avg_delivery_time_minutes'],
        bins=40,
        kde=True,
    )
    plt.title('Zomato Average Delivery Time Minutes')
    plt.xlabel('Minutes')
    plt.show()


#Revenue Analysis

if 'swiggy_estimated_monthly_revenue_inr' in df.columns:
    plt.figure(figsize=(10,5))
    sns.boxplot(
        x=df['swiggy_estimated_monthly_revenue_inr']
    )
    plt.title('Swiggy Estimated Monthly Revenue Increase')
    plt.show()


#Zomato Revenue

if 'zomato_estimated_monthly_revenue_inr' in df.columns:
    plt.figure(figsize=(10,5))
    sns.boxplot(
        x=df['zomato_estimated_monthly_revenue_inr']
    )

    plt.title('Zomato Estimated Monthly Revenue Increase')
    plt.show()

#Platform Market Share

if('swiggy_market_share_pct' in df.columns and
        'zomato_market_share_pct' in df.columns):
    swiggy_avg=df['swiggy_market_share_pct'].mean()
    zomato_avg=df['zomato_market_share_pct'].mean()

    plt.figure(figsize=(6,6))
    plt.pie(
        [swiggy_avg, zomato_avg],
        labels=[swiggy_avg, zomato_avg],
        autopct='%1.1f%%'
    )
plt.title('Average Market Share Pct')
plt.show()

#Commissions Charged by both the platforms

if('swiggy_platform_commission_pct' in df.columns and
        'zomato_platform_commission_pct' in df.columns):
    swiggy_com=df['swiggy_platform_commission_pct'].mean()
    zomato_com=df['zomato_platform_commission_pct'].mean()

    plt.figure(figsize=(6,6))
    plt.pie(
        [swiggy_com, zomato_com],
        labels=[swiggy_com, zomato_com],
        autopct='%1.1f%%'
    )

plt.title('Average Commission Pct')
plt.show()

#ML Testing
#Predict Restaurant Ratings

if 'average_rating_both_platforms' in df.columns:

    X=df.drop('average_rating_both_platforms',axis=1)
    y=df['average_rating_both_platforms']

    #Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


#Linear Regression

lr=LinearRegression()
lr.fit(X_train,y_train)

lr_pred=lr.predict(X_test)

print("\n------------------------")
print("Linear Regression Result")
print("-------------------------")

print("MAE",mean_absolute_error(y_test,lr_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,lr_pred)))
print("R2",r2_score(y_test,lr_pred))


#Random Forest Regressor

rft=RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
rft.fit(X_train,y_train)
rft_pred=rft.predict(X_test)

print("\n----------------------")
print("Random Forest Result")
print("----------------------")
print("MAE",mean_absolute_error(y_test,rft_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,rft_pred)))
print("R2",r2_score(y_test,rft_pred))


#Gradient Boosting Regressor

gbr=GradientBoostingRegressor(random_state=42)
gbr.fit(X_train,y_train)
gbr_pred=gbr.predict(X_test)
print("\n----------------------")
print("Gradient Boosting Result")
print("----------------------")
print("MAE",mean_absolute_error(y_test,gbr_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,gbr_pred)))
print("R2",r2_score(y_test,gbr_pred))


#Clean Dataset
cleaned_file_name = 'cleaned_swiggy_vs_zomato.csv'

df.to_csv(cleaned_file_name, index=False)




