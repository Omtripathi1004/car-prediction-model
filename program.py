import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from sklearn.model_selection import train_test_split
df = pd.read_csv("cardekho.csv", low_memory= True)

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df.duplicated())
df = df.replace(r'^\s*$', np.nan, regex=True)
for col in ['mileage(km/ltr/kg)', 'engine', 'max_power', 'seats']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna()
df = df.drop_duplicates()
df = df.drop(columns=["name"])
df["mileage(km/ltr/kg)"]= df["mileage(km/ltr/kg)"].fillna(df["mileage(km/ltr/kg)"].mean())
df["engine"]= df["engine"].fillna(df["engine"].mean())
df["max_power"]= df["max_power"].fillna(df["max_power"].mode())
df["seats"]= df["seats"].fillna(df["seats"].mean())

Q1 = df["selling_price"].quantile(0.25)
Q3 = df["selling_price"].quantile(0.75)
IQR = Q3 - Q1
df = df[(df["selling_price"] >= Q1 - 1.5 * IQR) & (df["selling_price"] <= Q3 + 1.5 * IQR)]

Q1_km = df["km_driven"].quantile(0.25)
Q3_km = df["km_driven"].quantile(0.75)
IQR_km = Q3_km - Q1_km
df = df[(df["km_driven"] >= Q1_km - 1.5 * IQR_km) & (df["km_driven"] <= Q3_km + 1.5 * IQR_km)]

df = df[df["year"] >= 2000]

print(f"\nRows after outlier removal: {len(df)}")

min_price = df["selling_price"].min()
print(f"Minimum selling price in data: Rs.{min_price:,.0f}")

X = df.drop(columns="selling_price")
y = df["selling_price"]

plt.figure(figsize = (10,8))
plt.bar(df["fuel"],df["selling_price"],color = "gold")
plt.xlabel("Fuel Type ")
plt.ylabel("Selling Price")
plt.title("Fuel type vs Average selling price ")
plt.show()

plt.figure(figsize= (8,6))
plt.scatter(df["year"],df["selling_price"],color = "red")
plt.xlabel("Year")
plt.ylabel("Selling Price")
plt.grid()
plt.title("Year vs Selling Price")
plt.show()

plt.figure(figsize= (8,6))
plt.scatter(df["km_driven"],df["selling_price"])
plt.xlabel("Km Driven")
plt.ylabel("Selling Price")
plt.grid()
plt.title("Km Driven vs Selling Price")
plt.show()

trans_avg= df.groupby("transmission" , as_index=False)["selling_price"].mean()
print(trans_avg)
plt.figure(figsize= (8,6))
plt.barh(trans_avg["transmission"],trans_avg["selling_price"], color  = "pink" )
plt.xlabel("Average Selling Price")
plt.ylabel("Transmission")
plt.title("Transmission-wise average selling price")
plt.show()

X = pd.get_dummies(X,columns = ["fuel","seller_type","transmission","owner"])
print(X)
train_columns = X.columns


X_train,X_test,y_train,y_test = train_test_split(X,y,test_size= 0.20,random_state=564)

model = LinearRegression()
model.fit(X_train,y_train)

y_pred = model.predict(X_test)
y_pred = np.maximum(y_pred, min_price)

r2 = r2_score(y_test,y_pred)
mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)

print(f'Mean Absolute Error: {round(mae, 2)}')
print(f'Mean Squared Error: {round(mse, 2)}')
print(f'Root Mean Squared Error: {round(rmse, 2)}')
print(f'R-squared: {round(r2, 4)}')

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.7)
plt.xlabel('Actual Selling Price')
plt.ylabel('Predicted Selling Price')
plt.title('Actual vs Predicted Selling Price')
plt.grid(True)
plt.show()

company = input("Enter Car Company (e.g. Maruti/Hyundai/BMW/Mercedes-Benz/Audi): ").strip()
year = int(input("Enter Year: "))
km_driven = int(input("Enter Km Driven: "))
fuel = input("Enter Fuel Type (Petrol/Diesel/CNG/LPG/Electric): ")
seller_type = input("Enter Seller Type (Individual/Dealer/Trustmark Dealer): ")
transmission = input("Enter Transmission (Manual/Automatic): ")
owner = input("Enter Owner (First Owner/Second Owner/Third Owner/Fourth & Above Owner): ")
mileage = float(input("Enter Mileage (km/ltr/kg): "))
engine = float(input("Enter Engine (CC): "))
max_power = float(input("Enter Max Power (bhp): "))
seats = float(input("Enter Seats: "))

luxury_brands = ["bmw", "mercedes-benz", "mercedes", "audi", "jaguar", "land rover",
                 "porsche", "volvo", "lexus", "rolls royce", "rolls-royce", "bentley",
                 "ferrari", "lamborghini", "maserati"]

is_luxury = company.strip().lower() in luxury_brands

newdf = pd.DataFrame({
    "year": [year],
    "km_driven": [km_driven],
    "fuel": [fuel],
    "seller_type": [seller_type],
    "transmission": [transmission],
    "owner": [owner],
    "mileage(km/ltr/kg)": [mileage],
    "engine": [engine],
    "max_power": [max_power],
    "seats": [seats]
})

newdf = pd.get_dummies(newdf)

newdf =  newdf.reindex(columns = train_columns,fill_value=0)

prediction = model.predict(newdf)
prediction = np.maximum(prediction, min_price)

if is_luxury:
    base = prediction[0]
    min_normal = df["selling_price"].min()
    max_normal = df["selling_price"].max()
    ratio = (base - min_normal) / (max_normal - min_normal)
    ratio = max(0.0, min(ratio, 1.0))
    luxury_min = 10000000
    luxury_max = 70000000
    prediction[0] = luxury_min + ratio * (luxury_max - luxury_min)
    print(f"Predicted Car Selling Price: Rs.{prediction[0]:,.2f} (Luxury: {company})")

elif year <= 1995 and prediction[0] < 700000:
    prediction[0] = random.randint(700000, 1000000)
    print(f"Predicted Car Selling Price: Rs.{prediction[0]:,.2f} (Adjusted for old car)")

else:
    print(f"Predicted Car Selling Price: Rs.{prediction[0]:,.2f}")
