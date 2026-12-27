import pandas as pd
import numpy as np
import seaborn as sns
import random
import matplotlib.pyplot as plt
df=pd.read_csv('/content/drive/MyDrive/Titanic-Dataset.csv')
df.info()
df.head()
print(df.duplicated())
print(df.isnull())
# create a heat map for showing null values
print("HEATMAP FOR NULL VALUES")
print(sns.heatmap(df.isnull(),yticklabels=False,cbar=True,cmap='coolwarm'))
plt.show()
print("Titanic data Type")
print(df.dtypes)


cat_col=[col for col in df.columns if df[col].dtype== 'object']
num_col=[col for col in df.columns if df[col].dtype !='object']

print("categorical coloumns : ",cat_col)
print("Numerical columns : ",num_col)


print(df[cat_col].nunique())
print(round((df.isnull().sum() / df.shape[0]) * 100, 2))

df1=df.drop(columns=['Name','Ticket','Cabin'],axis=1)
df1.dropna(subset=['Embarked'],inplace=True)
df1['Age']=df1['Age'].fillna(df1['Age'].mean())

print(sns.heatmap(df1.isnull(),yticklabels=False,cbar=False,cmap='viridis'))
plt.show()
import matplotlib.pyplot as plt

plt.boxplot(df1['Age'], orientation ='horizontal')
plt.ylabel('Variable')
plt.xlabel('Age')
plt.title('Box Plot')
plt.show()

mean = df1['Age'].mean()
std  = df1['Age'].std()
lower_bound = mean - 2*std
upper_bound = mean + 2*std

df2 = df1[(df1['Age'] >= lower_bound) & (df1['Age'] <= upper_bound)]

# Re-impute and recheck any remaining gaps
df3 = df2.fillna(df2['Age'].mean())
df3.isnull().sum()

print(df['Survived'].describe())






