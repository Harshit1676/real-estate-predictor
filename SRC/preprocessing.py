import pandas as pd

def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

def mean_impute(df, column):
    df[column].fillna(df[column].mean(), inplace=True)
    return df

def median_impute(df, column):
    df[column].fillna(df[column].median(), inplace=True)
    return df

def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[column] >= lower) & (df[column] <= upper)]
    return df

def standardize(df, columns):
    for col in columns:
        df[col] = (df[col] - df[col].mean()) / df[col].std()
    return df
