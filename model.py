import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from sklearn.linear_model import LogisticRegression, SGDRegressor
from sklearn.pipeline import make_pipeline
# import pickle
# import glob
# import ast  # Convert string representation of dicts back to actual dicts
# from datetime import datetime
from tqdm import tqdm
import os
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
# from datetime import datetime
# Machine Learning & Preprocessing
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, roc_curve, auc,
    confusion_matrix, mean_squared_error, mean_absolute_error
)
from lightgbm import LGBMRegressor
from sklearn.ensemble import  RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.neighbors import KNeighborsRegressor

# Deep Learning (TensorFlow / Keras)
import tensorflow as tf
from tensorflow.keras.layers import Dense, Input, LeakyReLU
from tensorflow.keras.models import Model
# Pandas display settings
warnings.filterwarnings("ignore")
pd.set_option('display.max_rows', None)
def train(selected_Building):
    os.makedirs('./static', exist_ok=True)
    output_folder = './static/'+selected_Building
    # Define the directory containing the dataset
    print(output_folder)
    os.makedirs(output_folder, exist_ok=True)
    directory_path = "./daily_dataset/"
    # Find all files starting with "block_" and ending with ".csv"
    file = directory_path + selected_Building + '.csv'

    # Read and concatenate all CSV files
    df_daily = pd.read_csv(file)
    df_daily['day'] = pd.to_datetime(df_daily['day'])
    # Print basic details
    print(f"Total unique Bussiness Units in {selected_Building} are: {len(set(df_daily['LCLid']))}")
    print(df_daily.shape)
    df_daily.head()
    # Here Target variable is energy_sum
    df = df_daily[['LCLid','day','energy_sum']]
    # remove the rows with #NA enery_sum
    df = df.dropna()
    df_ml = df.copy()
    # Find the maximum date in df_ml
    max_day = df_ml['day'].max()
    # Find clinics that have data till max_day
    shops_with_full_data = df_ml.groupby('LCLid')['day'].max()
    shops_with_full_data = shops_with_full_data[shops_with_full_data == max_day].index
    # Keep only clinics that have data up to max_day
    df_ml_filtered = df_ml[df_ml['LCLid'].isin(shops_with_full_data)]
    df_ml_filtered = df_ml_filtered[df_ml_filtered['day']!=df_ml_filtered['day'].max()]
    # Display results
    print(f"Max day in {selected_Building}: {max_day}")

    # Find min & max date for each LCLid
    summary = df_ml_filtered.groupby('LCLid')['day'].agg(['min', 'max']).reset_index()
    summary.rename(columns={'min': 'min_day', 'max': 'max_day'}, inplace=True)
    missing_counts = []
    for lclid in df_ml_filtered['LCLid'].unique():
        lclid_data = df_ml_filtered[df_ml_filtered['LCLid'] == lclid]
        # Generate full date range for this LCLid
        full_dates = pd.date_range(start=lclid_data['day'].min(),
                            end=df_ml_filtered['day'].max())
        # Find missing dates
        missing_dates = set(full_dates) - set(lclid_data['day'])
        # Store count of missing values
        missing_counts.append({'LCLid': lclid, 'missing_values': len(missing_dates)})

    # Convert missing values to DataFrame
    missing_df = pd.DataFrame(missing_counts)
    # Merge with summary
    summary = summary.merge(missing_df, on='LCLid')
    # # Normalize energy_sum
    scaler = MinMaxScaler()
    df_ml_filtered1 = df_ml_filtered.copy()
    df_ml_filtered1['energy_sum'] = scaler.fit_transform(df_ml_filtered1[['energy_sum']])
    # Encode LCLid as categorical variables
    df_ml_filtered1['LCLid'] = df_ml_filtered1['LCLid'].astype('category')
    df_ml_filtered1['LCLid_encoded'] = df_ml_filtered1['LCLid'].cat.codes

    # Define generator model
    def build_generator(latent_dim, num_lclids):
        input_latent = Input(shape=(latent_dim,))
        input_label = Input(shape=(num_lclids,))  # One-hot encoded LCLid

        x = tf.keras.layers.Concatenate()([input_latent, input_label])
        x = Dense(64, activation='relu')(x)
        x = Dense(128, activation='relu')(x)
        x = Dense(1, activation='linear')(x)  # Output normalized energy_sum

        return Model([input_latent, input_label], x)

    # Define discriminator model
    def build_discriminator(num_lclids):
        input_energy = Input(shape=(1,))
        input_label = Input(shape=(num_lclids,))

        x = tf.keras.layers.Concatenate()([input_energy, input_label])
        x = Dense(64, activation=LeakyReLU(alpha=0.2))(x)
        x = Dense(128, activation=LeakyReLU(alpha=0.2))(x)
        x = Dense(1, activation='linear')(x)  # Binary classification (real/fake)
        return Model([input_energy, input_label], x)

    # Parameters
    latent_dim = 10
    num_lclids = df_ml_filtered1['LCLid_encoded'].nunique()

    # Build models
    generator = build_generator(latent_dim, num_lclids)
    discriminator = build_discriminator(num_lclids)

    # Compile models
    discriminator.compile(loss='binary_crossentropy', optimizer=tf.keras.optimizers.Adam(0.0002, 0.5))
    generator.compile(loss='binary_crossentropy', optimizer=tf.keras.optimizers.Adam(0.0002, 0.5))

    # Train cGAN
    epochs = 100
    batch_size = 64
    half_batch = batch_size // 2

    real_labels = np.ones((batch_size, 1))
    fake_labels = np.zeros((batch_size, 1))

    for epoch in tqdm(range(epochs)):
        # Train Discriminator
        idx = np.random.randint(0, df_ml_filtered1.shape[0], batch_size)
        real_energy = df_ml_filtered1.iloc[idx]['energy_sum'].values.reshape(-1, 1)
        real_labels_encoded = tf.keras.utils.to_categorical(df_ml_filtered1.iloc[idx]['LCLid_encoded'], num_classes=num_lclids)

        latent_space = np.random.normal(0, 1, (batch_size, latent_dim))
        fake_energy = generator.predict([latent_space, real_labels_encoded])

        d_loss_real = discriminator.train_on_batch([real_energy, real_labels_encoded], real_labels[:batch_size])
        d_loss_fake = discriminator.train_on_batch([fake_energy, real_labels_encoded], fake_labels[:batch_size])
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

        # Train Generator
        latent_space = np.random.normal(0, 1, (batch_size, latent_dim))
        lclids_encoded = tf.keras.utils.to_categorical(df_ml_filtered1.sample(batch_size)['LCLid_encoded'], num_classes=num_lclids)
        g_loss = discriminator.train_on_batch([generator.predict([latent_space, lclids_encoded]), lclids_encoded], real_labels)
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: D Loss = {d_loss}, G Loss = {g_loss}")

    # Generate synthetic data for missing dates
    missing_data = []
    for lclid, min_day, max_day, missing_count in summary.itertuples(index=False):
        if missing_count > 0:
            # Generate missing dates
            full_dates = pd.date_range(start=min_day, end=max_day)
            existing_dates = set(df_ml_filtered1[df_ml_filtered1['LCLid'] == lclid]['day'])
            missing_dates = [d for d in full_dates if d not in existing_dates]

            # Generate synthetic energy_sum
            lclid_encoded = df_ml_filtered1[df_ml_filtered1['LCLid'] == lclid]['LCLid_encoded'].iloc[0]
            lclid_one_hot = np.zeros((len(missing_dates), num_lclids))
            lclid_one_hot[:, lclid_encoded] = 1

            latent_space = np.random.normal(0, 1, (len(missing_dates), latent_dim))
            generated_energy = generator.predict([latent_space, lclid_one_hot])
            generated_energy = scaler.inverse_transform(generated_energy)  # Convert back to original scale

            # Store results
            for date, energy in zip(missing_dates, generated_energy.flatten()):
                missing_data.append({'LCLid': lclid, 'day': date, 'energy_sum': energy})

    # Convert to DataFrame
    df_generated = pd.DataFrame(missing_data)
    # # Merge generated data with original data
    df_final = pd.concat([df_ml_filtered, df_generated[['LCLid','day','energy_sum']][0:0]], ignore_index=True)
    df_final = df_final.sort_values(['LCLid','day'])

    # Aggregate data by day
    df_final_grouped = df_final.groupby('day').agg(
        energy=('energy_sum', 'sum'),
        openFlats=('LCLid', 'nunique')
    ).reset_index()
    df_final_grouped.columns = ['date','energy','openUnits']
    df_final_grouped.sort_values('date',inplace=True)

    # Create features using date column
    df_final_grouped['weeknumber'] = df_final_grouped['date'].dt.isocalendar().week
    df_final_grouped['weekday'] = df_final_grouped['date'].dt.weekday
    df_final_grouped['month'] = df_final_grouped['date'].dt.month
    df_final_grouped.sort_values('date',inplace=True)
    df_final_grouped.reset_index(drop=True,inplace=True)

    X = df_final_grouped[['weeknumber', 'weekday', 'month', 'openUnits']]
    y = df_final_grouped['energy']

    # Split data into train and test (last week as test set)
    test_start_date = df_final_grouped['date'].max() - pd.DateOffset(days=13)
    X_train, X_test = X[df_final_grouped['date'] < test_start_date], X[df_final_grouped['date'] >= test_start_date]
    y_train, y_test = y[df_final_grouped['date'] < test_start_date], y[df_final_grouped['date'] >= test_start_date]
    X_train.shape, X_test.shape, df_final_grouped.shape

    # Train models
    models = {
        'RF': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGB': XGBRegressor(objective='reg:squarederror', random_state=42),
        'KNN': KNeighborsRegressor()
    }

    predictions_test = {}
    metrics = []
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        # Predictions
        y_test_pred = model.predict(X_test)
        # Store predictions
        predictions_test[name] = y_test_pred
        # Compute RMSE and R²
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_mae = mean_absolute_error(y_test, y_test_pred)
        # Append to metrics table
        metrics.append([name, test_rmse, test_mae])

    # Ensemble Model: Average of all models
    ensemble_test_pred = np.mean(np.column_stack(list(predictions_test.values())), axis=1)

    # Compute RMSE and R² for ensemble
    ensemble_test_rmse = np.sqrt(mean_squared_error(y_test, ensemble_test_pred))
    ensemble_test_mae = mean_absolute_error(y_test, ensemble_test_pred)

    # Add Ensemble results to metrics table
    metrics.append(["Ensemble", ensemble_test_rmse, ensemble_test_mae])

    # Convert results into DataFrame for pretty printing
    metrics_df = pd.DataFrame(metrics, columns=["Model", "Test RMSE", "Test MAE"]).round(2)

    # Create a figure and axis
    fig, ax = plt.subplots(figsize=(6, 3))  # Adjust size as needed
    ax.axis('tight')
    ax.axis('off')
    plot_filename = 'model_metrics_table.png'
    plot_path = os.path.join(output_folder, plot_filename)
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    plt.close()

# Set the style
    sns.set(style="whitegrid")

    # Create bar plot
    plt.figure(figsize=(8, 5))
    bar_plot = sns.barplot(data=metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Value'),
                        x='Model', y='Value', hue='Metric', palette='Set2')

    # Add value labels on bars
    for container in bar_plot.containers:
        bar_plot.bar_label(container, fmt='%.2f', label_type='edge', padding=2)

    # Customize plot
    plt.title('Model Performance Metrics')
    plt.ylabel('Error')
    plt.xlabel('Model')
    plt.legend(title='Metric')
    plt.tight_layout()

    # Save the figure
    plot_filename = 'model_metrics_barplot.png'
    plot_path = os.path.join(output_folder, plot_filename)
    plt.savefig(plot_path, dpi=300)
    plt.close()


    # Define the plot filename and path
    plot_filename = 'energy_consumption_over_time.png'
    plot_path = os.path.join(output_folder, plot_filename)
    kk = df_final.groupby('day').agg({'energy_sum':'sum'}).reset_index()
    # Plot and save the figure
    plt.figure(figsize=(12, 6))
    sns.lineplot(x=kk['day'], y=kk['energy_sum'], marker='o', linestyle='-')

    # Labels and title
    plt.xlabel("Date")
    plt.ylabel("Energy Consumption (kWh)")
    plt.title("Energy Consumption Over Time")
    plt.xticks(rotation=45)
    plt.grid(True)
    # Save the plot
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()

    valid = df_final_grouped[df_final_grouped['date'] >= test_start_date][['date','energy']].reset_index(drop=True)
    valid['ensemble_pred'] = ensemble_test_pred
    # Define filename and path for this plot
    plot_filename = 'actual_vs_predicted_energy.png'
    plot_path = os.path.join(output_folder, plot_filename)
    # Plot and save the figure
    plt.figure(figsize=(12, 6))
    plt.plot(valid["date"], valid["energy"], label="Energy", marker='o', linestyle='-')
    plt.plot(valid["date"], valid["ensemble_pred"], label="Predicted", marker='s', linestyle='--')
    # Labels and title
    plt.xlabel("Date")
    plt.ylabel("Energy Consumption (kWh)")
    plt.title("Actual vs. Predicted Energy Consumption Over Time")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True)
    # Save to file instead of showing
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()

    X = df_final_grouped[['weeknumber', 'weekday', 'month', 'openUnits']]
    y = df_final_grouped['energy']

    # Get the max date from the dataset
    max_date = df_final_grouped['date'].max()

    # Create a DataFrame for the next 14 days
    future_dates = pd.date_range(start=max_date + pd.Timedelta(days=1), periods=14, freq='D')
    X_val = pd.DataFrame({'date': future_dates})

    # Extract date-based features
    X_val['weeknumber'] = X_val['date'].dt.isocalendar().week
    X_val['weekday'] = X_val['date'].dt.weekday
    X_val['month'] = X_val['date'].dt.month
    # Get max openUnits from the last 7 days in the dataset
    last_week_max_openUnits = df_final_grouped[df_final_grouped['date'] >= max_date - pd.Timedelta(days=7)]['openUnits'].max()

    # Assign openUnits to all future rows
    X_val['openUnits'] = last_week_max_openUnits
    # Drop the 'date' column if it's not needed
    X_val.drop(columns=['date'], inplace=True)
    # Train models

    models = {
    'RF': RandomForestRegressor(n_estimators=100, random_state=42),
    'XGB': XGBRegressor(objective='reg:squarederror', random_state=42),
    'KNN': KNeighborsRegressor(),
    'LGBM': LGBMRegressor(random_state=42),
    'SGDR':make_pipeline(StandardScaler(), SGDRegressor(max_iter=1000, tol=1e-3, random_state=42))
    }

    predictions_val = {}
    metrics = []
    for name, model in models.items():
        # Train model
        model.fit(X, y)
        # Predictions
        y_val_pred = model.predict(X_val)
        # Store predictions
        predictions_val[name] = y_val_pred
    # Ensemble Model: Average of all models
    ensemble_val_pred = np.mean(np.column_stack(list(predictions_val.values())), axis=1)
    # Get the cutoff date (last 12 months)
    cutoff_date = max_date - pd.DateOffset(months=12)
    # Filter last 12 months of actual data
    df_last_year = df_final_grouped[df_final_grouped['date'] >= cutoff_date]

    # Save each individual model
    for name, model in models.items():
        model_path = os.path.join(output_folder, f"{name}_model.pkl")
        joblib.dump(model, model_path)
    print("Models saved successfully.")

    # Define the filename and full path
    plot_filename = 'energy_forecast.png'
    plot_path = os.path.join(output_folder, plot_filename)
    # Plot and save the figure
    plt.figure(figsize=(12, 6))
    plt.plot(df_last_year['date'], df_last_year['energy'], marker='o', linestyle='-', color='blue', label='Actual Energy Consumption')
    plt.plot(future_dates, ensemble_val_pred, marker='s', linestyle='--', color='orange', label='Ensemble Prediction')
    plt.xlabel('Date')
    plt.ylabel('Energy Consumption')
    plt.title('Energy Consumption: Last 1 Year & Next 14 Days Forecast')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True)
    # Save plot to file
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()  # Close the plot so it doesn't display


def forcast(selected_Building,start_date,n_days):
    start_date = pd.to_datetime(start_date)
    n_days = int(n_days)
    # === Step 2: Generate Future Dates ===
    future_dates = pd.date_range(start=start_date, periods=n_days, freq='D')
    # === Step 3: Create Features ===
    open_units_value = 49  # You can change or input this if it's dynamic

    X_future = pd.DataFrame({
        'weeknumber': future_dates.isocalendar().week,
        'weekday': future_dates.weekday,
        'month': future_dates.month,
        'openUnits': open_units_value
    })

    # === Step 4: Load Models ===
    model_dir = "./static/"+selected_Building
    model_names = ['RF', 'XGB', 'KNN']
    loaded_models = {name: joblib.load(f"{model_dir}/{name}_model.pkl") for name in model_names}
    # === Step 5: Predict Using All Models ===
    predictions = {}
    for name, model in loaded_models.items():
        predictions[name] = model.predict(X_future)

    # === Step 6: Ensemble Average ===
    ensemble_prediction = np.mean(np.column_stack(list(predictions.values())), axis=1)

    # === Step 7: Create Forecast DataFrame ===
    forecast_df = pd.DataFrame({
        'date': future_dates,
        'predicted_energy': ensemble_prediction.round(2)
    })

    print("\n--- Forecasted Energy Consumption ---")
    print(forecast_df)
    return forecast_df

# selected_Building = 'Commercial Building 4'
# train(selected_Building)

# forecast_df = forcast(selected_Building,'2011-12-17',"5")