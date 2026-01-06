from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import time
import pandas as pd
import numpy as np
import pickle
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import datetime

app = FastAPI()

# Allow CORS for all origins (so Grafana can access from browser)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/prediksi")
def get_prediksi():
    try:
        csv_path = os.path.join(os.getcwd(), "hasil_prediksi_grafana.csv")
        if not os.path.exists(csv_path):
            return JSONResponse({
                "status": "error",
                "message": "File hasil prediksi belum tersedia. Jalankan prediksi terlebih dahulu."
            }, status_code=404)
        df = pd.read_csv(csv_path)
        df['tanggal'] = df['tanggal'].astype(str)
        # Ganti inf, -inf, dan NaN ke None
        df = df.replace([float('inf'), float('-inf')], pd.NA)
        df = df.where(pd.notnull(df), None)
        # Bangun list of dict Python murni agar JSON encoder tidak error
        result = []
        for _, row in df.iterrows():
            row_dict = {}
            for col in df.columns:
                val = row[col]
                if val is None or (isinstance(val, float) and (pd.isna(val) or val == float('inf') or val == float('-inf'))):
                    row_dict[col] = None
                else:
                    if isinstance(val, (np.floating, float, int, np.integer)):
                        row_dict[col] = float(val)
                    else:
                        row_dict[col] = val
            result.append(row_dict)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


@app.post("/run-prediksi/")
async def run_prediksi(file: UploadFile = File(...), n_forecast: int = Form(12)):
    """
    Jalankan pipeline prediksi/forecast sesuai prediction2.py (LSTM 32, scaling train-only,
    window_size=60, forecast bulanan n_forecast), lalu simpan hasil ke CSV untuk Grafana.
    Mengembalikan metrik evaluasi sederhana.
    """
    # Konstanta path model/scaler sesuai prediction2.py
    MODEL_DIR = "./models"
    MODEL_PATH = os.path.join(MODEL_DIR, "kas_akhir_lstm.keras")
    SCALER_X_PATH = os.path.join(MODEL_DIR, "scaler_X.pkl")
    SCALER_Y_PATH = os.path.join(MODEL_DIR, "scaler_Y.pkl")

    temp_path = f"temp_{int(time.time())}_{file.filename}"
    with open(temp_path, "wb") as f:
        f.write(await file.read())
    try:
        # 1) Load data dan preprocessing seperti prediction2.py
        data = pd.read_csv(temp_path, sep=';')
        data = data.dropna(axis=1, how='all')
        data = data.dropna(axis=0, how='any')
        data['tanggal'] = pd.to_datetime(data['tanggal'], format='%d/%m/%Y', errors='coerce')
        data['kas_akhir_lag1'] = data['kas_akhir'].shift(1)
        data['kas_akhir_roll7'] = data['kas_akhir'].rolling(window=7).mean()
        data = data.dropna(axis=0, how='any')

        target_col = 'kas_akhir'
        exclude_cols = ['tanggal', target_col]
        features = [col for col in data.select_dtypes(include=[np.number]).columns if col not in exclude_cols]

        X_all = data[features].values
        y_all = data[[target_col]].values
        training_data_len = int(np.ceil(len(X_all) * 0.95))

        # 2) Scaling: fit hanya pada train
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        scaled_X_train = scaler_X.fit_transform(X_all[:training_data_len])
        scaled_y_train = scaler_y.fit_transform(y_all[:training_data_len])
        scaled_X_full = np.vstack([scaled_X_train, scaler_X.transform(X_all[training_data_len:])])

        # 3) Windowing
        window_size = 60
        X_train, y_train = [], []
        for i in range(window_size, training_data_len):
            X_train.append(scaled_X_train[i - window_size:i, :])
            y_train.append(scaled_y_train[i, 0])
        X_train, y_train = np.array(X_train), np.array(y_train)
        if len(X_train) == 0:
            raise ValueError("Data terlalu sedikit untuk membentuk jendela training.")

        # 4) Model LSTM 32 + caching seperti prediction2.py
        os.makedirs(MODEL_DIR, exist_ok=True)
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_X_PATH) and os.path.exists(SCALER_Y_PATH):
            model = keras.models.load_model(MODEL_PATH)
            with open(SCALER_X_PATH, 'rb') as f: scaler_X = pickle.load(f)
            with open(SCALER_Y_PATH, 'rb') as f: scaler_y = pickle.load(f)
        else:
            model = keras.models.Sequential([
                keras.layers.LSTM(32, return_sequences=False, input_shape=(X_train.shape[1], X_train.shape[2])),
                keras.layers.Dense(1)
            ])
            model.compile(optimizer="adam", loss="mae", metrics=[keras.metrics.RootMeanSquaredError()])
            early_stop = keras.callbacks.EarlyStopping(monitor='loss', patience=3, restore_best_weights=True)
            model.fit(X_train, y_train, epochs=15, batch_size=64, callbacks=[early_stop], validation_split=0.1, verbose=0)
            model.save(MODEL_PATH)
            with open(SCALER_X_PATH, 'wb') as f: pickle.dump(scaler_X, f)
            with open(SCALER_Y_PATH, 'wb') as f: pickle.dump(scaler_y, f)

        # 5) Prediksi test untuk evaluasi sederhana
        test_X_full = scaled_X_full[training_data_len - window_size:]
        X_test = []
        for i in range(window_size, len(test_X_full)):
            X_test.append(test_X_full[i - window_size:i, :])
        X_test = np.array(X_test)
        pred_scaled = model.predict(X_test, verbose=0)
        predictions = scaler_y.inverse_transform(pred_scaled).flatten()

        # Selaraskan panjang test
        test_df = data[training_data_len:].copy()
        test_df = test_df.iloc[:len(predictions)].copy()
        y_true = test_df['kas_akhir'].values
        y_pred = predictions
        # Metrik
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = float(np.sqrt(mse))
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
        r2 = r2_score(y_true, y_pred)
        accuracy = 100 - mape
        metrics = {
            "MAE": float(mae),
            "MSE": float(mse),
            "RMSE": rmse,
            "MAPE": mape,
            "Accuracy": float(accuracy),
            "R2": float(r2)
        }

        # 6) Forecast bulanan n_forecast (original prediction2.py)
        last_window = data[features].values[-window_size:]
        future_dates, future_preds = [], []
        last_date = data['tanggal'].iloc[-1]
        month_starts = pd.date_range(start=last_date + pd.offsets.MonthBegin(1), periods=n_forecast, freq='MS')
        for next_date in month_starts:
            scaled_window = scaler_X.transform(last_window)
            X_in = np.expand_dims(scaled_window, axis=0)
            p_scaled = model.predict(X_in, verbose=0)
            p = float(scaler_y.inverse_transform(p_scaled)[0, 0])
            # Update window (lag & rolling jika ada)
            new_row = last_window[-1].copy()
            if 'kas_akhir_lag1' in features:
                target_idx = features.index('kas_akhir_lag1')
                new_row[target_idx] = p
                if 'kas_akhir_roll7' in features:
                    roll_idx = features.index('kas_akhir_roll7')
                    last_7 = np.append(last_window[:, target_idx], p)[-7:]
                    new_row[roll_idx] = np.mean(last_7)
            last_window = np.vstack([last_window[1:], new_row])
            future_dates.append(next_date)
            future_preds.append(p)

        # 7) Tulis CSV untuk Grafana (format sama dengan main.py)
        df_hist = data[['tanggal', 'kas_akhir']].copy()
        df_hist['data_kas_terkini'] = df_hist['kas_akhir']
        df_hist['data_kas_prediksi'] = np.nan
        df_forecast = pd.DataFrame({
            'tanggal': future_dates,
            'kas_akhir': [np.nan]*len(future_dates),
            'data_kas_terkini': [np.nan]*len(future_dates),
            'data_kas_prediksi': future_preds
        })
        df_all = pd.concat([df_hist, df_forecast], ignore_index=True)
        df_all['tanggal'] = pd.to_datetime(df_all['tanggal']).dt.strftime('%Y-%m-%dT%H:%M:%SZ')
        output_cols = ['tanggal', 'data_kas_terkini', 'data_kas_prediksi']
        df_all = df_all[output_cols]
        out_path = os.path.join(os.getcwd(), 'hasil_prediksi_grafana.csv')
        df_all.to_csv(out_path, index=False)

        return JSONResponse({
            "status": "success",
            "metrics": metrics,
            "rows": len(df_all),
            "forecast_months": n_forecast
        })
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    # Jalankan server langsung dengan: python code/api_prediksi.py
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)