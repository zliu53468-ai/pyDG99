from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
from datetime import datetime, timedelta
import random
import os
import joblib # 用於儲存和載入模型
from sklearn.linear_model import LogisticRegression # 使用邏輯迴歸作為範例模型
from sklearn.preprocessing import LabelEncoder # 用於處理類別標籤

app = Flask(__name__)
CORS(app)

# 用於儲存訓練好的 ML 模型和其標籤編碼器的全域變數
ml_model = None
ml_label_encoder = None
MODEL_FILE = 'baccarat_ml_model.joblib' # 模型將儲存/載入到這個檔案
LOOK_BACK = 4 # 用於 ML 模型預測的歷史結果數量（主要序列特徵數量）

# --- ML 資料準備的輔助函數 ---
def encode_result_for_ml(result):
    """將 B, P, T 編碼為用於 ML 特徵的 One-Hot 格式。"""
    if result == 'B': return [1, 0, 0]
    if result == 'P': return [0, 1, 0]
    if result == 'T': return [0, 0, 1]
    return [0, 0, 0] # 未知輸入的備用值

def detect_alternating_pattern(history_slice):
    """偵測歷史切片中的交替模式，返回一個介於 0 到 1 的值。"""
    if len(history_slice) < 4:
        return 0.5 # 歷史不足時返回中性值
    alternations = 0
    # 檢查最近 8 筆中的交替（不含和局，只看莊閒）
    relevant_history = [r for r in history_slice[-8:] if r in ['B', 'P']]
    if len(relevant_history) < 2:
        return 0.5 # 如果相關歷史太短，無法判斷
    
    for i in range(len(relevant_history) - 1):
        if relevant_history[i] != relevant_history[i+1]:
            alternations += 1
    return alternations / (len(relevant_history) - 1) if len(relevant_history) > 1 else 0.5

def detect_streak_pattern(history_slice):
    """偵測歷史切片中的連勝模式，返回一個介於 0 到 1 的值。"""
    if len(history_slice) < 3:
        return 0.5 # 歷史不足時返回中性值
    current_streak = 1
    current_side = history_slice[-1]
    if current_side not in ['B', 'P']: # 和局不計入連勝
        return 0.5
        
    for i in range(2, min(6, len(history_slice) + 1)): # 看最近 5 筆
        if history_slice[-i] == current_side:
            current_streak += 1
        else:
            break
    return min(1.0, current_streak / 5.0) # 正規化到 0-1 範圍內，最大連勝為 5

def prepare_training_data(history_data, look_back=LOOK_BACK):
    """
    從歷史數據中準備用於 ML 訓練的特徵 (X) 和標籤 (y)。
    X 將是之前結果的扁平化 One-Hot 編碼序列，並加入額外的規律特徵。
    y 將是數字標籤（基於 LabelEncoder 的 B->0, P->1, T->2 等）。
    """
    X = []
    y = []
    
    # 初始化 LabelEncoder 以處理目標標籤。這對於一致性至關重要。
    # 必須以一致的順序（B, P, T）擬合編碼器，以確保預測時的標籤對應正確。
    local_label_encoder = LabelEncoder()
    local_label_encoder.fit(['B', 'P', 'T']) # 確保一致的映射

    # 訓練需要至少 LOOK_BACK + 1 個樣本才能建立一個特徵-標籤對
    if len(history_data) <= look_back:
        return np.array([]), np.array([]), local_label_encoder

    for i in range(len(history_data) - look_back):
        # 提取 LOOK_BACK 數量的連續結果作為主要特徵序列
        features_sequence = history_data[i : i + look_back]
        encoded_features = []
        for res in features_sequence:
            encoded_features.extend(encode_result_for_ml(res))
        
        # 提取額外的全局規律特徵
        # 這些特徵基於當前時間點之前的完整歷史，用於預測下一個結果
        current_context_for_features = history_data[:i + look_back]
        
        alternating_feat = detect_alternating_pattern(current_context_for_features)
        streak_feat = detect_streak_pattern(current_context_for_features)

        encoded_features.append(alternating_feat)
        encoded_features.append(streak_feat)

        X.append(encoded_features)
        
        # 使用擬合過的 LabelEncoder 編碼下一個結果（標籤）
        y.append(local_label_encoder.transform([history_data[i + look_back]])[0])
        
    return np.array(X), np.array(y), local_label_encoder

# --- ML 模型管理 ---
def train_and_save_model(history_data):
    """訓練新的 ML 模型（使用邏輯迴歸）並將其儲存。"""
    global ml_model, ml_label_encoder
    
    # 需要至少 LOOK_BACK + 1 個樣本才能建立一個特徵-標籤對
    if len(history_data) < LOOK_BACK + 1:
        print(f"訓練歷史數據不足。最低要求: {LOOK_BACK + 1} 筆紀錄。")
        return False, f"訓練數據不足 ({len(history_data)} 筆紀錄)。最低要求: {LOOK_BACK + 1}。"

    X_train, y_train, current_label_encoder = prepare_training_data(history_data, LOOK_BACK)
    
    # 檢查是否有足夠的樣本和不同的類別進行訓練
    if len(X_train) == 0 or len(np.unique(y_train)) < 2:
        print("訓練數據不足或不同類別太少，無法有效訓練。")
        return False, "訓練數據不足或不同類別太少，無法有效訓練。"

    # 使用邏輯迴歸作為簡單的分類起點
    # 設定 solver='liblinear' 和 max_iter 以提高小型數據集的穩定性
    model = LogisticRegression(max_iter=1000, solver='liblinear', random_state=42)
    
    try:
        model.fit(X_train, y_train)
    except Exception as e:
        print(f"模型擬合過程中發生錯誤: {e}")
        return False, f"模型擬合過程中發生錯誤: {e}"
    
    # 儲存模型和標籤編碼器
    try:
        joblib.dump({'model': model, 'label_encoder': current_label_encoder}, MODEL_FILE)
        ml_model = model # 更新全域模型
        ml_label_encoder = current_label_encoder # 更新全域標籤編碼器
        print(f"模型已訓練並儲存到 {MODEL_FILE}")
        return True, "模型已成功訓練。"
    except Exception as e:
        print(f"儲存模型時發生錯誤: {e}")
        return False, f"儲存模型時發生錯誤: {e}"

def load_ml_model():
    """載入 ML 模型和其標籤編碼器。
    如果找不到或載入失敗，則嘗試使用虛擬數據進行初始訓練。
    """
    global ml_model, ml_label_encoder
    try:
        if os.path.exists(MODEL_FILE):
            data = joblib.load(MODEL_FILE)
            ml_model = data['model']
            ml_label_encoder = data['label_encoder']
            print(f"ML 模型和標籤編碼器已從 {MODEL_FILE} 載入")
            return True
    except Exception as e:
        print(f"載入 ML 模型時發生錯誤: {e}。嘗試執行初始訓練。")
    
    # 如果載入失敗或模型檔案不存在，嘗試使用虛擬數據進行初始訓練
    print("找不到 ML 模型或載入錯誤，正在執行初始訓練。")
    # 提供一些虛擬數據以進行初始訓練，以防模型檔案不存在。
    # 這確保應用程式即使在沒有預先訓練歷史的情況下也能啟動。
    # 確保此虛擬歷史數據足夠長 (LOOK_BACK + 1)
    dummy_history = ['B', 'P', 'B', 'T', 'P', 'B', 'P', 'T', 'B', 'P', 'B', 'T'] * 5
    success, msg = train_and_save_model(dummy_history)
    if success:
        print("初始 ML 模型已成功訓練。")
        return True
    else:
        print(f"初始 ML 模型訓練失敗: {msg}。模型將無法用於預測。")
        ml_model = None # 如果訓練失敗，確保模型為 None
        ml_label_encoder = None
        return False

# --- 現有輔助函數 (來自用戶的 app.py，用於「防鬼打牆」邏輯) ---
# 注意：這些函數現在也會被用作 ML 特徵的一部分。
def detect_stuck_pattern(history, min_history=8):
    if len(history) < min_history:
        return False, None
    recent = history[-min_history:]
    if all(x == 'B' for x in recent):
        return True, 'B'
    if all(x == 'P' for x in recent):
        return True, 'P'
    b_count = recent.count('B')
    p_count = recent.count('P')
    if b_count >= 6:
        return True, 'B'
    if p_count >= 6:
        return True, 'P'
    return False, None

def avoid_stuck_prediction(raw_prediction, history):
    if len(history) < 8:
        return raw_prediction
    is_stuck, stuck_side = detect_stuck_pattern(history)
    if not is_stuck:
        return raw_prediction
    prob_b = raw_prediction['probB']
    prob_p = raw_prediction['probP']
    prob_t = raw_prediction['probT']
    
    # 根據用戶的原始邏輯調整機率
    if stuck_side == 'B' and prob_b > 0.6:
        adjustment = random.uniform(0.1, 0.2)
        new_prob_b = max(0.4, prob_b - adjustment)
        new_prob_p = min(0.55, prob_p + adjustment * 0.8)
        new_prob_t = max(0.05, prob_t - adjustment * 0.2)
    elif stuck_side == 'P' and prob_p > 0.6:
        adjustment = random.uniform(0.1, 0.2)
        new_prob_b = min(0.55, prob_b + adjustment * 0.8)
        new_prob_p = max(0.4, prob_p - adjustment)
        new_prob_t = max(0.05, prob_t - adjustment * 0.2)
    else:
        return raw_prediction # 沒有特定的鬼打牆調整適用

    # 調整後重新正規化
    total = new_prob_b + new_prob_p + new_prob_t
    if total > 0:
        return {
            'probB': new_prob_b / total,
            'probP': new_prob_p / total,
            'probT': new_prob_t / total
        }
    return {'probB': 0.33, 'probP': 0.33, 'probT': 0.34} # 如果總和為零則備用

# --- Flask 端點 ---
@app.route('/predict', methods=['POST'])
def predict():
    """
    使用訓練好的 ML 模型預測下一個結果。
    需要至少 LOOK_BACK 筆歷史紀錄。
    """
    try:
        data = request.json
        history = data.get('history', [])
        
        # 檢查 ML 模型是否已準備好
        if ml_model is None or ml_label_encoder is None:
            # 如果尚未載入，嘗試載入模型
            if not load_ml_model(): # 此呼叫也會在模型不存在時嘗試訓練初始模型
                return jsonify({'error': 'ML 模型尚未準備好。請確保已進行訓練。', 'probB': 0.33, 'probP': 0.33, 'probT': 0.34}), 503
        
        # 預測需要至少 LOOK_BACK 筆紀錄
        if len(history) < LOOK_BACK:
            return jsonify({'error': f'歷史數據不足以進行 ML 預測。至少需要 {LOOK_BACK} 筆紀錄。', 'probB': 0.45, 'probP': 0.45, 'probT': 0.1}), 400
        
        # 準備用於預測的輸入特徵
        input_sequence = history[-LOOK_BACK:] # 最近 LOOK_BACK 筆作為主要序列特徵
        encoded_input = []
        for res in input_sequence:
            encoded_input.extend(encode_result_for_ml(res))
        
        # 添加額外的全局規律特徵，這些特徵基於完整的歷史數據
        alternating_feat = detect_alternating_pattern(history)
        streak_feat = detect_streak_pattern(history)

        encoded_input.append(alternating_feat)
        encoded_input.append(streak_feat)

        # 重新塑形以便預測 (sklearn 模型期望 2D 陣列用於單個樣本預測)
        prediction_input = np.array([encoded_input])
        
        # 從訓練好的 ML 模型獲取機率
        # predict_proba 返回按 `ml_label_encoder.classes_` 順序排列的每個類別的機率
        probabilities = ml_model.predict_proba(prediction_input)[0]
        
        prob_b = 0
        prob_p = 0
        prob_t = 0
        
        # 使用儲存的 ml_label_encoder 將機率映射回 B, P, T
        # ml_label_encoder.classes_ 的順序必須與訓練期間使用的順序一致
        for i, class_name in enumerate(ml_label_encoder.classes_):
            if class_name == 'B': prob_b = probabilities[i]
            elif class_name == 'P': prob_p = probabilities[i]
            elif class_name == 'T': prob_t = probabilities[i]
        
        result = {
            'probB': prob_b,
            'probP': prob_p,
            'probT': prob_t
        }
        
        # 套用防鬼打牆預測 (用戶的原始啟發式)
        result = avoid_stuck_prediction(result, history)
        
        return jsonify(result)
        
    except Exception as e:
        print(f"/predict 端點發生錯誤: {e}")
        return jsonify({'error': str(e), 'probB': 0.45, 'probP': 0.45, 'probT': 0.1}), 500

@app.route('/train', methods=['POST'])
def train_model_endpoint():
    """觸發 ML 模型訓練的端點，並提供歷史數據。"""
    try:
        data = request.json
        history = data.get('history', [])
        
        if not history:
            return jsonify({'status': 'error', 'message': '未提供訓練歷史數據。'}), 400
        
        success, message = train_and_save_model(history)
        if success:
            return jsonify({'status': 'success', 'message': message})
        else:
            # 如果訓練失敗，回傳錯誤訊息和適當的狀態碼
            return jsonify({'status': 'error', 'message': message}), 500
            
    except Exception as e:
        print(f"/train 端點發生錯誤: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """健康檢查端點。"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.3', # 更新版本以反映 ML 特徵增強
        'ml_model_loaded': ml_model is not None,
        'anti_stuck_feature': 'enabled',
        'model_look_back': LOOK_BACK,
        'features_enhanced': 'true'
    })

@app.route('/')
def home():
    """提供 API 資訊的首頁端點。"""
    return jsonify({
        'message': '百家樂 AI 預測 API',
        'status': '運作中',
        'endpoints': {
            '/predict': 'POST - 使用 ML 模型根據歷史預測下一個結果。',
            '/train': 'POST - 使用提供的歷史數據訓練或重新訓練 ML 模型。',
            '/health': 'GET - 健康檢查和模型狀態。',
            '/': 'GET - API 資訊。'
        },
        'note': 'ML 模型現在會利用更多歷史規律進行訓練和預測。'
    })

if __name__ == '__main__':
    # 應用程式啟動時嘗試載入 ML 模型。
    # 如果模型檔案不存在或載入失敗，將會訓練一個初始模型。
    load_ml_model() 
    
    port = int(os.environ.get('PORT', 5000))
    # debug=False 用於生產環境
    app.run(host='0.0.0.0', port=port, debug=False)