import numpy as np
import pandas as pd

# Исходные данные
data = {
    'Альтернатива': ['GigaChat', 'DeepSeek', 'ChatGPT', 'Z.ai', 'Алиса'],
    'Цена': [10, 8, 7, 8, 10],
    'Функционал': [15, 24, 27, 15, 9],
    'Скорость': [14, 18, 18, 16, 20],
    'Точность': [9, 24, 27, 12, 12],
    'Стабильность': [9, 9, 9, 6, 9]
}

# Веса критериев
weights = {
    'Цена': 10,
    'Функционал': 30,
    'Скорость': 20,
    'Точность': 30,
    'Стабильность': 10
}

# Создаем DataFrame
df = pd.DataFrame(data)
df.set_index('Альтернатива', inplace=True)

print("Исходные данные:")
print(df)
print("\nВеса критериев:")
print(weights)
print("="*50)

# ==================== МЕТОД SAW ====================
def saw_method(df, weights):
    """Метод SAW (Simple Additive Weighting)"""
    # Нормирование (для максимизации)
    df_norm = df.copy()
    for col in df.columns:
        df_norm[col] = df[col] / df[col].max()
    
    # Расчёт взвешенных оценок
    results = {}
    for idx in df.index:
        score = sum(weights[col] * df_norm.loc[idx, col] for col in df.columns)
        results[idx] = round(score, 2)
    
    return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))

# ==================== МЕТОД TOPSIS ====================
def topsis_method(df, weights):
    """Метод TOPSIS"""
    # Векторное нормирование
    df_norm = df.copy()
    for col in df.columns:
        df_norm[col] = df[col] / np.sqrt(sum(df[col]**2))
    
    # Взвешивание
    for col in df.columns:
        df_norm[col] = df_norm[col] * weights[col]
    
    # Идеальные точки
    ideal_positive = df_norm.max()
    ideal_negative = df_norm.min()
    
    # Расстояния до идеальных точек
    d_plus = {}
    d_minus = {}
    
    for idx in df.index:
        d_plus[idx] = np.sqrt(sum((df_norm.loc[idx, col] - ideal_positive[col])**2 for col in df.columns))
        d_minus[idx] = np.sqrt(sum((df_norm.loc[idx, col] - ideal_negative[col])**2 for col in df.columns))
    
    # Относительная близость
    results = {}
    for idx in df.index:
        if d_plus[idx] + d_minus[idx] != 0:
            results[idx] = round(d_minus[idx] / (d_plus[idx] + d_minus[idx]), 3)
        else:
            results[idx] = 0
    
    return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))

# ==================== МЕТОД ELECTRE ====================
def electre_method(df, weights, p=0.6, q=0.2):
    """Метод ELECTRE"""
    # Нормирование (как в SAW для простоты)
    df_norm = df.copy()
    for col in df.columns:
        df_norm[col] = df[col] / df[col].max()
    
    # Взвешивание
    for col in df.columns:
        df_norm[col] = df_norm[col] * weights[col]
    
    alternatives = list(df.index)
    n_alts = len(alternatives)
    
    # Матрицы согласия и несогласия
    concordance = np.zeros((n_alts, n_alts))
    discordance = np.zeros((n_alts, n_alts))
    
    total_weight = sum(weights.values())
    
    for i in range(n_alts):
        for k in range(n_alts):
            if i == k:
                concordance[i, k] = 0
                discordance[i, k] = 0
                continue
            
            # Индекс согласия
            weight_sum = 0
            for col in df.columns:
                if df_norm.iloc[i][col] >= df_norm.iloc[k][col]:
                    weight_sum += weights[col]
            concordance[i, k] = weight_sum / total_weight
            
            # Индекс несогласия
            max_diff = 0
            for col in df.columns:
                if df_norm.iloc[k][col] > df_norm.iloc[i][col]:
                    diff = (df_norm.iloc[k][col] - df_norm.iloc[i][col]) / weights[col]
                    max_diff = max(max_diff, diff)
            discordance[i, k] = max_diff
    
    # Построение отношения превосходства
    preference = {}
    for i in range(n_alts):
        for k in range(n_alts):
            if i != k and concordance[i, k] >= p and discordance[i, k] <= q:
                preference[f"{alternatives[i]} → {alternatives[k]}"] = True
    
    # Определение ядра (недоминируемых альтернатив)
    dominated = set()
    for i in range(n_alts):
        for k in range(n_alts):
            if i != k and concordance[i, k] >= p and discordance[i, k] <= q:
                dominated.add(alternatives[k])
    
    kernel = [alt for alt in alternatives if alt not in dominated]
    
    return {
        'concordance': pd.DataFrame(concordance, index=alternatives, columns=alternatives),
        'discordance': pd.DataFrame(discordance, index=alternatives, columns=alternatives),
        'preferences': preference,
        'kernel': kernel
    }

# ==================== ВЫПОЛНЕНИЕ РАСЧЁТОВ ====================

print("\n" + "="*50)
print("РЕЗУЛЬТАТЫ МЕТОДА SAW")
print("="*50)
saw_results = saw_method(df, weights)
for alt, score in saw_results.items():
    print(f"{alt}: {score}")

print("\n" + "="*50)
print("РЕЗУЛЬТАТЫ МЕТОДА TOPSIS")
print("="*50)
topsis_results = topsis_method(df, weights)
for alt, score in topsis_results.items():
    print(f"{alt}: {score}")

print("\n" + "="*50)
print("РЕЗУЛЬТАТЫ МЕТОДА ELECTRE")
print("="*50)
electre_results = electre_method(df, weights)

print("\nМатрица согласия:")
print(electre_results['concordance'].round(2))

print("\nМатрица несогласия:")
print(electre_results['discordance'].round(2))

print("\nОтношения превосходства:")
for pref, value in electre_results['preferences'].items():
    if value:
        print(pref)

print(f"\nЯдро недоминируемых альтернатив: {electre_results['kernel']}")

# ==================== ДЕТАЛЬНЫЙ РАСЧЁТ ДЛЯ НАГЛЯДНОСТИ ====================

print("\n" + "="*50)
print("ДЕТАЛЬНЫЙ РАСЧЁТ ДЛЯ МЕТОДА SAW")
print("="*50)

# Показываем нормированные значения
print("\nНормированная матрица (для SAW):")
df_norm_saw = df.copy()
for col in df.columns:
    df_norm_saw[col] = df[col] / df[col].max()
df_norm_saw = df_norm_saw.round(3)
print(df_norm_saw)

print("\nВзвешенные оценки по альтернативам:")
for alt in df.index:
    print(f"\n{alt}:")
    total = 0
    for col in df.columns:
        val = weights[col] * df_norm_saw.loc[alt, col]
        total += val
        print(f"  {col}: {weights[col]} * {df_norm_saw.loc[alt, col]:.3f} = {val:.2f}")
    print(f"  ИТОГО: {total:.2f}")