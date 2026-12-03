import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

df = pd.read_csv('train.csv')

# 2. Eliminar columnas innecesarias 
df = df.drop(['id', 'bdate', 'city', 'last_seen', 'occupation_name', 'career_start', 'career_end', 'langs'], axis=1)

# Rellenar valores nulos con el valor más frecuente

df['education_form'] = df['education_form'].fillna('Full-time')
df['occupation_type'] = df['occupation_type'].fillna('university')

# ==========================================
# COMPROBACIÓN DE HIPÓTESIS
# ==========================================

jerarquia_educativa = {
    "PhD": 8,
    "Candidate of Sciences": 7,
    "Alumnus (Master's)": 6,
    "Student (Master's)": 5,
    "Alumnus (Specialist)": 4,
    "Alumnus (Bachelor's)": 3,
    "Student (Specialist)": 2,
    "Student (Bachelor's)": 1,
    "Undergraduate applicant": 0
}


# --- HIPÓTESIS 1: Ocupación y capacidad de pago ---
print("=== H1.1: TASA DE COMPRA POR OCUPACIÓN ===")
h1_ocupacion = df.groupby('occupation_type')['result'].agg(['count', 'mean'])
h1_ocupacion['porcentaje_compra'] = (h1_ocupacion['mean'] * 100).round(2)
print(h1_ocupacion[['count', 'porcentaje_compra']])

print("\n=== H1.2: TASA DE COMPRA POR ESTATUS EDUCATIVO (ORDEN JERÁRQUICO) ===")
h1_estatus = df.groupby('education_status')['result'].agg(['count', 'mean'])
h1_estatus['porcentaje_compra'] = (h1_estatus['mean'] * 100).round(2)
h1_estatus = h1_estatus.reindex(jerarquia_educativa.keys())
print(h1_estatus[['count', 'porcentaje_compra']])

# --- HIPÓTESIS 2: Nivel de actividad en la plataforma ---
print("\n=== H2.1: TASA DE COMPRA SEGÚN FOTO DE PERFIL ===")
h2_foto = df.groupby('has_photo')['result'].agg(['count', 'mean'])
h2_foto['porcentaje_compra'] = (h2_foto['mean'] * 100).round(2)
print(h2_foto[['count', 'porcentaje_compra']])

print("\n=== H2.2: TASA DE COMPRA SEGÚN TELÉFONO REGISTRADO ===")
h2_movil = df.groupby('has_mobile')['result'].agg(['count', 'mean'])
h2_movil['porcentaje_compra'] = (h2_movil['mean'] * 100).round(2)
print(h2_movil[['count', 'porcentaje_compra']])

print("\n=== H2.3: SEGUIDORES EN COMPRADORES (1) VS NO COMPRADORES (0) ===")
# Como followers_count es un número continuo, agrupamos al revés: por 'result'
print(df.groupby('result')['followers_count'].agg(['count', 'mean', 'median']).round(2))

# TRANSFORMACIÓN A FORMATO NUMÉRICO

def convertir_ocupacion(valor):
    if valor == 'university':
        return 0
    return 1

df['occupation_type'] = df['occupation_type'].apply(convertir_ocupacion)
df['sex'] = df['sex'] - 1

def limpiar_numero(valor):
    if valor == 'False':
        return 0
    return int(valor)

df['life_main'] = df['life_main'].apply(limpiar_numero)
df['people_main'] = df['people_main'].apply(limpiar_numero)

df['education_status'] = df['education_status'].map(jerarquia_educativa)

df = pd.get_dummies(df, columns=['education_form'], dtype=int)

# ELIMINACIÓN DE VALORES ATÍPICOS (OUTLIERS)

filas_antes = len(df)

Q1 = df['followers_count'].quantile(0.25)
Q3 = df['followers_count'].quantile(0.75)
IQR = Q3 - Q1

limite_superior = Q3 + 1.5 * IQR


df['followers_count'] = df['followers_count'].clip(upper=limite_superior)

print(f"\nFilas conservadas: {len(df)}")
print(f"Nuevo máximo en followers_count: {df['followers_count'].max()}")

print("\n--- DATASET LIMPIO Y LISTO PARA EL MODELO ---")
df.info()


# PREPARACIÓN Y ENTRENAMIENTO DEL MODELO


X = df.drop('result', axis=1)
y = df['result']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


classifier = KNeighborsClassifier(n_neighbors=5)
classifier.fit(X_train, y_train)


y_pred = classifier.predict(X_test)


porcentaje_acierto = accuracy_score(y_test, y_pred) * 100
print(f"\n--- RESULTADOS DEL MODELO ---")
print(f"Porcentaje de aciertos (Accuracy): {porcentaje_acierto:.2f}%")
print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred))